#include <atomic>
#include <mutex>
/* gpu_neighbor_list.cc — GPU-accelerated neighbor list construction.
 *
 * Extracted from hydro/density_gpu.cc for reuse by any code that needs
 * a GPU-built CSR neighbor list (density, symmetric list, future loops).
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <memory>
#include <exception>
#include <new>
#include <vector>
#include <algorithm>
#include <iterator>
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>

/* GPU All mirror: per-TU managed pointer to shared UVM allocation. */
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../system/gpu_particles_arena.h"
#include "../core/timestep_functions.h"   /* DriftKickTableView for the walk widening */


/* The drift-factor interpolator the walk's widening uses.
 *
 * Refreshed once per call rather than per node: it is the same table the node
 * sweep mirrors (gpu_force_drift.cc), and a walk that built its own would be a
 * second interpolator answering the same question. Null on failure, which simply
 * disables widening -- the walk then opens on the stored length, and the caller's
 * certification is what makes that legal. */

static struct DriftKickTableView g_walk_drift_tables;
static double *g_walk_drift_storage = NULL;
static int g_walk_drift_tables_ok = 0;

/* Refresh once per preparation. Shares drift_kick_table_mirror_refresh with the
   particle drift and the node sweep -- same table, same units, one owner. */
static void gx_walk_drift_tables_refresh(void)
{
    g_walk_drift_tables_ok =
        (drift_kick_table_mirror_refresh(&g_walk_drift_storage, &g_walk_drift_tables) == 0);
}

#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"   /* GizmoGpuEvent */

#include "sfc_tiles.h"
#include "sfc_tiles_functions.h"
#include "gpu_neighbor_list.h"
#include "source_reach_map.h"
#include "mode_b_local_walker.h" /* MODE_B_SEARCH_* are the sender's exact dispatch values */
#include "gpu_dirty_tracker.h"
#include "neighbor_list.h"
#include "ghost_writeback.h"  /* ghost_write_detector_resnapshot_after_lazy_drift, ghost_get_num_local */
#include "ghost_exchange_functions.h"   /* the shared accept predicates (canonical box wrap) */
#include "device_tree_walk.h"          /* the one device tree traversal */
#include "../gravity/forcetree.h"       /* BITFLAG_TOPLEVEL, force_host_lazy_drift_ti */
#include "../gravity/gpu_gravity_tree.h" /* node SoA + drift certification */
#include "../gravity/gpu_peano_walk.h"   /* the domain mirrors the top-leaf map reads */
#include "../gravity/gpu_topology_finalize.h"   /* gpu_tree_node_arrays_on_device */
#include "../gravity/gpu_morton_functions.h" /* Morton128 keys for the index build */
#include "../domain/domain_key_functions.h"  /* the one position -> integer coordinate mapping */
#include "../gravity/ags_functions.h"        /* the AGS inputs of the after-drift reach rule */
#include "../core/predict_functions.h"       /* box_wrap_position_to_primary_image */
#include <Kokkos_Sort.hpp>
#include <type_traits>
#include <cstdarg>
#include <stdexcept>

KOKKOS_INLINE_FUNCTION
static int mode_b_gpu_raw_query(const int *off, int nq, size_t k)
{
    int lo = 0, hi = nq;
    while(lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        if(k < (size_t)off[mid]) hi = mid; else lo = mid;
    }
    return lo;
}

KOKKOS_INLINE_FUNCTION
static int mode_b_gpu_leaf_accept(const ModeBDeviceQuery &q, int j,
                                  unsigned int type_mask, int search_mode,
                                  mode_b_radius_policy_t policy, double jscale,
                                  double growth_fac, double min_kr,
                                  const struct particle_data *pp,
                                  const struct gas_cell_data *cell,
                                  integertime ti_now,
                                  const struct DriftKickTableView *tables,
                                  int envelope)
{
    const struct particle_data &p = pp[j];
    if(!(type_mask & (1u << p.Type)) || !(p.Mass > 0)) return 0;
    if(envelope && !particle_is_current(j, pp, ti_now)) {
        double center[3], hw = 0.0;
        const int motion = particle_motion_envelope(j, pp, cell, ti_now, tables, center, &hw);
        if(motion == PARTICLE_MOTION_UNBOUNDED) return 1;
        double reach = q.h_search;
        if(search_mode == MODE_B_SEARCH_SYMMETRIC) {
            const double hj = nlr_particle_symmetric_radius_after_drift_P(
                j, pp, growth_fac, min_kr, policy) * jscale;
            if(hj > reach) reach = hj;
        }
        const double w = hw + motion_envelope_test_slack(center, q.pos, reach);
        return gx_boxpair_overlap_wrap_and_test(center[0] - q.pos[0], center[1] - q.pos[1],
                                                center[2] - q.pos[2], w, w, w, reach, reach * reach);
    }
    const double hj = (search_mode == MODE_B_SEARCH_SYMMETRIC)
        ? nlr_particle_symmetric_radius(p, policy) * jscale : 0.0;
    return gx_pair_accept_wrap_and_test((double)p.Pos[0] - q.pos[0],
                                        (double)p.Pos[1] - q.pos[1],
                                        (double)p.Pos[2] - q.pos[2], q.h_search, hj, search_mode);
}

namespace {

struct ModeBFilterPool {
    ModeBDeviceQuery *q = nullptr;          size_t q_cap = 0;
    int              *ro = nullptr;         size_t ro_cap = 0;
    int              *leaves = nullptr;     size_t raw_cap = 0;
    unsigned char    *keep = nullptr;
    unsigned char    *stale_flag = nullptr;
    int              *counts = nullptr;
    int              *out = nullptr;        size_t out_cap = 0; /* reused for pre-drift stale gather & post-drift compaction */
    uint32_t         *stale_bits = nullptr; size_t stale_bits_cap = 0;
    bool              stale_bits_dirty = false;
    int              *d_hdr = nullptr;      /* [0]=n_stale_uniq, [1]=n_out, [2]=outside_flag, [3]=oob_flag */
    int              *h_hdr = nullptr;      /* pinned 4-int host mirror of d_hdr */
    std::vector<int>  stale_h;
    std::vector<int>  drifted;
    std::vector<int>  hc;
    int               in_use = 0;
    int               closed = 0;
};

static ModeBFilterPool g_modeb_filter_pool;

static void mode_b_filter_pool_free_unfenced(void)
{
    auto &p = g_modeb_filter_pool;
    if(p.q)          {gizmo_gpu_free_device_unfenced(p.q);          p.q = nullptr;          p.q_cap = 0;}
    if(p.counts)     {gizmo_gpu_free_device_unfenced(p.counts);     p.counts = nullptr;}
    if(p.ro)         {gizmo_gpu_free_device_unfenced(p.ro);         p.ro = nullptr;         p.ro_cap = 0;}
    if(p.leaves)     {gizmo_gpu_free_device_unfenced(p.leaves);     p.leaves = nullptr;     p.raw_cap = 0;}
    if(p.keep)       {gizmo_gpu_free_device_unfenced(p.keep);       p.keep = nullptr;}
    if(p.stale_flag) {gizmo_gpu_free_device_unfenced(p.stale_flag); p.stale_flag = nullptr;}
    if(p.out)        {gizmo_gpu_free_device_unfenced(p.out);        p.out = nullptr;        p.out_cap = 0;}
    if(p.stale_bits) {gizmo_gpu_free_device_unfenced(p.stale_bits); p.stale_bits = nullptr; p.stale_bits_cap = 0;}
    p.stale_bits_dirty = false;
    if(p.d_hdr)      {gizmo_gpu_free_device_unfenced(p.d_hdr);      p.d_hdr = nullptr;}
    if(p.h_hdr)      {gizmo_gpu_free_pinned_host(p.h_hdr);          p.h_hdr = nullptr;}
    std::vector<int>().swap(p.stale_h);
    std::vector<int>().swap(p.drifted);
    std::vector<int>().swap(p.hc);
}

static int mode_b_filter_pool_trim_if_idle(void)
{
    auto &p = g_modeb_filter_pool;
    if(p.in_use) {return 0;}
    const bool has_dev = (p.q || p.ro || p.leaves || p.out || p.stale_bits || p.d_hdr);
    const bool has_host = (p.h_hdr || p.stale_h.capacity() > 0 || p.drifted.capacity() > 0 || p.hc.capacity() > 0);
    if(!has_dev && !has_host) {return 0;}
    if(has_dev) {
        try { Kokkos::DefaultExecutionSpace().fence("modeb_filter_pool_trim"); }
        catch(...) { return 0; }
    }
    mode_b_filter_pool_free_unfenced();
    return has_dev ? 1 : 0;
}

static void mode_b_filter_pool_release(void)
{
    g_modeb_filter_pool.closed = 1;
    mode_b_filter_pool_free_unfenced();
}

struct NglScopedDevFree {
    void *ptr = nullptr;
    ~NglScopedDevFree() { if(ptr) { gizmo_gpu_free_device_unfenced(ptr); } }
    void *release() { void *p = ptr; ptr = nullptr; return p; }
};

static inline size_t ngl_alloc_rounded_bytes(size_t b)
{
    if(b == 0) return 0;
    if(b <= 65536ULL) return 65536ULL;
    if(b <= 33554432ULL) {
        size_t cls = 65536ULL;
        while(cls < b) {cls <<= 1;}
        return cls;
    }
    return b;
}

/* Non-evicting HBM headroom probe for purely optional scratch buffers (e.g. trim_keep):
 * avoids triggering gizmo_device_has_room()'s global idle-pool trim/fence after a required
 * preflight has already passed. */
static bool ngl_optional_device_fits_no_trim(size_t bytes, double fraction)
{
    size_t free_bytes = 0, total_bytes = 0;
    if(!gizmo_gpu_device_memory(&free_bytes, &total_bytes)) {return true;}
    free_bytes += gizmo_gpu_device_cache_bytes();
    return (double)bytes <= fraction * (double)free_bytes;
}

template <typename T>
static bool mode_b_pool_grow_measured(T *&ptr, size_t &cap, size_t need, const char *lbl)
{
    if(ptr && cap >= need) {return true;}
    try {
        size_t want = (cap > 0 && need < cap * 2) ? (cap * 2) : need;
        /* Reclaim undersized idle buffer first so it never blocks admission of its replacement. */
        if(ptr) {
            Kokkos::DefaultExecutionSpace().fence("modeb_pool_reclaim");
            gizmo_gpu_free_device_unfenced(ptr);
            ptr = nullptr;
            cap = 0;
        }
        if(!gizmo_device_has_room(ngl_alloc_rounded_bytes(want * sizeof(T)), 0.5)) {want = need;}
        if(!gizmo_device_has_room(ngl_alloc_rounded_bytes(want * sizeof(T)), 0.5)) {return false;}
        NglScopedDevFree np;
        np.ptr = gizmo_gpu_alloc_device(want * sizeof(T), lbl);
        if(!np.ptr && want > need) {
            want = need;
            np.ptr = gizmo_gpu_alloc_device(want * sizeof(T), lbl);
        }
        if(!np.ptr) {return false;}
        ptr = (T *) np.release();
        cap = want;
        return true;
    } catch(...) {
        return false;
    }
}

/* Shared preflight + grow helper for g_modeb_filter_pool (P2-2).
 * Must be called BEFORE setting pool.in_use = 1 so gizmo_device_has_room() can reclaim
 * stale idle pools if needed; returns true with pool.in_use = 1 locked on success. */
static bool mode_b_filter_pool_reserve(ModeBFilterPool &pool, size_t nq, size_t n_raw,
                                       size_t want_bits_words, bool with_fused_bufs)
{
    bool need_q = false, need_ro = false, need_raw = false;
    bool need_out = false, need_bits = false, need_hdr = false;
    size_t q_want = 0, ro_want = 0, r_want = 0, o_want = 0, b_want = 0;
    auto compute_plan = [&](bool exact_only) -> size_t {
        need_q    = (!pool.q || pool.q_cap < nq || !pool.counts);
        need_ro   = (!pool.ro || pool.ro_cap < nq + 1);
        need_raw  = (!pool.leaves || pool.raw_cap < n_raw || !pool.keep || !pool.stale_flag);
        need_out  = with_fused_bufs && (!pool.out || pool.out_cap < n_raw);
        need_bits = with_fused_bufs && (!pool.stale_bits || pool.stale_bits_cap < want_bits_words);
        need_hdr  = with_fused_bufs && (!pool.d_hdr);
        q_want    = need_q    ? ((!exact_only && pool.q_cap          > 0 && nq              < pool.q_cap          * 2) ? (pool.q_cap          * 2) : nq)              : pool.q_cap;
        ro_want   = need_ro   ? ((!exact_only && pool.ro_cap         > 0 && nq+1            < pool.ro_cap         * 2) ? (pool.ro_cap         * 2) : nq+1)            : pool.ro_cap;
        r_want    = need_raw  ? ((!exact_only && pool.raw_cap        > 0 && n_raw           < pool.raw_cap        * 2) ? (pool.raw_cap        * 2) : n_raw)           : pool.raw_cap;
        o_want    = need_out  ? ((!exact_only && pool.out_cap        > 0 && n_raw           < pool.out_cap        * 2) ? (pool.out_cap        * 2) : n_raw)           : pool.out_cap;
        b_want    = need_bits ? ((!exact_only && pool.stale_bits_cap > 0 && want_bits_words < pool.stale_bits_cap * 2) ? (pool.stale_bits_cap * 2) : want_bits_words) : pool.stale_bits_cap;
        size_t tot = 0;
        if(need_q)    tot += ngl_alloc_rounded_bytes(q_want * sizeof(ModeBDeviceQuery)) + ngl_alloc_rounded_bytes(q_want * sizeof(int));
        if(need_ro)   tot += ngl_alloc_rounded_bytes(ro_want * sizeof(int));
        if(need_raw)  tot += ngl_alloc_rounded_bytes(r_want * sizeof(int)) + ngl_alloc_rounded_bytes(r_want) + ngl_alloc_rounded_bytes(r_want);
        if(need_out)  tot += ngl_alloc_rounded_bytes(o_want * sizeof(int));
        if(need_bits) tot += ngl_alloc_rounded_bytes(b_want * sizeof(uint32_t));
        if(need_hdr)  tot += ngl_alloc_rounded_bytes(4u * sizeof(int));
        return tot;
    };
    bool exact_only = false;
    size_t grow_bytes = compute_plan(false);
    if(grow_bytes > 0) {
        if(!gizmo_device_has_room(grow_bytes, 0.5)) {
            exact_only = true;
            grow_bytes = compute_plan(true);
            if(!gizmo_device_has_room(grow_bytes, 0.5)) {return false;}
        }
        const size_t post_bytes = compute_plan(exact_only);
        if(post_bytes > grow_bytes) {
            if(!gizmo_device_has_room(post_bytes, 0.5)) {
                exact_only = true;
                const size_t post_exact = compute_plan(true);
                if(!gizmo_device_has_room(post_exact, 0.5)) {return false;}
            }
        }
    }
    pool.in_use = 1;
    auto rollback = [&]() { pool.in_use = 0; return false; };

    try {
    if(need_q) {
        NglScopedDevFree nq_p, nc_p;
        nq_p.ptr = gizmo_gpu_alloc_device(q_want * sizeof(ModeBDeviceQuery), "modeb_pool_q");
        if(nq_p.ptr) nc_p.ptr = gizmo_gpu_alloc_device(q_want * sizeof(int), "modeb_pool_counts");
        if(!nq_p.ptr || !nc_p.ptr) {return rollback();}
        if(pool.q || pool.counts) {
            Kokkos::DefaultExecutionSpace().fence("modeb_pool_grow_q");
            if(pool.q) gizmo_gpu_free_device_unfenced(pool.q);
            if(pool.counts) gizmo_gpu_free_device_unfenced(pool.counts);
        }
        pool.q = (ModeBDeviceQuery *) nq_p.release();
        pool.counts = (int *) nc_p.release();
        pool.q_cap = q_want;
    }
    if(need_ro) {
        NglScopedDevFree nro;
        nro.ptr = gizmo_gpu_alloc_device(ro_want * sizeof(int), "modeb_pool_ro");
        if(!nro.ptr) {return rollback();}
        if(pool.ro) {
            Kokkos::DefaultExecutionSpace().fence("modeb_pool_grow_ro");
            gizmo_gpu_free_device_unfenced(pool.ro);
        }
        pool.ro = (int *) nro.release();
        pool.ro_cap = ro_want;
    }
    if(need_raw) {
        NglScopedDevFree nl, nk, ns;
        nl.ptr = gizmo_gpu_alloc_device(r_want * sizeof(int), "modeb_pool_leaves");
        if(nl.ptr) nk.ptr = gizmo_gpu_alloc_device(r_want, "modeb_pool_keep");
        if(nk.ptr) ns.ptr = gizmo_gpu_alloc_device(r_want, "modeb_pool_stale_f");
        if(!nl.ptr || !nk.ptr || !ns.ptr) {return rollback();}
        if(pool.leaves || pool.keep || pool.stale_flag) {
            Kokkos::DefaultExecutionSpace().fence("modeb_pool_grow_raw");
            if(pool.leaves) gizmo_gpu_free_device_unfenced(pool.leaves);
            if(pool.keep) gizmo_gpu_free_device_unfenced(pool.keep);
            if(pool.stale_flag) gizmo_gpu_free_device_unfenced(pool.stale_flag);
        }
        pool.leaves = (int *) nl.release();
        pool.keep = (unsigned char *) nk.release();
        pool.stale_flag = (unsigned char *) ns.release();
        pool.raw_cap = r_want;
    }
    if(with_fused_bufs) {
        if(need_out) {
            NglScopedDevFree no_p;
            no_p.ptr = gizmo_gpu_alloc_device(o_want * sizeof(int), "modeb_pool_out");
            if(!no_p.ptr) {return rollback();}
            if(pool.out) {
                Kokkos::DefaultExecutionSpace().fence("modeb_pool_grow_out");
                gizmo_gpu_free_device_unfenced(pool.out);
            }
            pool.out = (int *) no_p.release();
            pool.out_cap = o_want;
        }
        if(need_bits) {
            NglScopedDevFree nb_p;
            nb_p.ptr = gizmo_gpu_alloc_device(b_want * sizeof(uint32_t), "modeb_pool_stale_bits");
            if(!nb_p.ptr) {return rollback();}
            if(pool.stale_bits) {
                Kokkos::DefaultExecutionSpace().fence("modeb_pool_grow_bits");
                gizmo_gpu_free_device_unfenced(pool.stale_bits);
            }
            pool.stale_bits = (uint32_t *) nb_p.release();
            pool.stale_bits_cap = b_want;
            pool.stale_bits_dirty = true;
        }
        if(need_hdr) {
            NglScopedDevFree nh_p;
            nh_p.ptr = gizmo_gpu_alloc_device(4u * sizeof(int), "modeb_pool_hdr");
            if(!nh_p.ptr) {return rollback();}
            pool.d_hdr = (int *) nh_p.release();
        }
        if(!pool.h_hdr) {
            pool.h_hdr = (int *) gizmo_gpu_alloc_pinned_host(4u * sizeof(int), "modeb_pool_hdr_h");
            if(!pool.h_hdr) {return rollback();}
        }
    }
    return true;
    } catch(...) {
        pool.in_use = 0;
        throw;
    }
}

#ifdef OTH_P0_SCOREBOARD
struct ModeBGpuFilterStats {
    unsigned long long calls, fused, fused_eval, legacy, stale_calls, zero_out_calls, total_raw, total_out;
};
static ModeBGpuFilterStats g_mbf_stats{};

static void mode_b_record_mbf_stats(bool is_fused, bool is_fused_eval, bool had_stale, size_t n_raw, size_t n_out_v)
{
    ++g_mbf_stats.calls;
    if(is_fused) ++g_mbf_stats.fused; else ++g_mbf_stats.legacy;
    if(is_fused_eval) ++g_mbf_stats.fused_eval;
    if(had_stale) ++g_mbf_stats.stale_calls;
    if(n_out_v == 0) ++g_mbf_stats.zero_out_calls;
    g_mbf_stats.total_raw += (unsigned long long)n_raw;
    g_mbf_stats.total_out += (unsigned long long)n_out_v;
    if((g_mbf_stats.calls == 1 && ThisTask == 0) || (ThisTask == 0 && (g_mbf_stats.calls % 512 == 0))) {
        printf("[MODEB_GPU_FILTER] rank=0 calls=%llu fused=%llu fused_eval=%llu legacy=%llu stale=%llu zero_out=%llu raw=%llu out=%llu\n",
               g_mbf_stats.calls, g_mbf_stats.fused, g_mbf_stats.fused_eval, g_mbf_stats.legacy,
               g_mbf_stats.stale_calls, g_mbf_stats.zero_out_calls,
               g_mbf_stats.total_raw, g_mbf_stats.total_out);
    }
}
#endif

} /* anonymous namespace */

size_t mode_b_gpu_filter_min_raw(void)
{
    return (!gizmo_gpu_memory_is_host_coherent()) ? 1024u : 4096u;
}

int mode_b_gpu_filter_drift_enqueue_device(const ModeBDeviceQuery *queries_host, int n_queries,
                                           const int *raw_row_off_host, const int *raw_leaves_host,
                                           size_t n_raw, unsigned int type_mask, int search_mode,
                                           mode_b_radius_policy_t radius_policy, double j_reach_scale,
                                           size_t min_raw_override, ModeBDeviceFilteredLease &lease_out)
{
    lease_out.d_off = nullptr;
    lease_out.d_cands = nullptr;
    lease_out.d_hdr = nullptr;
    lease_out.h_hdr = nullptr;
    lease_out.n_raw = 0;
    lease_out.n_queries = 0;
    lease_out.active = false;
    lease_out.fused_eval = false;
#if defined(GHOST_WRITE_DETECTOR) || !(defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    (void)queries_host; (void)n_queries; (void)raw_row_off_host; (void)raw_leaves_host;
    (void)n_raw; (void)type_mask; (void)search_mode; (void)radius_policy;
    (void)j_reach_scale; (void)min_raw_override;
    return 0;
#else
    const size_t min_raw = (min_raw_override > 0u) ? min_raw_override : mode_b_gpu_filter_min_raw();
    if(!queries_host || !raw_row_off_host || !raw_leaves_host || n_queries <= 0 ||
       n_raw < min_raw || n_raw > (256ULL * 1024ULL * 1024ULL / 16ULL) ||
       gizmo_gpu_memory_is_host_coherent() || gizmo_gpu_default_space_is_host() ||
       !gizmo_particle_storage_is_device_resident() || !gizmo_particle_storage_device_reads_in_place() ||
       All.GPUDriftOffloadMinCount == INT_MAX) {
        return 0;
    }
#ifdef _OPENMP
    if(omp_in_parallel() || omp_get_level() != 0) {return 0;}
#endif
    auto &pool = g_modeb_filter_pool;
    if(pool.closed || pool.in_use) {return 0;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if(!gpu_particles_arena_valid()) {gpu_particles_arena_acquire(NumPart, P, CellP);}
    struct particle_data *pp = gpu_particles_arena_P();
    struct gas_cell_data *cell = gpu_particles_arena_CellP();
    if(!pp || pp != P || (All.TotN_gas > 0 && !cell)) {return 0;}
    gx_walk_drift_tables_refresh();
    if(!g_walk_drift_tables_ok) {return 0;}

    struct ModeBFilterBorrow {
        int &flag;
        bool held = false;
        explicit ModeBFilterBorrow(int &f) : flag(f) {}
        void transfer() { held = false; }
        ~ModeBFilterBorrow() { if(held) { flag = 0; } }
    } borrow_guard(pool.in_use);

    bool drift_in_flight = false;
    try {
        using Dev = GIZMO_KOKKOS_DEVICE_SPACE;
        using UV  = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        using HQ  = Kokkos::View<const ModeBDeviceQuery*, Kokkos::HostSpace, UV>;
        using HI  = Kokkos::View<const int*, Kokkos::HostSpace, UV>;
        using DQ  = Kokkos::View<ModeBDeviceQuery*, Dev, UV>;
        using DI  = Kokkos::View<int*, Dev, UV>;
        using DU32 = Kokkos::View<uint32_t*, Dev, UV>;

        const size_t nq = (size_t)n_queries;
        const integertime ti_now = All.Ti_Current;
        const size_t bitmap_slots = (size_t)((NumPart > 0) ? NumPart : 1);
        const size_t want_bits_words = (bitmap_slots + 31u) / 32u;

        if(!mode_b_filter_pool_reserve(pool, nq, n_raw, want_bits_words, /*with_fused_bufs=*/true)) {
            return 0;
        }
        borrow_guard.held = true;

        const Kokkos::DefaultExecutionSpace exec;
        DQ q(pool.q, nq);
        DI ro(pool.ro, nq + 1);
        DI leaves(pool.leaves, n_raw);
        unsigned char *d_keep = pool.keep;
        int *d_counts = pool.counts;
        int *d_ro_mut = pool.ro;
        const int *d_ro = pool.ro;
        const ModeBDeviceQuery *d_q = pool.q;
        const int *d_leaves = pool.leaves;
        uint32_t *d_stale_bits = pool.stale_bits;
        int *d_out = pool.out;
        int *d_hdr = pool.d_hdr;

        Kokkos::deep_copy(exec, q, HQ(queries_host, nq));
        Kokkos::deep_copy(exec, ro, HI(raw_row_off_host, nq + 1));
        Kokkos::deep_copy(exec, leaves, HI(raw_leaves_host, n_raw));
        if(pool.stale_bits_dirty) {
            Kokkos::deep_copy(exec, DU32(d_stale_bits, pool.stale_bits_cap), (uint32_t)0u);
        }
        /* Zero the 16-byte device header via async pinned H2D DMA instead of a
         * Kokkos scalar-fill kernel launch (~7,680 launches saved on M13). */
        pool.h_hdr[0] = 0; pool.h_hdr[1] = 0; pool.h_hdr[2] = 0; pool.h_hdr[3] = 0;
        Kokkos::deep_copy(exec, DI(d_hdr, 4u), HI(pool.h_hdr, 4u));
        pool.stale_bits_dirty = true;

        const double growth_fac = kernel_radius_drift_max_growth_factor();
        const double min_kr = All.MinKernelRadius;
        const DriftKickTableView tables = g_walk_drift_tables;

        Kokkos::parallel_for("modeb_raw_filter_dedup", Kokkos::RangePolicy<size_t>(exec, 0, n_raw),
            KOKKOS_LAMBDA(const size_t k) {
                const int aa = mode_b_gpu_raw_query(d_ro, n_queries, k);
                const int j = d_leaves[k];
                const unsigned char keep = (unsigned char)mode_b_gpu_leaf_accept(
                    d_q[aa], j, type_mask, search_mode, radius_policy, j_reach_scale,
                    growth_fac, min_kr, pp, cell, ti_now, &tables, 1);
                d_keep[k] = keep;
                if(keep && !particle_is_current(j, pp, ti_now)) {
                    if(j < 0 || (size_t)j >= bitmap_slots) {
                        Kokkos::atomic_store(&d_hdr[3], 1);
                    } else {
                        const uint32_t bit = 1u << ((uint32_t)j & 31u);
                        const uint32_t old = Kokkos::atomic_fetch_or(&d_stale_bits[(size_t)j >> 5], bit);
                        if((old & bit) == 0u) {
                            const int slot = Kokkos::atomic_fetch_add(&d_hdr[0], 1);
                            if((size_t)slot < n_raw) { d_out[slot] = j; }
                        }
                    }
                }
            });

        const int launch_hint = (n_raw < 4096u) ? (int)n_raw : 4096;
        const int rc_drift = drift_particles_device_unique_async(
            d_out, (int)n_raw, ti_now, &d_hdr[2],
            /*mark_dirty_spatial=*/true, /*count_dev=*/&d_hdr[0],
            /*defer_shadow_dirty=*/true, launch_hint);
        if(rc_drift < 0) {
            exec.fence("modeb_raw_drift_refuse");
            return 0;
        }
        if(rc_drift > 0) {
            try { exec.fence("modeb_raw_drift_err"); } catch(...) {}
            DomainExtentOutgrownLocal = 1;
            gpu_particles_arena_invalidate();
            gizmo_note_device_geometry_write();
            host_walk_shadow_mark_dirty_epoch();
            gizmo_fatal_hard_exit_reviewed(7792, "mode_b_gpu_filter_drift_enqueue_device: post-drift device error",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        drift_in_flight = true;

        if(n_queries == 1) {
            /* Single-query fast path (e.g. >90% of SinkEnv1Spec self/peer batches):
             * collapse modeb_raw_counts_postdrift + modeb_raw_counts_to_off +
             * modeb_raw_keep_compact into one parallel_scan over [0, n_raw).
             * Invariant: d_keep[k] is read-only here (never mutated during pass 1),
             * pp/cell are immutable post-drift, and d_stale_bits is cleared only in
             * final_pass for every k whose initial d_keep[k] == 1 (a superset of all
             * stale IDs marked in pass 1) without reading d_out. */
            Kokkos::parallel_scan("modeb_raw_keep_compact_single_q", Kokkos::RangePolicy<size_t>(exec, 0, n_raw),
                KOKKOS_LAMBDA(const size_t k, int64_t &pos, const bool final_pass) {
                    const int n_st = d_hdr[0];
                    const int j = d_leaves[k];
                    const unsigned char init_keep = d_keep[k];
                    unsigned char kv = init_keep;
                    if(kv && n_st > 0) {
                        kv = (unsigned char)mode_b_gpu_leaf_accept(
                            d_q[0], j, type_mask, search_mode, radius_policy,
                            j_reach_scale, growth_fac, min_kr, pp, cell, ti_now, &tables, 0);
                    }
                    const int64_t keep = kv ? 1 : 0;
                    if(final_pass) {
                        if(n_st > 0 && init_keep && j >= 0 && (size_t)j < bitmap_slots) {
                            Kokkos::atomic_store(&d_stale_bits[(size_t)j >> 5], (uint32_t)0u);
                        }
                        if(keep && (size_t)pos < n_raw) { d_out[pos] = j; }
                        if(k + 1u == n_raw) {
                            const int64_t total_out = pos + keep;
                            d_ro_mut[0] = 0;
                            d_ro_mut[1] = (int)total_out;
                            d_hdr[1] = (int)total_out;
                        }
                    }
                    pos += keep;
                });
        } else {
            using CountTeamPol = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
            Kokkos::parallel_for("modeb_raw_counts_postdrift", CountTeamPol(exec, n_queries, Kokkos::AUTO),
                KOKKOS_LAMBDA(const CountTeamPol::member_type &team) {
                    const int aa = team.league_rank();
                    const int n_st = d_hdr[0];
                    if(aa == 0 && n_st > 0) {
                        const int n_clr = ((size_t)n_st < n_raw) ? n_st : (int)n_raw;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 0, n_clr),
                            [&](const int m) {
                                const int js = d_out[m];
                                if(js >= 0 && (size_t)js < bitmap_slots) {
                                    Kokkos::atomic_store(&d_stale_bits[(size_t)js >> 5], (uint32_t)0u);
                                }
                            });
                    }
                    const int lo = d_ro[aa];
                    const int hi = d_ro[aa + 1];
                    int sum = 0;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, lo, hi),
                        [&](const int k, int &acc) {
                            unsigned char kv = d_keep[k];
                            if(kv && n_st > 0) {
                                kv = (unsigned char)mode_b_gpu_leaf_accept(
                                    d_q[aa], d_leaves[k], type_mask, search_mode, radius_policy,
                                    j_reach_scale, growth_fac, min_kr, pp, cell, ti_now, &tables, 0);
                                d_keep[k] = kv;
                            }
                            acc += kv ? 1 : 0;
                        }, sum);
                    if(team.team_rank() == 0) { d_counts[aa] = sum; }
                });

            /* Overwrite d_ro[0..n_queries] with exclusive filtered prefix offsets in stream order
             * (safe: modeb_raw_counts_postdrift finished reading raw d_ro before this scan starts). */
            Kokkos::parallel_scan("modeb_raw_counts_to_off", Kokkos::RangePolicy<int>(exec, 0, n_queries),
                KOKKOS_LAMBDA(const int aa, int &pos, const bool final_pass) {
                    const int c = d_counts[aa];
                    if(final_pass) {
                        d_ro_mut[aa] = pos;
                        if(aa + 1 == n_queries) { d_ro_mut[n_queries] = pos + c; }
                    }
                    pos += c;
                });

            Kokkos::parallel_scan("modeb_raw_keep_compact", Kokkos::RangePolicy<size_t>(exec, 0, n_raw),
                KOKKOS_LAMBDA(const size_t k, int64_t &pos, const bool final_pass) {
                    const int64_t keep = d_keep[k] ? 1 : 0;
                    if(final_pass) {
                        if(keep && (size_t)pos < n_raw) { d_out[pos] = d_leaves[k]; }
                        if(k + 1u == n_raw) {
                            const int64_t total_out = pos + keep;
                            d_hdr[1] = (int)total_out;
                            if(total_out != (int64_t)d_ro_mut[n_queries]) {
                                Kokkos::atomic_store(&d_hdr[3], 2);
                            }
                        }
                    }
                    pos += keep;
                });
        }

        lease_out.d_off      = pool.ro;
        lease_out.d_cands    = pool.out;
        lease_out.d_hdr      = pool.d_hdr;
        lease_out.h_hdr      = pool.h_hdr;
        lease_out.n_raw      = n_raw;
        lease_out.n_queries  = n_queries;
        lease_out.active     = true;
        lease_out.fused_eval = false;
        borrow_guard.transfer();
        return 1;
    } catch(...) {
        try { Kokkos::DefaultExecutionSpace().fence("modeb_raw_enqueue_unwind"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(7792, "mode_b_gpu_filter_drift_enqueue_device: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        if(drift_in_flight) {
            DomainExtentOutgrownLocal = 1;
            gpu_particles_arena_invalidate();
            gizmo_note_device_geometry_write();
            host_walk_shadow_mark_dirty_epoch();
            gizmo_fatal_hard_exit_reviewed(7792, "mode_b_gpu_filter_drift_enqueue_device: post-drift exception",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
#endif
}

bool mode_b_gpu_filter_drift_finish_device(ModeBDeviceFilteredLease &lease, bool eval_ok)
{
    if(!lease.active) {return eval_ok;}
    auto &pool = g_modeb_filter_pool;
    const size_t n_raw = lease.n_raw;
    const bool is_fused_eval = lease.fused_eval;
    const int *h_hdr = lease.h_hdr;
    lease.active = false;
    lease.d_off = nullptr;
    lease.d_cands = nullptr;
    lease.d_hdr = nullptr;
    lease.h_hdr = nullptr;
    lease.n_raw = 0;
    lease.n_queries = 0;
    lease.fused_eval = false;
    pool.in_use = 0;

    if(!eval_ok || !h_hdr) {
        pool.stale_bits_dirty = true;
        DomainExtentOutgrownLocal = 1;
        gpu_particles_arena_invalidate();
        gizmo_note_device_geometry_write();
        host_walk_shadow_mark_dirty_epoch();
        gizmo_fatal_hard_exit_reviewed(7792, "mode_b_gpu_filter_drift_finish_device: post-drift failure",
                                       __FILE__, __LINE__, __FUNCTION__);
    }

    const int h_n_stale = h_hdr[0];
    const int h_n_out   = h_hdr[1];
    const int h_outside = h_hdr[2];
    const int h_oob     = h_hdr[3];
    if(h_outside != 0) { DomainExtentOutgrownLocal = 1; }
    if(h_n_stale > 0) {
        gpu_particles_arena_invalidate();
#if BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
        gizmo_note_device_geometry_write();
#endif
        host_walk_shadow_mark_dirty_epoch();
    }
    const bool hdr_ok = (h_oob == 0 &&
                         h_n_stale >= 0 && (size_t)h_n_stale <= n_raw &&
                         h_n_out   >= 0 && (size_t)h_n_out   <= n_raw);
    if(!hdr_ok) {
        pool.stale_bits_dirty = true;
        DomainExtentOutgrownLocal = 1;
        gpu_particles_arena_invalidate();
        gizmo_note_device_geometry_write();
        host_walk_shadow_mark_dirty_epoch();
        if(h_oob == 1) {
            /* Raw leaf index out of bounds: eval kernel aborted before any pair/motion
             * work, and drift is idempotent at Ti_Current, so host fallback is safe. */
            return false;
        }
        gizmo_fatal_hard_exit_reviewed(7792, "mode_b_gpu_filter_drift_finish_device: inconsistent header after drift",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    pool.stale_bits_dirty = false;
#ifdef OTH_P0_SCOREBOARD
    mode_b_record_mbf_stats(/*is_fused=*/true, is_fused_eval, h_n_stale > 0, n_raw, (size_t)h_n_out);
#endif
    return true;
}

int mode_b_gpu_filter_drift_filter(const ModeBDeviceQuery *queries_host, int n_queries,
                                   const int *raw_row_off_host, const int *raw_leaves_host,
                                   size_t n_raw, unsigned int type_mask, int search_mode,
                                   mode_b_radius_policy_t radius_policy, double j_reach_scale,
                                   std::vector<int>& out_row_off, std::vector<int>& out_cands)
{
    /* Discrete-HBM fused stream-ordered path delegates directly to the shared enqueue/finish
     * core (zero duplicated kernels) and copies filtered offsets + candidates back to host. */
    {
        ModeBDeviceFilteredLease lease;
        if(mode_b_gpu_filter_drift_enqueue_device(queries_host, n_queries, raw_row_off_host, raw_leaves_host,
                                                  n_raw, type_mask, search_mode, radius_policy, j_reach_scale,
                                                  /*min_raw_override=*/0u, lease)) {
            const Kokkos::DefaultExecutionSpace exec;
            using Dev = GIZMO_KOKKOS_DEVICE_SPACE;
            using UV  = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            using HIm = Kokkos::View<int*, Kokkos::HostSpace, UV>;
            using DI  = Kokkos::View<const int*, Dev, UV>;
            bool dev_ok = false;
            try {
                out_row_off.resize((size_t)n_queries + 1u);
                Kokkos::deep_copy(exec, HIm(out_row_off.data(), (size_t)n_queries + 1u),
                                  DI(lease.d_off, (size_t)n_queries + 1u));
                Kokkos::deep_copy(exec, HIm(lease.h_hdr, 4u), DI(lease.d_hdr, 4u));
                exec.fence("modeb_raw_fused_hdr");
                dev_ok = (gizmo_gpu_check_last_error("modeb_raw_fused_hdr", n_queries, 0) == 0);
                if(dev_ok && lease.h_hdr[3] == 0 && lease.h_hdr[1] >= 0 && (size_t)lease.h_hdr[1] <= n_raw &&
                   out_row_off.back() == lease.h_hdr[1]) {
                    const int n_out = lease.h_hdr[1];
                    out_cands.resize((size_t)n_out);
                    if(n_out > 0) {
                        Kokkos::deep_copy(exec, HIm(out_cands.data(), (size_t)n_out), DI(lease.d_cands, (size_t)n_out));
                        exec.fence("modeb_raw_compact_done");
                        dev_ok = (gizmo_gpu_check_last_error("modeb_raw_compact_d2h", n_out, 0) == 0);
                    }
                } else if(dev_ok && lease.h_hdr[3] == 0 && out_row_off.back() != lease.h_hdr[1]) {
                    /* Host-observed offset mismatch after clean device fence: let finish_device treat as fatal. */
                    dev_ok = false;
                }
            } catch(...) {
                try { exec.fence("modeb_raw_fused_d2h_unwind"); } catch(...) {}
                dev_ok = false;
            }
            const bool ok = mode_b_gpu_filter_drift_finish_device(lease, dev_ok);
            if(!ok) { out_row_off.clear(); out_cands.clear(); }
            return ok ? 1 : 0;
        }
    }

    const size_t min_raw = mode_b_gpu_filter_min_raw();
    if(!queries_host || !raw_row_off_host || !raw_leaves_host || n_queries <= 0 ||
       n_raw < min_raw || n_raw > (256ULL * 1024ULL * 1024ULL / 16ULL) ||
       !gizmo_particle_storage_is_device_resident() || gizmo_gpu_default_space_is_host()) return 0;
    auto &pool = g_modeb_filter_pool;
    if(pool.closed || pool.in_use) return 0;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if(!gpu_particles_arena_valid()) gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data *pp = gpu_particles_arena_P();
    struct gas_cell_data *cell = gpu_particles_arena_CellP();
    if(!pp || (All.TotN_gas > 0 && !cell)) return 0;
    gx_walk_drift_tables_refresh();
    if(!g_walk_drift_tables_ok) return 0;

    struct ModeBFilterBorrow {
        int &flag;
        bool held = false;
        explicit ModeBFilterBorrow(int &f) : flag(f) {}
        ~ModeBFilterBorrow() { if(held) { flag = 0; } }
    } borrow_guard(pool.in_use);

    try {
        using Dev = GIZMO_KOKKOS_DEVICE_SPACE;
        using UV = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        using HQ = Kokkos::View<const ModeBDeviceQuery*, Kokkos::HostSpace, UV>;
        using HI = Kokkos::View<const int*, Kokkos::HostSpace, UV>;
        using HIm = Kokkos::View<int*, Kokkos::HostSpace, UV>;
        using DQ = Kokkos::View<ModeBDeviceQuery*, Dev, UV>;
        using DI = Kokkos::View<int*, Dev, UV>;

        const size_t nq = (size_t)n_queries;
        const integertime ti_now = All.Ti_Current;

        if(!mode_b_filter_pool_reserve(pool, nq, n_raw, /*want_bits_words=*/0u, /*with_fused_bufs=*/false)) {
            return 0;
        }
        borrow_guard.held = true;

        const Kokkos::DefaultExecutionSpace exec;
        DQ q(pool.q, nq);
        DI ro(pool.ro, nq + 1);
        DI leaves(pool.leaves, n_raw);
        DI counts(pool.counts, nq);
        unsigned char *d_keep = pool.keep;
        unsigned char *d_stale_flag = pool.stale_flag;
        int *d_counts = pool.counts;
        const int *d_ro = pool.ro;
        const ModeBDeviceQuery *d_q = pool.q;
        const int *d_leaves = pool.leaves;

        Kokkos::deep_copy(exec, q, HQ(queries_host, nq));
        Kokkos::deep_copy(exec, ro, HI(raw_row_off_host, nq + 1));
        Kokkos::deep_copy(exec, leaves, HI(raw_leaves_host, n_raw));

        const double growth_fac = kernel_radius_drift_max_growth_factor();
        const double min_kr = All.MinKernelRadius;
        const DriftKickTableView tables = g_walk_drift_tables;
        auto &hc = pool.hc;

        int64_t n_stale_ll = 0;
        Kokkos::parallel_reduce("modeb_raw_filter", Kokkos::RangePolicy<size_t>(exec, 0, n_raw),
            KOKKOS_LAMBDA(const size_t k, int64_t &l_stale) {
                const int aa = mode_b_gpu_raw_query(d_ro, n_queries, k);
                const int j = d_leaves[k];
                const unsigned char keep = (unsigned char)mode_b_gpu_leaf_accept(d_q[aa], j, type_mask, search_mode,
                                                                                 radius_policy, j_reach_scale,
                                                                                 growth_fac, min_kr, pp, cell,
                                                                                 ti_now, &tables, 1);
                d_keep[k] = keep;
                const unsigned char stale = (unsigned char)(keep && !particle_is_current(j, pp, ti_now));
                d_stale_flag[k] = stale;
                l_stale += stale;
            }, n_stale_ll);
        if(gizmo_gpu_check_last_error("modeb_raw_filter", (int)((n_raw > 2000000000ULL) ? 2000000000ULL : n_raw), 0) != 0) {
            out_row_off.clear(); out_cands.clear(); return 0;
        }
        auto &stale_h = pool.stale_h;
        auto &drifted = pool.drifted;
        if(n_stale_ll < 0 || (uint64_t)n_stale_ll > (uint64_t)n_raw) {
            out_row_off.clear(); out_cands.clear(); return 0;
        }
        const int n_stale = (int)n_stale_ll;
        if(n_stale > 0) {
            if(!mode_b_pool_grow_measured(pool.out, pool.out_cap, (size_t)n_stale, "modeb_pool_out")) return 0;
            DI stale(pool.out, (size_t)n_stale);
            int *d_stale = pool.out;
            int64_t scanned_stale = 0;
            Kokkos::parallel_scan("modeb_raw_stale_compact", Kokkos::RangePolicy<size_t>(exec, 0, n_raw),
                KOKKOS_LAMBDA(const size_t k, int64_t &pos, const bool final) {
                    const int64_t hit = d_stale_flag[k] ? 1 : 0;
                    if(final && hit && pos < n_stale_ll) {d_stale[pos] = d_leaves[k];}
                    pos += hit;
                }, scanned_stale);
            if(gizmo_gpu_check_last_error("modeb_raw_stale_compact", n_stale, 0) != 0 || scanned_stale != n_stale_ll) {
                out_row_off.clear(); out_cands.clear(); return 0;
            }
            stale_h.resize((size_t)n_stale);
            Kokkos::deep_copy(exec, HIm(stale_h.data(), (size_t)n_stale), stale);
            exec.fence("modeb_raw_filter_pre_drift");
            if(gizmo_gpu_check_last_error("modeb_raw_stale_d2h", n_stale, 0) != 0) {
                out_row_off.clear(); out_cands.clear(); return 0;
            }
            std::sort(stale_h.begin(), stale_h.end());
            stale_h.erase(std::unique(stale_h.begin(), stale_h.end()), stale_h.end());
            drifted.resize(stale_h.size());
            int n_drifted = 0;
            if(drift_particles_batch(stale_h.data(), (int)stale_h.size(), ti_now, drifted.data(), &n_drifted) != 0) return 0;
            if(n_drifted > 0) {
#if !BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
                if(ti_now == All.Ti_Current) {gizmo_mark_lazy_drift_dirty_indices(drifted.data(), n_drifted);}
                else
#endif
                {gizmo_mark_kernel_radius_dirty_indices(drifted.data(), n_drifted);}
            }
        }
        if(n_stale > 0) {
            Kokkos::parallel_for("modeb_raw_filter_post_drift", Kokkos::RangePolicy<size_t>(exec, 0, n_raw), KOKKOS_LAMBDA(size_t k) {
                if(!d_keep[k]) return;
                const int aa = mode_b_gpu_raw_query(d_ro, n_queries, k);
                d_keep[k] = (unsigned char)mode_b_gpu_leaf_accept(d_q[aa], d_leaves[k], type_mask,
                                                                  search_mode, radius_policy,
                                                                  j_reach_scale, growth_fac, min_kr,
                                                                  pp, cell, ti_now, &tables, 0);
            });
        }
        using CountTeamPol = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
        Kokkos::parallel_for("modeb_raw_counts", CountTeamPol(exec, n_queries, Kokkos::AUTO),
            KOKKOS_LAMBDA(const CountTeamPol::member_type &team) {
                const int aa = team.league_rank();
                const int lo = d_ro[aa];
                const int hi = d_ro[aa + 1];
                int sum = 0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, lo, hi),
                                        [&](const int k, int &acc) { acc += d_keep[k] ? 1 : 0; }, sum);
                if(team.team_rank() == 0) d_counts[aa] = sum;
            });
        hc.resize(nq);
        Kokkos::deep_copy(exec, HIm(hc.data(), nq), counts);
        exec.fence("modeb_raw_counts_d2h");
        if(gizmo_gpu_check_last_error("modeb_raw_counts", n_queries, 0) != 0) {
            out_row_off.clear(); out_cands.clear(); return 0;
        }
        out_row_off.assign(nq + 1, 0);
        for(int aa = 0; aa < n_queries; aa++) {
            if(hc[(size_t)aa] < 0) {out_row_off.clear(); out_cands.clear(); return 0;}
            out_row_off[(size_t)aa + 1] = out_row_off[(size_t)aa] + hc[(size_t)aa];
        }
        const int n_out = out_row_off.back();
        if(n_out < 0 || (size_t)n_out > n_raw) {
            out_row_off.clear(); out_cands.clear(); return 0;
        }
        out_cands.resize((size_t)n_out);
        if(n_out > 0) {
            if(!mode_b_pool_grow_measured(pool.out, pool.out_cap, (size_t)n_out, "modeb_pool_out")) {
                out_row_off.clear(); out_cands.clear(); return 0;
            }
            DI out(pool.out, (size_t)n_out);
            int *d_out = pool.out;
            const int64_t n_out_ll = (int64_t)n_out;
            int64_t scanned_out = 0;
            Kokkos::parallel_scan("modeb_raw_keep_compact", Kokkos::RangePolicy<size_t>(exec, 0, n_raw),
                KOKKOS_LAMBDA(const size_t k, int64_t &pos, const bool final) {
                    const int64_t keep = d_keep[k] ? 1 : 0;
                    if(final && keep && pos < n_out_ll) {d_out[pos] = d_leaves[k];}
                    pos += keep;
                }, scanned_out);
            if(gizmo_gpu_check_last_error("modeb_raw_keep_compact", n_out, 0) != 0 || scanned_out != n_out_ll) {
                out_row_off.clear(); out_cands.clear(); return 0;
            }
            Kokkos::deep_copy(exec, HIm(out_cands.data(), (size_t)n_out), out);
            exec.fence("modeb_raw_compact_done");
            if(gizmo_gpu_check_last_error("modeb_raw_compact_d2h", n_out, 0) != 0) {
                out_row_off.clear(); out_cands.clear(); return 0;
            }
        }
#ifdef OTH_P0_SCOREBOARD
        mode_b_record_mbf_stats(/*is_fused=*/false, /*is_fused_eval=*/false, n_stale > 0, n_raw, (size_t)n_out);
#endif
        return 1;
    } catch(...) {
        try { Kokkos::fence("modeb_raw_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "mode_b_gpu_filter_drift_filter: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        out_row_off.clear(); out_cands.clear(); return 0;
    }
}

/* TILE_PERIODIC_X/Y/Z defined in sfc_tiles.h (included via gpu_neighbor_list.h) */

/* The kept indexes (gpu_neighbor_list.h): the gas index, whose owned segment is kept across sync points,
 * and the all-types index, released at every sync point.  Both are built lazily by the first list build
 * that uses them. */
static gpu_spatial_index_t g_step_sidx{};
static gpu_spatial_index_t g_step_sidx_alltypes{};

/* Wave 26A sender state.  These are namespace-scope PODs deliberately: NVCC
 * and HIP must not materialize a function-local device object in a lambda. */
struct GxSenderLeafPair { int peer, node; };
struct GxSenderTopWalkNode { double center[3], half_len; float half_enclose; int leaf, next_rel, sib_rel; };
struct GxSenderOwnLeaf { int leaf; float half_len; int64_t recv_first, recv_end; };
using GxSenderReachEntry = SourceReachDeviceSnapshot::ReachEntry;
struct GxReverseRange { int first, count; };
struct SourceReachReverseSpan { int own_slot, first, count; };
using GxSenderRemoteLeaf = SourceReachRemoteLeafPrep;
struct GxSenderMirror {
    GxSenderTopWalkNode *top;
    GxSenderOwnLeaf *own;
    int *leaf_to_slot;
    GxSenderReachEntry *recv;
    bool recv_borrowed;
    GxSenderRemoteLeaf *remote;
    int *fallback_leaves;
    SourceReachFallbackCluster *fb_l1, *fb_l2;
    SourceReachReverseSpan *reverse_spans;
    GxReverseRange *reverse_ranges;
    SourceReachFallbackCluster *reverse_l1, *reverse_l2;
    int *leaf_node_off;
    float *widen_allowed, *growth_allowed;
    unsigned char *stale, *fb_flag;
    int cap_leaf_meta;
    long meta_tree_gen;
    uint64_t meta_build_gen;
    uint64_t stale_uploaded_epoch;
    bool reverse_built;
    bool rev_topo_valid;
    long rev_topo_tree_gen;
    uint64_t rev_topo_build_gen;
    int rev_topo_n_own, rev_topo_n_recv, rev_topo_spans;
    int reverse_n1, reverse_n2, cap_reverse_ranges;
    int n_reverse_spans, cap_reverse_spans, cap_reverse_l1, cap_reverse_l2;
    int n_top, n_own, n_leaf, n_recv, n_remote, n_fallback;
    int n_fb_l1, n_fb_l2;
    int cap_top, cap_own, cap_leaf, cap_recv, cap_remote, cap_fallback, cap_fb_l1, cap_fb_l2;
    int *top_parent;
    int *top_child_cnt;
    int *top_leaves;
    int *remote_top_node;
    double *top_j_ext;
    int *top_done;
    int n_top_leaves;
    int cap_top_parent, cap_top_j, cap_remote_top, cap_top_leaves;
    bool top_topo_ready;
    bool top_j_ready;
    long tree_epoch, map_gen;
    uint64_t build_gen, stale_epoch, bound_epoch;
    integertime ti_now;
    unsigned int type_mask;
    double j_reach_scale;
};
struct GxFlatRemoteCache {
    int *active_peers_d = nullptr;
    int *peer_to_idx_d = nullptr;
    int *peer_slice_off_d = nullptr;
    int *leaf_node_off_d = nullptr;
    int *leaf_domain_node_d = nullptr;
    SourceReachRemoteLeafPrep *remote_d = nullptr;
    SourceReachRemoteLeafPrep *remote_pin = nullptr;
    std::vector<int> leaf_node_off_host;
    int *pair_hit_cnt_d = nullptr;
    int64_t *pair_env_off_d = nullptr;
    int cap_peers = 0;
    int cap_peer_to_idx = 0;
    int cap_remote = 0;
    int cap_pairs = 0;
    int n_active_peers = 0;
    int n_remote = 0;
    bool remote_pin_inflight = false;
    bool remote_pin_failed = false;
    /* Static topology cache key */
    long topo_tree_gen = -1;
    int topo_ntopleaves = 0;
    int topo_ntopnodes = 0;
    int topo_ntask = 0;
    int topo_node_base = -1;
    int topo_self = -1;
    /* Dynamic bounds cache key */
    long bounds_tree_gen = -1;
    uint64_t bounds_epoch = 0;
    integertime bounds_ti = -1;
    unsigned int bounds_mask = 0;
    double bounds_jscale = 0.0;
    int bounds_authority = 0;
};
struct GxSenderWorkspace {
    gx_query_t *queries_d = nullptr;
    int *env_count_d = nullptr, *status_d = nullptr;
    unsigned char *fallback_d = nullptr;
    int *retry_rows_d = nullptr;
    int *retry_leaves_d = nullptr;
    GxSenderLeafPair *retry_pairs_d = nullptr;
    int retry_rows_cap = 0;
    gx_export_envelope_t *envelopes_d = nullptr;
    int *capture_d = nullptr;
    int64_t *peer_counts_d = nullptr, *peer_offsets_d = nullptr, *peer_cursor_d = nullptr;
    int *send_counts_d = nullptr, *send_displs_d = nullptr;
    int *hybrid_meta_d = nullptr;
    int cap_hybrid_meta = 0;
    int cap_queries = 0;
    int64_t cap_envelopes = 0;
    int cap_peers = 0;
    gx_query_t *queries_pin = nullptr;
    int queries_pin_cap = 0;
    int *status_pin = nullptr;
    int64_t *total_env_pin = nullptr;
    gx_export_envelope_t *envelopes_pin = nullptr;
    std::vector<gx_export_envelope_t> envelopes_host;
    int *send_counts_pin = nullptr, *send_displs_pin = nullptr;
    int64_t envelopes_pin_cap = 0;
    unsigned char *fallback_pin = nullptr;
    int fallback_pin_cap = 0;
    gx_query_t *fb_queries_d = nullptr;
    gx_query_t *fb_queries_pin = nullptr;
    int fb_queries_cap = 0;
    int fb_queries_pin_cap = 0;
    GxSenderMirror mirror{};
    GxFlatRemoteCache flat{};
    GxSenderRoutingNode *routing = nullptr;
    int routing_cap = 0, routing_base = -1, routing_top_count = 0;
    int routing_foreign_base = -1, routing_pseudo_start = -1;
    long routing_generation = -1;
    uint64_t routing_bound_epoch = 0;
    integertime routing_time = -1;
};
static GxSenderWorkspace g_gx_sender_ws;
static int gx_device_tree_view_build_impl(struct GxDeviceTreeView *out, int local_particle_slots,
                                          const char *caller, bool widen_on_open);

static void gx_sender_free_ptr(void *p) {if(p) {gizmo_gpu_free_device_unfenced(p);}}
static void gx_sender_release_reverse_index(GxSenderMirror &m)
{
    gx_sender_free_ptr(m.reverse_spans); m.reverse_spans = nullptr; m.cap_reverse_spans = 0;
    gx_sender_free_ptr(m.reverse_ranges); m.reverse_ranges = nullptr; m.cap_reverse_ranges = 0;
    gx_sender_free_ptr(m.reverse_l1); m.reverse_l1 = nullptr; m.cap_reverse_l1 = 0;
    gx_sender_free_ptr(m.reverse_l2); m.reverse_l2 = nullptr; m.cap_reverse_l2 = 0;
    m.n_reverse_spans = 0;
    m.reverse_n1 = 0;
    m.reverse_n2 = 0;
    m.rev_topo_valid = false;
    m.rev_topo_tree_gen = -1;
    m.rev_topo_build_gen = 0;
    m.rev_topo_n_own = 0;
    m.rev_topo_n_recv = 0;
    m.rev_topo_spans = 0;
}

static void gx_sender_mirror_release()
{
    Kokkos::fence("gx_sender_mirror_release");
    gx_sender_free_ptr(g_gx_sender_ws.mirror.top); gx_sender_free_ptr(g_gx_sender_ws.mirror.own);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.leaf_to_slot);
    if(!g_gx_sender_ws.mirror.recv_borrowed) {gx_sender_free_ptr(g_gx_sender_ws.mirror.recv);}
    gx_sender_free_ptr(g_gx_sender_ws.mirror.remote); gx_sender_free_ptr(g_gx_sender_ws.mirror.fallback_leaves);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.fb_l1); gx_sender_free_ptr(g_gx_sender_ws.mirror.fb_l2);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.leaf_node_off);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.widen_allowed);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.growth_allowed);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.stale);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.fb_flag);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.top_parent);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.top_child_cnt);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.top_leaves);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.remote_top_node);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.top_j_ext);
    gx_sender_free_ptr(g_gx_sender_ws.mirror.top_done);
    gx_sender_release_reverse_index(g_gx_sender_ws.mirror);
    g_gx_sender_ws.mirror = GxSenderMirror{};
}
void gx_sender_invalidate_srm_recv()
{
    auto &m = g_gx_sender_ws.mirror;
    if(m.recv_borrowed) {
        /* Drain any in-flight stream-ordered cover/walk readers before SRM frees the buffer. */
        Kokkos::fence("gx_sender_invalidate_srm_recv");
        m.recv = nullptr;
        m.recv_borrowed = false;
        m.build_gen = 0;
        m.reverse_built = false;
        m.rev_topo_valid = false;
    }
}

static void gx_sender_flat_release()
{
    auto &f = g_gx_sender_ws.flat;
    if(f.active_peers_d || f.peer_to_idx_d || f.peer_slice_off_d || f.leaf_node_off_d || f.leaf_domain_node_d
       || f.remote_d || f.remote_pin || f.pair_hit_cnt_d || f.pair_env_off_d) {
        Kokkos::fence("gx_sender_flat_release");
    }
    gx_sender_free_ptr(f.active_peers_d);
    gx_sender_free_ptr(f.peer_to_idx_d);
    gx_sender_free_ptr(f.peer_slice_off_d);
    gx_sender_free_ptr(f.leaf_node_off_d);
    gx_sender_free_ptr(f.leaf_domain_node_d);
    gx_sender_free_ptr(f.remote_d);
    gizmo_gpu_free_pinned_host(f.remote_pin);
    gx_sender_free_ptr(f.pair_hit_cnt_d);
    gx_sender_free_ptr(f.pair_env_off_d);
    f = GxFlatRemoteCache{};
}

static void gx_sender_workspace_release()
{
    gx_sender_mirror_release();
    gx_sender_flat_release();
    gx_sender_free_ptr(g_gx_sender_ws.routing);
    gx_sender_free_ptr(g_gx_sender_ws.fb_queries_d);
    gx_sender_free_ptr(g_gx_sender_ws.queries_d);
    gx_sender_free_ptr(g_gx_sender_ws.env_count_d);
    gx_sender_free_ptr(g_gx_sender_ws.fallback_d);
    gx_sender_free_ptr(g_gx_sender_ws.status_d);
    gx_sender_free_ptr(g_gx_sender_ws.retry_rows_d);
    gx_sender_free_ptr(g_gx_sender_ws.retry_leaves_d);
    gx_sender_free_ptr(g_gx_sender_ws.retry_pairs_d);
    g_gx_sender_ws.retry_rows_cap = 0;
    gx_sender_free_ptr(g_gx_sender_ws.envelopes_d);
    gx_sender_free_ptr(g_gx_sender_ws.capture_d);
    gx_sender_free_ptr(g_gx_sender_ws.peer_counts_d);
    gx_sender_free_ptr(g_gx_sender_ws.peer_offsets_d);
    gx_sender_free_ptr(g_gx_sender_ws.peer_cursor_d);
    gx_sender_free_ptr(g_gx_sender_ws.send_counts_d);
    gx_sender_free_ptr(g_gx_sender_ws.send_displs_d);
    gx_sender_free_ptr(g_gx_sender_ws.hybrid_meta_d);
    gizmo_gpu_free_pinned_host(g_gx_sender_ws.queries_pin);
    gizmo_gpu_free_pinned_host(g_gx_sender_ws.status_pin);
    gizmo_gpu_free_pinned_host(g_gx_sender_ws.total_env_pin);
    gizmo_gpu_free_pinned_host(g_gx_sender_ws.envelopes_pin);
    gizmo_gpu_free_pinned_host(g_gx_sender_ws.send_counts_pin);
    gizmo_gpu_free_pinned_host(g_gx_sender_ws.send_displs_pin);
    gizmo_gpu_free_pinned_host(g_gx_sender_ws.fallback_pin);
    gizmo_gpu_free_pinned_host(g_gx_sender_ws.fb_queries_pin);
    g_gx_sender_ws = GxSenderWorkspace{};
}


gpu_spatial_index_t *gpu_step_sidx_ptr(void) { return &g_step_sidx; }
gpu_spatial_index_t *gpu_step_sidx_alltypes_ptr(void) { return &g_step_sidx_alltypes; }


/* A particle moved or its reach changed (gpu_neighbor_list.h).  Each kept owned segment registers its
 * source range with the dirty tracker, so a mark reaches every segment that holds the particle, and the
 * leaf mirror takes the position from it; the ghost-exchange supply cache holds membership only and
 * needs none. */
#ifdef TRANSPORT_SUBCYCLE
static std::atomic<uint64_t> g_sym_geometry_epoch{0};

uint64_t gizmo_sym_geometry_epoch()
{
    return g_sym_geometry_epoch.load(std::memory_order_relaxed);
}

static void ngl_note_geometry_write()
{
    g_sym_geometry_epoch.fetch_add(1, std::memory_order_relaxed);
}
#else
static inline void ngl_note_geometry_write() {}
#endif

void gizmo_note_device_geometry_write() {ngl_note_geometry_write();}

void gizmo_mark_lazy_drift_dirty_indices(const int *indices, int n)
{
    // A same-time prediction materialized by a mesh walk changes the index's
    // stored particle data. The symmetric CSR already drifted and exact-tested
    // every conservative candidate for its rows at this time.
    gpu_dirty_tracker_mark_indices(indices, n, GPU_DIRTY_FIELD_SPATIAL);
}

void gizmo_mark_kernel_radius_dirty_indices(const int *indices, int n)
{
    if(!indices || n <= 0) return;
    ngl_note_geometry_write();
    gpu_dirty_tracker_mark_indices(indices, n, GPU_DIRTY_FIELD_SPATIAL);
}
void gizmo_mark_kernel_radius_dirty_range(int start, int end)
{
    if(end <= start) return;
    ngl_note_geometry_write();
    gpu_dirty_tracker_mark_range(start, end, GPU_DIRTY_FIELD_SPATIAL);
}
void gizmo_mark_kernel_radius_only_dirty_indices(const int *indices, int n)
{
    if(!indices || n <= 0) return;
    ngl_note_geometry_write();
    gpu_dirty_tracker_mark_indices(indices, n, GPU_DIRTY_FIELD_RADIUS);
    nlr_mode_b_sym_step_cache_invalidate();
}
void gizmo_mark_position_dirty_indices(const int *indices, int n)
{
    if(!indices || n <= 0) return;
    ngl_note_geometry_write();
    gpu_dirty_tracker_mark_indices(indices, n, GPU_DIRTY_FIELD_POSITION);
    nlr_mode_b_sym_step_cache_invalidate();
}
void gizmo_mark_nongas_position_dirty_indices(const int *indices, int n)
{
    if(!indices || n <= 0) return;
    gpu_dirty_tracker_mark_indices(indices, n, GPU_DIRTY_FIELD_POSITION);
    nlr_mode_b_sym_step_cache_invalidate();
}
void gizmo_mark_type_dirty(int particle)
{
    if(particle >= 0) {
        gpu_dirty_tracker_mark_indices(&particle, 1, GPU_DIRTY_FIELD_TYPE);
        nlr_mode_b_sym_step_cache_invalidate();
    }
}

/* ---- The device leaf mirror (neighbor_list.h).  Position and type of every tree particle slot, indexed by
 * particle index, sized to the slots a walk can reach (with headroom, and grown -- then filled whole -- when a
 * later walk can reach further, which is also how a live insertion past the end is taken in).  One dirty-tracker
 * registration on POSITION|TYPE feeds it (drifts mark it through the spatial marks; non-drift position writers
 * and type changes mark it explicitly), and a slots-moved count forces a whole fill after a decomposition or a
 * rearrangement, steps which already pay O(N).  Every other refresh is O(marked slots), and nothing here runs
 * until a device walk asks for the mirror, so a step whose walks all stay on the host never touches it. ---- */
static Vec3<MyDouble>     *g_leaf_pos = nullptr;
static unsigned char      *g_leaf_type = nullptr;
static int                 g_leaf_capacity = 0;
static gpu_dirty_handle_t  g_leaf_dirty = -1;
static int                 g_leaf_unavailable = 0;      /* setup failed: not retried until the tree is released */
static unsigned long long  g_leaf_slots_moved = 1;          /* bumped whenever particles change slots */
static unsigned long long  g_leaf_slots_moved_filled = 0;   /* its value at the last whole fill */
/* Marked slots above which the next use fills the mirror whole instead of slot by slot.  This is the value
 * the mirror's performance was measured with end to end (upkeep well under 1% of the walk it serves); the
 * crossover between the two refresh forms has not been priced on its own. */
#define LEAF_MIRROR_WHOLE_FILL_THRESHOLD (1 << 18)

void gpu_leaf_mirror_note_slots_moved(void)
{
    g_leaf_slots_moved++;
    nlr_mode_b_sym_step_cache_invalidate();
}

void gpu_leaf_mirror_release(void)
{
    if(g_leaf_pos || g_leaf_type) {
        Kokkos::fence("gpu_leaf_mirror_release");
        if(g_leaf_pos)  {gizmo_gpu_free_device_unfenced(g_leaf_pos);  g_leaf_pos = nullptr;}
        if(g_leaf_type) {gizmo_gpu_free_device_unfenced(g_leaf_type); g_leaf_type = nullptr;}
    }
    gpu_dirty_tracker_unregister(g_leaf_dirty); g_leaf_dirty = -1;
    g_leaf_capacity = 0;
    g_leaf_slots_moved_filled = 0;
    g_leaf_unavailable = 0;
}

struct LeafMirrorCollect {std::vector<int> *list; int limit;};
static void leaf_mirror_collect_cb(int j, void *userdata)
{
    LeafMirrorCollect *c = (LeafMirrorCollect *) userdata;
    if(j >= 0 && j < c->limit) {c->list->push_back(j);}
}

GxLeafMirrorView gx_leaf_mirror_current(int n_reachable)
{
    const GxLeafMirrorView none;
    const int slots = All.TreeParticleSlots;
    if(g_leaf_unavailable || slots <= 0 || n_reachable <= 0 || n_reachable > slots || n_reachable > NumPart) {return none;}
    if(g_leaf_capacity < n_reachable) {
        const int capacity = (n_reachable + n_reachable / 8 + 1 < slots) ? (n_reachable + n_reachable / 8 + 1) : slots;
        /* Both arrays and the registration, or none of them: nothing partial is ever published.  A refusal
         * (device memory, or no free tracker slot) leaves this rank on the particle records until the tree
         * is next released, rather than retrying the same allocation on every batch. */
        gpu_leaf_mirror_release();
        Vec3<MyDouble> *pos  = (Vec3<MyDouble> *) gizmo_gpu_alloc_device((size_t)capacity * sizeof(Vec3<MyDouble>), "leaf_mirror_pos");
        unsigned char  *type = (unsigned char *) gizmo_gpu_alloc_device((size_t)capacity * sizeof(unsigned char), "leaf_mirror_type");
        const gpu_dirty_handle_t dirty = (pos && type) ?
            gpu_dirty_tracker_register(0, capacity, 0, GPU_DIRTY_FIELD_POSITION | GPU_DIRTY_FIELD_TYPE, LEAF_MIRROR_WHOLE_FILL_THRESHOLD) : -1;
        if(dirty < 0) {
            if(pos)  {gizmo_gpu_free_device(pos);}
            if(type) {gizmo_gpu_free_device(type);}
            g_leaf_unavailable = 1;
            return none;
        }
        g_leaf_pos = pos; g_leaf_type = type; g_leaf_dirty = dirty; g_leaf_capacity = capacity;
        g_leaf_slots_moved_filled = 0;
    }
    struct particle_data *Pd = P;
    Vec3<MyDouble> *lp = g_leaf_pos;
    unsigned char  *lt = g_leaf_type;
    const int n_live = (NumPart < g_leaf_capacity) ? NumPart : g_leaf_capacity;
    if(g_leaf_slots_moved_filled != g_leaf_slots_moved || gpu_dirty_tracker_is_all_dirty(g_leaf_dirty)) {
        Kokkos::parallel_for("leaf_mirror_fill", n_live, KOKKOS_LAMBDA(int j) {lp[j] = Pd[j].Pos; lt[j] = (unsigned char)Pd[j].Type;});
        Kokkos::fence();
        gpu_dirty_tracker_clear(g_leaf_dirty);
        g_leaf_slots_moved_filled = g_leaf_slots_moved;
    } else if(gpu_dirty_tracker_popcount(g_leaf_dirty) > 0) {
        static std::vector<int> marked; marked.clear();
        LeafMirrorCollect collect = {&marked, n_live};
        gpu_dirty_tracker_consume(g_leaf_dirty, leaf_mirror_collect_cb, &collect);
        const int n_marked = (int) marked.size();
        if(n_marked > 0) {
            int *idx = (int *) gizmo_gpu_alloc_shared((size_t)n_marked * sizeof(int), "leaf_mirror_marked");
            if(!idx) {g_leaf_slots_moved_filled = 0; return none;}   /* the marks are consumed: the next use fills whole */
            for(int k = 0; k < n_marked; k++) {idx[k] = marked[k];}
            Kokkos::parallel_for("leaf_mirror_refresh", n_marked, KOKKOS_LAMBDA(int k) {
                const int j = idx[k]; lp[j] = Pd[j].Pos; lt[j] = (unsigned char)Pd[j].Type;});
            Kokkos::fence();
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(idx);
        }
    }
    GxLeafMirrorView view;
    view.pos = g_leaf_pos; view.type = g_leaf_type;
    return view;
}

/* The owned particles' epoch: bumped whenever an index's rows over the owned
 * particles stop describing them in a way the particle count cannot show (see
 * gpu_sidx_notify_owned_changed). gpu_ngb_list_build stamps it into each index at
 * build and requires it to still match before reusing it. The imported particles
 * need no counter here: the ghost exchange already records whether a pool is live
 * and which import produced it (ghost_pool_is_live, ghost_provenance_epoch). */
static uint64_t g_sidx_owned_epoch = 0;

/* Deferred motion-bound raise records for g_step_sidx: computed on the host when velocities
 * change (preserving the peak motion range and immediate non-finite check), then uploaded and
 * applied in one batch only if g_step_sidx is actually queried by a GPU neighbour-list build. */
struct SidxRaiseRecord;
static std::vector<SidxRaiseRecord> *g_step_sidx_pending_motion = nullptr;
static constexpr size_t SIDX_PENDING_MOTION_CAP = 262144;
static void sidx_clear_pending_motion(void);

void gpu_sidx_notify_owned_changed(void)
{
    g_sidx_owned_epoch++;
    sidx_clear_pending_motion();
}

/* Particles that stopped being gas in place, counted; see gpu_sidx_notify_member_lost. */
static uint64_t g_sidx_member_loss_epoch = 0;

void gpu_sidx_notify_member_lost(int particle)
{
    g_sidx_member_loss_epoch++;
    gpu_dirty_tracker_mark_indices(&particle, 1, GPU_DIRTY_FIELD_ALL);   /* the gas index retires its slot at its next maintenance */
}

/* The order peano_hilbert_order last left the rank's particles in, recorded with the layout change that
 * followed it (gpu_sidx_notify_owned_changed): it holds while the owned epoch, the time and the particle
 * count are the ones recorded, and the next layout change of any kind advances the epoch. */
static struct {int valid; uint64_t owned_epoch; integertime ti; int num_part;} g_sidx_particles_ordered = {0, 0, 0, 0};

void gpu_sidx_notify_owned_reordered(void)
{
    gpu_sidx_notify_owned_changed();
    g_sidx_particles_ordered.valid = 1;
    g_sidx_particles_ordered.owned_epoch = g_sidx_owned_epoch;
    g_sidx_particles_ordered.ti = gizmo_host_ti_current();
    g_sidx_particles_ordered.num_part = NumPart;
}

/* Whether the particles [0, owned_end) are still in the order that decomposition left them in, at this
 * time.  That decomposition drifted every particle to this time, wrapped them into the box and measured
 * the extent around them before ordering them, so each is current and inside the key extent: a segment
 * built over them now needs no keys and no sort.  Order is a performance property of the tiles, never a
 * correctness one. */
static int sidx_particles_still_ordered(int owned_end, integertime t_now)
{
    return g_sidx_particles_ordered.valid && g_sidx_particles_ordered.owned_epoch == g_sidx_owned_epoch &&
           g_sidx_particles_ordered.ti == t_now && g_sidx_particles_ordered.num_part == owned_end;
}


/* A new sync point.  The gas index is KEPT: it describes its members as of its reference time, and
 * every walk reads it at the time of the search (sfc_tiles.h), so a drift needs nothing here.  The
 * all-types index is not kept -- only the gas index has its bounds raised when its members are kicked
 * or their motion is written -- so it is released, and the first sink call of the sync point rebuilds it. */
void gpu_step_sidx_invalidate(void)
{
    gpu_spatial_index_free(&g_step_sidx_alltypes);
}

void gpu_step_sidx_invalidate_full(void)
{
    gpu_spatial_index_free(&g_step_sidx_alltypes);
    gpu_spatial_index_free(&g_step_sidx);
}


/* How far a tile's box can grow per unit drift interval, relative to its own size or reach.  Once that
 * growth times the interval since the index was built passes SIDX_MAX_BOX_GROWTH, searching the kept
 * index costs more than rebuilding it.  Performance only: a value that lags a raise delays a rebuild and
 * never admits a wrong answer. */
static constexpr double SIDX_MAX_BOX_GROWTH = 1.0;

/* The search size, as a fraction of the segment's source particles (the rank's own particles it is built
 * over, owned_end; the 1% was measured with this denominator), above which a segment whose members are all
 * current is rebuilt rather than read in its drifted frame.  A drifted-frame walk costs several times an
 * exact one per query (a motion envelope per node and per candidate), while a build costs per member;
 * measured, the two balance near a search of one percent of the source range.  An internal performance
 * heuristic: either choice gives the same list. */
static constexpr double SIDX_FRESH_SEARCH_FRACTION = 0.01;

KOKKOS_INLINE_FUNCTION
static double sidx_tile_looseness_eval(const double lo[3], const double hi[3],
                                       const double u_min[3], const double u_max[3],
                                       double rho, double hmax)
{
    double w = 0;
    for(int k = 0; k < 3; k++) {
        const double growth = (u_max[k] - u_min[k]) + 2.0 * rho;
        if(!(growth > 0)) {continue;}
        double size = hi[k] - lo[k];
        if(hmax > size) {size = hmax;}
        const double r = (size > 0) ? growth / size : MAX_REAL_NUMBER;
        if(r > w) {w = r;}
    }
    return w;
}

KOKKOS_INLINE_FUNCTION
double sidx_tile_looseness(const sfc_tile_t &tile)
{
    return sidx_tile_looseness_eval(tile.lo, tile.hi, tile.u_min, tile.u_max, tile.rho, tile.hmax);
}

/* Concurrent-writer variant: reads mutable motion/reach bounds atomically while other threads
 * may be widening the same tile via sidx_widen(). tile->lo/hi are immutable after build. */
KOKKOS_INLINE_FUNCTION
double sidx_tile_looseness_atomic(sfc_tile_t *tile)
{
    double u_min[3], u_max[3];
    for(int k = 0; k < 3; k++) {
        u_min[k] = Kokkos::atomic_load(&tile->u_min[k]);
        u_max[k] = Kokkos::atomic_load(&tile->u_max[k]);
    }
    return sidx_tile_looseness_eval(tile->lo, tile->hi, u_min, u_max,
                                    Kokkos::atomic_load(&tile->rho),
                                    Kokkos::atomic_load(&tile->hmax));
}

/* Persistent grow-only device + pinned-host pool for non-maintained (ghost) SIDX segments.
 * Eliminates per-step Kokkos::fence + 4 hipMalloc/hipFree + 3 pageable deep_copy fences across
 * thousands of small/medium active steps while staying strictly stream-ordered on the default
 * execution instance. Reclaimed in gpu_ngb_build_scratch_trim_if_idle / gpu_ngb_build_scratch_release. */
struct SidxGhostDevPool {
    sfc_tile_t      *d_tiles        = nullptr;
    size_t           cap_tiles      = 0;
    tile_bvh_node_t *d_bvh          = nullptr;
    size_t           cap_bvh        = 0;
    int             *d_pool         = nullptr;
    size_t           cap_pool       = 0;
    double          *d_rows         = nullptr;
    size_t           cap_rows       = 0;
    int             *d_level_tmp    = nullptr;
    size_t           cap_level_tmp  = 0;
    int             *d_leaf_tmp     = nullptr;
    size_t           cap_leaf_tmp   = 0;
    int             *d_members_tmp  = nullptr;
    size_t           cap_members_tmp = 0;
    Morton128       *d_keys_tmp     = nullptr;
    size_t           cap_keys_tmp   = 0;
    tile_bvh_node_t *h_bvh_pin      = nullptr;
    size_t           cap_h_bvh      = 0;
    int             *h_level_pin    = nullptr;
    size_t           cap_h_level    = 0;
    int             *h_leaf_pin     = nullptr;
    size_t           cap_h_leaf     = 0;
    int             *d_small_meta   = nullptr; /* [0]=refused, [1]=not_current, [2]=ntiles, [3]=nnodes */
    int             *h_small_meta_pin = nullptr;
    bool             in_use         = false;
    bool             bvh_growing    = false;
    bool             bvh_in_use     = false;
    bool             scratch_in_use = false;
    bool             small_meta_growing = false;
    bool             small_meta_in_use  = false;

    static constexpr size_t MAX_RETAIN_BYTES = (size_t)32 << 20;

    bool owns(const gpu_index_segment_t *seg) const {
        return seg && d_tiles && seg->d_tiles == d_tiles;
    }

    size_t device_bytes() const {
        return cap_tiles + cap_bvh + cap_pool + cap_rows + cap_level_tmp + cap_leaf_tmp
             + cap_members_tmp + cap_keys_tmp
             + (d_small_meta ? 4u * sizeof(int) : 0u);
    }

    bool ensure_small_meta() {
        if(small_meta_in_use || small_meta_growing) {return false;}
        if(d_small_meta && h_small_meta_pin) {return true;}
        if(gizmo_gpu_default_space_is_host()) {return false;}
        if(device_bytes() + 4u * sizeof(int) > MAX_RETAIN_BYTES) {return false;}
        struct MetaGrowGuard {
            bool &flag;
            explicit MetaGrowGuard(bool &f) : flag(f) {flag = true;}
            ~MetaGrowGuard() {flag = false;}
        } grow_guard(small_meta_growing);
        if(!d_small_meta) {
            d_small_meta = (int *)gizmo_gpu_alloc_device(4u * sizeof(int), "ngl_sidx_gpool_meta_d");
            if(!d_small_meta) {return false;}
        }
        if(!h_small_meta_pin) {
            h_small_meta_pin = (int *)gizmo_gpu_alloc_pinned_host(4u * sizeof(int), "ngl_sidx_gpool_meta_p");
            if(!h_small_meta_pin) {return false;}
        }
        return true;
    }

    bool acquire_scratch(size_t b_members, size_t b_keys, int **out_members, Morton128 **out_keys) {
        *out_members = nullptr;
        *out_keys = nullptr;
        if(scratch_in_use || bvh_growing || gizmo_gpu_default_space_is_host()) {return false;}
        const size_t next_m = (b_members > cap_members_tmp) ? std::max(b_members, b_members + (b_members >> 2)) : cap_members_tmp;
        const size_t next_k = (b_keys > cap_keys_tmp) ? std::max(b_keys, b_keys + (b_keys >> 2)) : cap_keys_tmp;
        const size_t base_other = cap_tiles + cap_bvh + cap_pool + cap_rows + cap_level_tmp + cap_leaf_tmp;
        if(base_other + next_m + next_k > MAX_RETAIN_BYTES) {return false;}
        scratch_in_use = true;
        struct Rollback {
            bool &flag;
            bool committed = false;
            ~Rollback() {if(!committed) {flag = false;}}
        } rb{scratch_in_use};
        const bool need_grow = (b_members > cap_members_tmp) || (b_keys > cap_keys_tmp);
        if(need_grow) {
            if(cap_members_tmp > 0 || cap_keys_tmp > 0) {Kokkos::fence("sidx_ghost_scratch_grow");}
            auto grow_buf = [](void **ptr, size_t &cap, size_t need, size_t target, const char *lbl) -> bool {
                if(need == 0 || (need <= cap && *ptr)) {return true;}
                void *fresh = gizmo_gpu_alloc_device(target, lbl);
                if(!fresh && target > need) {
                    target = need;
                    fresh = gizmo_gpu_alloc_device(target, lbl);
                }
                if(!fresh) {return false;}
                if(*ptr) {gizmo_gpu_free_device_unfenced(*ptr);}
                *ptr = fresh;
                cap = target;
                return true;
            };
            if(!grow_buf((void **)&d_members_tmp, cap_members_tmp, b_members, next_m, "ngl_sidx_gpool_mem_d") ||
               !grow_buf((void **)&d_keys_tmp,    cap_keys_tmp,    b_keys,    next_k, "ngl_sidx_gpool_key_d")) {
                return false;
            }
        }
        *out_members = (b_members > 0) ? d_members_tmp : nullptr;
        *out_keys    = (b_keys > 0)    ? d_keys_tmp    : nullptr;
        rb.committed = true;
        return true;
    }

    bool acquire_kept(gpu_index_segment_t *seg, size_t b_tiles, size_t b_bvh, size_t b_pool, size_t b_rows) {
        if(in_use || gizmo_gpu_default_space_is_host()) {return false;}
        const size_t next_t = (b_tiles > cap_tiles) ? std::max(b_tiles, b_tiles + (b_tiles >> 2)) : cap_tiles;
        const size_t next_b = (b_bvh   > cap_bvh)   ? std::max(b_bvh,   b_bvh   + (b_bvh   >> 2)) : cap_bvh;
        const size_t next_p = (b_pool  > cap_pool)  ? std::max(b_pool,  b_pool  + (b_pool  >> 2)) : cap_pool;
        const size_t next_r = (b_rows  > cap_rows)  ? std::max(b_rows,  b_rows  + (b_rows  >> 2)) : cap_rows;
        const size_t other = cap_level_tmp + cap_leaf_tmp + cap_members_tmp + cap_keys_tmp;
        if(other + next_t + next_b + next_p + next_r > MAX_RETAIN_BYTES) {return false;}
        /* Mark in_use BEFORE the first allocation so HBM pressure reclamation during
         * a later grow_buf call cannot trim earlier buffers out from under this build. */
        in_use = true;
        const bool need_grow = (b_tiles > cap_tiles) || (b_bvh > cap_bvh) || (b_pool > cap_pool) || (b_rows > cap_rows);
        if(need_grow) {
            if(device_bytes() > 0) {Kokkos::fence("sidx_ghost_pool_grow");}
            auto grow_buf = [](void **ptr, size_t &cap, size_t need, const char *lbl) -> bool {
                if(need <= cap && *ptr) {return true;}
                const size_t next = std::max(need, need + (need >> 2));
                void *fresh = gizmo_gpu_alloc_device(next, lbl);
                if(!fresh) {return false;}
                if(*ptr) {gizmo_gpu_free_device_unfenced(*ptr);}
                *ptr = fresh;
                cap = next;
                return true;
            };
            if(!grow_buf((void **)&d_tiles, cap_tiles, b_tiles, "ngl_sidx_gpool_tiles") ||
               !grow_buf((void **)&d_bvh,   cap_bvh,   b_bvh,   "ngl_sidx_gpool_bvh")   ||
               !grow_buf((void **)&d_pool,  cap_pool,  b_pool,  "ngl_sidx_gpool_pool")  ||
               !grow_buf((void **)&d_rows,  cap_rows,  b_rows,  "ngl_sidx_gpool_rows")) {
                in_use = false;
                return false;
            }
        }
        seg->d_tiles = d_tiles;
        seg->d_bvh = d_bvh;
        seg->d_pool = d_pool;
        seg->d_compact_xyzh = d_rows;
        return true;
    }

    bool ensure_bvh_upload(size_t nnodes, size_t ntiles) {
        const size_t b_bvh = nnodes * sizeof(tile_bvh_node_t);
        const size_t b_lvl = nnodes * sizeof(int);
        const size_t b_leaf = ntiles * sizeof(int);
        const size_t next_l = (b_lvl  > cap_level_tmp) ? std::max(b_lvl,  b_lvl  + (b_lvl  >> 2)) : cap_level_tmp;
        const size_t next_f = (b_leaf > cap_leaf_tmp)  ? std::max(b_leaf, b_leaf + (b_leaf >> 2)) : cap_leaf_tmp;
        const size_t other = cap_tiles + cap_bvh + cap_pool + cap_rows + cap_members_tmp + cap_keys_tmp;
        if(other + next_l + next_f > MAX_RETAIN_BYTES) {return false;}
        struct BvhGrowGuard {
            bool &flag;
            explicit BvhGrowGuard(bool &f) : flag(f) {flag = true;}
            ~BvhGrowGuard() {flag = false;}
        } grow_guard(bvh_growing);
        const bool grow_dev = (b_lvl > cap_level_tmp) || (b_leaf > cap_leaf_tmp);
        const bool grow_pin = (b_bvh > cap_h_bvh) || (b_lvl > cap_h_level) || (b_leaf > cap_h_leaf);
        if(grow_dev || grow_pin) {
            if(cap_level_tmp || cap_leaf_tmp || cap_h_bvh || cap_h_level || cap_h_leaf) {
                Kokkos::fence("sidx_ghost_bvh_pin_grow");
            }
            auto grow_d = [](void **ptr, size_t &cap, size_t need, const char *lbl) -> bool {
                if(need <= cap && *ptr) {return true;}
                const size_t next = std::max(need, need + (need >> 2));
                void *fresh = gizmo_gpu_alloc_device(next, lbl);
                if(!fresh) {return false;}
                if(*ptr) {gizmo_gpu_free_device_unfenced(*ptr);}
                *ptr = fresh;
                cap = next;
                return true;
            };
            auto grow_p = [](void **ptr, size_t &cap, size_t need, const char *lbl) -> bool {
                if(need <= cap && *ptr) {return true;}
                const size_t next = std::max(need, need + (need >> 2));
                void *fresh = gizmo_gpu_alloc_pinned_host(next, lbl);
                if(!fresh) {return false;}
                if(*ptr) {gizmo_gpu_free_pinned_host(*ptr);}
                *ptr = fresh;
                cap = next;
                return true;
            };
            if(!grow_d((void **)&d_level_tmp, cap_level_tmp, b_lvl, "ngl_sidx_gpool_lvl_d") ||
               !grow_d((void **)&d_leaf_tmp,  cap_leaf_tmp,  b_leaf, "ngl_sidx_gpool_leaf_d") ||
               !grow_p((void **)&h_bvh_pin,   cap_h_bvh,     b_bvh, "ngl_sidx_gpool_bvh_p") ||
               !grow_p((void **)&h_level_pin, cap_h_level,   b_lvl, "ngl_sidx_gpool_lvl_p") ||
               !grow_p((void **)&h_leaf_pin,  cap_h_leaf,    b_leaf, "ngl_sidx_gpool_leaf_p")) {
                return false;
            }
        }
        return true;
    }

    int trim_if_idle(bool force) {
        if((in_use || bvh_growing || bvh_in_use || scratch_in_use || small_meta_growing || small_meta_in_use) && !force) {return 0;}
        if(!d_tiles && !d_bvh && !d_pool && !d_rows && !d_level_tmp && !d_leaf_tmp &&
           !d_members_tmp && !d_keys_tmp && !d_small_meta &&
           !h_bvh_pin && !h_level_pin && !h_leaf_pin && !h_small_meta_pin) {return 0;}
        Kokkos::fence("sidx_ghost_pool_release");
        if(d_tiles)       {gizmo_gpu_free_device_unfenced(d_tiles);       d_tiles = nullptr;       cap_tiles = 0;}
        if(d_bvh)         {gizmo_gpu_free_device_unfenced(d_bvh);         d_bvh = nullptr;         cap_bvh = 0;}
        if(d_pool)        {gizmo_gpu_free_device_unfenced(d_pool);        d_pool = nullptr;        cap_pool = 0;}
        if(d_rows)        {gizmo_gpu_free_device_unfenced(d_rows);        d_rows = nullptr;        cap_rows = 0;}
        if(d_level_tmp)   {gizmo_gpu_free_device_unfenced(d_level_tmp);   d_level_tmp = nullptr;   cap_level_tmp = 0;}
        if(d_leaf_tmp)    {gizmo_gpu_free_device_unfenced(d_leaf_tmp);    d_leaf_tmp = nullptr;    cap_leaf_tmp = 0;}
        if(d_members_tmp) {gizmo_gpu_free_device_unfenced(d_members_tmp); d_members_tmp = nullptr; cap_members_tmp = 0;}
        if(d_keys_tmp)    {gizmo_gpu_free_device_unfenced(d_keys_tmp);    d_keys_tmp = nullptr;    cap_keys_tmp = 0;}
        if(d_small_meta)  {gizmo_gpu_free_device_unfenced(d_small_meta);  d_small_meta = nullptr;}
        if(h_bvh_pin)     {gizmo_gpu_free_pinned_host(h_bvh_pin);         h_bvh_pin = nullptr;     cap_h_bvh = 0;}
        if(h_level_pin)   {gizmo_gpu_free_pinned_host(h_level_pin);       h_level_pin = nullptr;   cap_h_level = 0;}
        if(h_leaf_pin)    {gizmo_gpu_free_pinned_host(h_leaf_pin);        h_leaf_pin = nullptr;    cap_h_leaf = 0;}
        if(h_small_meta_pin) {gizmo_gpu_free_pinned_host(h_small_meta_pin); h_small_meta_pin = nullptr;}
        in_use = false;
        bvh_in_use = false;
        scratch_in_use = false;
        small_meta_in_use = false;
        return 1;
    }
};
static SidxGhostDevPool g_sidx_ghost_pool;

/* Release one segment.  Its own dirty-tracker registration goes with it, so releasing one segment never
 * touches another's. */
static void sidx_segment_free(gpu_index_segment_t *seg)
{
    if(g_sidx_ghost_pool.owns(seg)) {
        g_sidx_ghost_pool.in_use = false;
        if(seg->dirty_handle >= 0) {gpu_dirty_tracker_unregister(seg->dirty_handle);}
        *seg = gpu_index_segment_t{};
        return;
    }
    /* Ordering, not cleanup. kokkos_free does not synchronize, so releasing a
     * device allocation while a kernel may still be reading it is a
     * use-after-free. The fence lives HERE, with the release, so that no caller
     * can omit it -- this function is reached from the step loop, the
     * decomposition boundary, the ghost cleanup and the cached-index staleness
     * guard, and putting the rule in any one of those leaves the next caller free
     * to reintroduce the hazard. Skipped when there is nothing device-side to release. */
    if(seg->d_compact_xyzh || seg->d_pool || seg->d_bvh || seg->d_tiles || seg->d_slot_of || seg->d_level_nodes ||
       seg->d_shear_folds || seg->looseness) {
        Kokkos::fence();
    }
    if(seg->d_compact_xyzh) {gizmo_gpu_free_device_unfenced(seg->d_compact_xyzh);}
    if(seg->d_pool) {gizmo_gpu_free_device_unfenced(seg->d_pool);}
    if(seg->d_bvh) {gizmo_gpu_free_device_unfenced(seg->d_bvh);}
    if(seg->d_tiles) {gizmo_gpu_free_device_unfenced(seg->d_tiles);}
    if(seg->d_slot_of) {gizmo_gpu_free_device_unfenced(seg->d_slot_of);}
    if(seg->d_level_nodes) {gizmo_gpu_free_device_unfenced(seg->d_level_nodes);}
    if(seg->d_shear_folds) {gizmo_gpu_free_device_unfenced(seg->d_shear_folds);}
    if(seg->h_level_offsets) {Kokkos::kokkos_free<Kokkos::HostSpace>(seg->h_level_offsets);}
    if(seg->looseness) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(seg->looseness);}
    if(seg == &g_step_sidx.owned) {sidx_clear_pending_motion();}
    if(seg->dirty_handle >= 0) {gpu_dirty_tracker_unregister(seg->dirty_handle);}
    *seg = gpu_index_segment_t{};
}

void gpu_spatial_index_free(gpu_spatial_index_t *idx)
{
    sidx_segment_free(&idx->ghost);
    sidx_segment_free(&idx->owned);
    idx->cache_tbm = -1;
    idx->cache_radius_policy = MODE_B_RADIUS_DEFAULT;
}

void gpu_sidx_ghost_pool_cleanup(void)
{
    sidx_segment_free(&g_step_sidx.ghost);
    gpu_spatial_index_free(&g_step_sidx_alltypes);
}


/* Exhaustion is reported by returning NULL, so the checks below are live code and
 * the run stops cleanly instead of aborting mid-flight. A zero-byte request is
 * treated as nothing to allocate, which the callers here read as a refusal. */
static void *ngl_alloc_shared(size_t bytes, const char *label)
{
    if(bytes == 0) {return NULL;}
    return gizmo_gpu_alloc_shared(bytes, label);
}
static void *ngl_alloc_device(size_t bytes, const char *label)
{
    if(bytes == 0) {return NULL;}
    return gizmo_gpu_alloc_device(bytes, label);
}

static constexpr size_t NGL_CSR_RETAIN_CAP = 256ULL * 1024 * 1024;
static gpu_neighbor_list_t g_ngl_idle_csr{};
static std::mutex g_ngl_idle_csr_mutex;

static void ngl_shared_pool_release(void *p);
static void ngl_ngb_pool_release(void *p, bool unfenced);

/* Only completed symmetric lists enter this single idle slot. Live lists
 * (including the parked transport corridor) retain exclusive ownership. */
void gpu_ngb_list_free_unfenced(gpu_neighbor_list_t &csr)
{
    if(csr.neighbors) {ngl_ngb_pool_release(csr.neighbors, true);}
    if(csr.offsets) {ngl_shared_pool_release(csr.offsets);}
    if(csr.d_active) {ngl_shared_pool_release(csr.d_active);}
    if(csr.d_radii) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(csr.d_radii);}
    csr = {};
}

size_t gpu_ngb_list_storage_bytes(const gpu_neighbor_list_t &csr)
{
    const size_t rows = (size_t)std::max(csr.row_capacity, csr.num_active);
    const size_t row_bytes = (csr.offsets ? (rows + 1) * sizeof(int64_t) : 0)
        + (csr.d_active ? rows * sizeof(int) : 0)
        + (csr.d_radii ? rows * sizeof(double) : 0);
    const uint64_t pairs = csr.neighbors ? std::max<int64_t>(1, std::max(csr.pair_capacity, csr.total_pairs)) : 0;
    return pairs <= (SIZE_MAX - row_bytes) / sizeof(int)
        ? row_bytes + (size_t)pairs * sizeof(int) : SIZE_MAX;
}

int gpu_ngb_csr_trim_if_idle()
{
    const std::lock_guard<std::mutex> lock(g_ngl_idle_csr_mutex);
    if(!g_ngl_idle_csr.offsets) {return 0;}
    gpu_ngb_list_free_unfenced(g_ngl_idle_csr);
    return 1;
}

extern "C" void gpu_ngb_scratch_release(void)
{
    gpu_ngb_build_scratch_release();
    gpu_ngb_csr_trim_if_idle();
    gx_sender_workspace_release();
}

KOKKOS_INLINE_FUNCTION
static int gx_sender_insert_leaf(int *a, int &n, int leaf, int capacity)
{
    int lo = 0, hi = n;
    while(lo < hi) {const int m = (lo + hi) / 2; if(a[m] < leaf) lo = m + 1; else hi = m;}
    if(lo < n && a[lo] == leaf) return 1;
    if(n >= capacity) return 0;
    for(int k = n; k > lo; k--) a[k] = a[k - 1];
    a[lo] = leaf; n++; return 1;
}
KOKKOS_INLINE_FUNCTION
static int gx_sender_insert_pair(GxSenderLeafPair *a, int &n, int peer, int node, int capacity)
{
    int lo = 0, hi = n;
    while(lo < hi) {const int m = (lo + hi) / 2;
        if(a[m].peer < peer || (a[m].peer == peer && a[m].node < node)) lo = m + 1; else hi = m;}
    if(lo < n && a[lo].peer == peer && a[lo].node == node) return 1;
    if(n >= capacity) return 0;
    for(int k = n; k > lo; k--) a[k] = a[k - 1];
    a[lo] = {peer, node}; n++; return 1;
}
KOKKOS_INLINE_FUNCTION
static void gx_sender_nearest_image(double &dx, double &dy, double &dz)
{
#if !(defined(BOX_SHEARING) && (BOX_SHEARING > 1))
    double wx = dx, wy = dy, wz = dz;
    NEAREST_XYZ(wx, wy, wz, 1);
    if(wx != dx) {dx -= boxSize_X * nearbyint(dx / boxSize_X);}
    if(wy != dy) {dy -= boxSize_Y * nearbyint(dy / boxSize_Y);}
    if(wz != dz) {dz -= boxSize_Z * nearbyint(dz / boxSize_Z);}
#else
    (void) dx; (void) dy; (void) dz;
#endif
}
KOKKOS_INLINE_FUNCTION
static int gx_sender_map_overlap_xyz(double dx, double dy, double dz,
                                     double hwx, double hwy, double hwz, double R)
{
    gx_sender_nearest_image(dx, dy, dz);
    return gx_extended_overlap_wrap_and_test(dx, dy, dz, hwx, hwy, hwz, R);
}

KOKKOS_INLINE_FUNCTION
static int gx_sender_query_leaf(const GxSenderMirror &m, double qx, double qy, double qz)
{
    int no = 0, guard = 0;
    while(no >= 0 && no < m.n_top && guard++ < m.n_top + 1) {
        const GxSenderTopWalkNode &n = m.top[no];
        const double hw = (double)n.half_enclose;
        if(!gx_sender_map_overlap_xyz(n.center[0] - qx, n.center[1] - qy, n.center[2] - qz,
                                      hw, hw, hw, 0.0)) {no = n.sib_rel; continue;}
        if(n.leaf >= 0) return n.leaf;
        no = n.next_rel;
    }
    return -1;
}

KOKKOS_INLINE_FUNCTION
static int gx_sender_reach_overlaps(const GxSenderReachEntry &e, const GxSenderRemoteLeaf &rp,
                                    double qx, double qy, double qz, unsigned int mask, double scale)
{
    double reach = -1.0;
    for(int t = 0; t < 6; t++) if((mask & (1u << t)) && (double)e.reach[t] > reach) reach = e.reach[t];
    if(!(reach >= 0.0)) return 0;
    int invalid = 0;
    const double grown = aggregate_radius_bound(reach, rp.growth, 1.0,
                                                (double)All.MaxKernelRadius, &invalid);
    if(invalid) return 1; /* source_reach_map_collect_j_side treats this as node-bound fallback */
    const double dx = rp.center[0] + 0.5 * ((double)e.lo[0] + (double)e.hi[0]) - qx;
    const double dy = rp.center[1] + 0.5 * ((double)e.lo[1] + (double)e.hi[1]) - qy;
    const double dz = rp.center[2] + 0.5 * ((double)e.lo[2] + (double)e.hi[2]) - qz;
    double hwx = 0.5 * ((double)e.hi[0] - (double)e.lo[0]) + rp.widen;
    double hwy = 0.5 * ((double)e.hi[1] - (double)e.lo[1]) + rp.widen;
    double hwz = 0.5 * ((double)e.hi[2] - (double)e.lo[2]) + rp.widen;
    hwx += 1.e-12 * (fabs(rp.center[0]) + hwx);
    hwy += 1.e-12 * (fabs(rp.center[1]) + hwy);
    hwz += 1.e-12 * (fabs(rp.center[2]) + hwz);
    return gx_sender_map_overlap_xyz(dx, dy, dz, hwx, hwy, hwz, scale * grown);
}

KOKKOS_INLINE_FUNCTION
static int gx_sender_collect_fallback_leaves(const GxSenderMirror &m, int first, int count,
                                             double qx, double qy, double qz, int *leaves, int &n_leaves, int capacity)
{
    if(first < 0 || count < 0 || first > m.n_fallback || count > m.n_fallback - first) {return 1;}
    for(int k = first; k < first + count; k++) {
        const int l = m.fallback_leaves[k];
        if(l < 0 || l >= m.n_remote) {return 1;}
        const GxSenderRemoteLeaf &rp = m.remote[l];
        if(rp.node_h > 0.0
           && gx_sender_map_overlap_xyz(rp.center[0] - qx, rp.center[1] - qy, rp.center[2] - qz,
                                        rp.half_len, rp.half_len, rp.half_len, rp.node_h)
           && !gx_sender_insert_leaf(leaves, n_leaves, l, capacity)) {return 2;}
    }
    return 0;
}

KOKKOS_INLINE_FUNCTION
static bool gx_sender_cluster_overlaps(const SourceReachFallbackCluster &c, double qx, double qy, double qz)
{
    if(c.half_ext[0] < 0.0) {return true;}
    double dx = c.center[0] - qx;
    double dy = c.center[1] - qy;
    double dz = c.center[2] - qz;
    gx_sender_nearest_image(dx, dy, dz);
    double adx, ady, adz;
    gx_extended_wrapped_separation(dx, dy, dz, c.half_ext[0], &adx, &ady, &adz);
    return adx <= c.half_ext[0] && ady <= c.half_ext[1] && adz <= c.half_ext[2];
}

KOKKOS_INLINE_FUNCTION
static int gx_sender_collect_reach(const GxSenderMirror &m, int64_t first, int64_t end,
                                   double qx, double qy, double qz, unsigned int supply_mask,
                                   int *leaves, int &n_leaves, int capacity)
{
    for(int64_t i = first; i < end; i++) {
        const GxSenderReachEntry &e = m.recv[i];
        const int l = e.t_leaf;
        if(l < 0 || l >= m.n_remote) {return 1;}
        const GxSenderRemoteLeaf &rp = m.remote[l];
        if(rp.fallback || !(rp.node_h > 0.0) || !gx_sender_reach_overlaps(e, rp, qx, qy, qz, supply_mask, m.j_reach_scale)) continue;
        if(gx_sender_map_overlap_xyz(rp.center[0] - qx, rp.center[1] - qy, rp.center[2] - qz,
                                     rp.half_len, rp.half_len, rp.half_len, rp.node_h)
           && !gx_sender_insert_leaf(leaves, n_leaves, l, capacity)) {return 2;}
    }
    return 0;
}

KOKKOS_INLINE_FUNCTION
static const SourceReachReverseSpan *gx_sender_reverse_span(const GxSenderMirror &m, int slot)
{
    int lo = 0, hi = m.n_reverse_spans;
    while(lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if(m.reverse_spans[mid].own_slot < slot) {lo = mid + 1;}
        else {hi = mid;}
    }
    return (lo < m.n_reverse_spans && m.reverse_spans[lo].own_slot == slot) ? &m.reverse_spans[lo] : nullptr;
}

KOKKOS_INLINE_FUNCTION
static bool gx_sender_nonfinite(double x)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7ffu) == 0x7ffu;
}

KOKKOS_INLINE_FUNCTION
static void gx_atomic_max_double(double *addr, double val)
{
    static_assert(sizeof(double) == sizeof(unsigned long long), "double must be 64-bit");
    if(gx_sender_nonfinite(val)) {val = INFINITY;}
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_bits = Kokkos::atomic_load(uaddr);
    for(;;) {
        double old_val;
        memcpy(&old_val, &old_bits, sizeof(old_val));
        if(old_val >= val || (gx_sender_nonfinite(old_val) && old_val > 0.0)) {return;}
        unsigned long long new_bits;
        memcpy(&new_bits, &val, sizeof(new_bits));
        const unsigned long long prev = Kokkos::atomic_compare_exchange(uaddr, old_bits, new_bits);
        if(prev == old_bits) {return;}
        old_bits = prev;
    }
}

/* Conservative j-side walk over m.top for symmetric queries whose drifted position
 * lands in a top-leaf without an own-slot entry (m.leaf_to_slot[qleaf] < 0).
 * Uses triangle-inequality-bounded m.top_j_ext[no] to prune subtrees with zero false
 * negatives and tests remote leaves (m.remote_top_node[l] == no) with the exact
 * m.remote[l].node_h overlap predicate. */
KOKKOS_INLINE_FUNCTION
static int gx_sender_collect_top_j(const GxSenderMirror &m, double qx, double qy, double qz,
                                   int *leaves, int &n_leaves, int capacity)
{
    int no = 0, guard = 0;
    while(no >= 0) {
        if(no >= m.n_top || guard++ >= m.n_top + 1) {return 1;}
        const double ext = m.top_j_ext[no];
        const GxSenderTopWalkNode &n = m.top[no];
        if(ext < 0.0) {no = n.sib_rel; continue;}
        if(!gx_sender_nonfinite(ext) &&
           !gx_sender_map_overlap_xyz(n.center[0] - qx, n.center[1] - qy, n.center[2] - qz,
                                      ext, ext, ext, 0.0)) {
            no = n.sib_rel;
            continue;
        }
        if(n.leaf >= 0) {
            const int l = n.leaf;
            if(l < m.n_remote && m.remote_top_node[l] == no) {
                const GxSenderRemoteLeaf &rp = m.remote[l];
                if(rp.node_h > 0.0 &&
                   gx_sender_map_overlap_xyz(rp.center[0] - qx, rp.center[1] - qy, rp.center[2] - qz,
                                             rp.half_len, rp.half_len, rp.half_len, rp.node_h) &&
                   !gx_sender_insert_leaf(leaves, n_leaves, l, capacity)) {
                    return 2;
                }
            }
            no = n.sib_rel;
        } else {
            no = n.next_rel;
        }
    }
    return 0;
}

KOKKOS_INLINE_FUNCTION
static void gx_sender_walk_one(const gx_query_t &q, const GxSenderRoutingNode *routing, int node_base,
                               const GxTopLeafMapView &leafmap, const GxSenderMirror &m,
                               unsigned int supply_mask, int search_mode,
                               int *leaves, int *n_leaves, GxSenderLeafPair *pairs, int *n_pairs,
                               int self, int ntask, int capacity, int *fallback, int *anomaly,
                               bool *indexed = nullptr, int *fb3_reason = nullptr,
                               bool skip_noslot_fast = false)
{
    const double qx = q.pos[0], qy = q.pos[1], qz = q.pos[2], reach = q.h;
    if(!Kokkos::isfinite(qx) || !Kokkos::isfinite(qy) || !Kokkos::isfinite(qz) || !Kokkos::isfinite(reach)) {
        *fallback = 1; return;
    }
    const GxSenderOwnLeaf *own = nullptr;
    const SourceReachReverseSpan *span = nullptr;
    const bool has_fb_hier = m.n_fb_l2 > 0 && m.fb_l2 && m.fb_l1;
    bool noslot_j_walk = false;
    if(search_mode == MODE_B_SEARCH_SYMMETRIC) {
        /* Preflight the occupied query leaf before opening any routing node.
         * Rows drifted outside this rank's owned top-leaves (slot < 0) walk
         * m.top with conservative per-node m.top_j_ext bounds on device when ready. */
        const int qleaf = gx_sender_query_leaf(m, qx, qy, qz);
        const int slot = (qleaf >= 0 && qleaf < m.n_leaf) ? m.leaf_to_slot[qleaf] : -1;
        if(slot < 0 || slot >= m.n_own) {
            if(m.top_j_ready && m.top_j_ext && m.remote_top_node && m.n_top > 0) {
                noslot_j_walk = true;
                if(skip_noslot_fast) {*fallback = 2; return;}
            } else {
                if(fb3_reason) {*fb3_reason = 0;}
                *fallback = 3; return;
            }
        }
        if(!noslot_j_walk) {
            own = &m.own[slot];
            if(own->recv_first < 0 || own->recv_end < own->recv_first || own->recv_end > m.n_recv) {
                if(fb3_reason) {*fb3_reason = 1;}
                *fallback = 3; return;
            }
            const int64_t work = own->recv_end - own->recv_first;
            const bool long_span = work > SOURCE_REACH_SPLIT_MAX_LINEAR_WORK;
            if(long_span) {span = gx_sender_reverse_span(m, slot);}
            if(!span && long_span) {
                if(fb3_reason) {*fb3_reason = 2;}
                *fallback = 3; return;
            }
            /* fb_l1/fb_l2 hierarchy is built whenever fb_count > SOURCE_REACH_FB_CLUSTER_FANOUT;
             * when !has_fb_hier, m.n_fallback <= SOURCE_REACH_FB_CLUSTER_FANOUT and
             * work <= SOURCE_REACH_SPLIT_MAX_LINEAR_WORK, so linear work is bounded by their sum. */
            if(!span && !has_fb_hier && work + m.n_fallback > SOURCE_REACH_SPLIT_MAX_LINEAR_WORK + SOURCE_REACH_FB_CLUSTER_FANOUT) {
                if(fb3_reason) {*fb3_reason = 3;}
                *fallback = 3; return;
            }
        }
    }
    int off = 0, visited = 0;
    while(off >= 0) {
        if(off >= leafmap.span || visited++ >= leafmap.span) {
            *anomaly = GX_WALK_ANOMALY_MALFORMED_TREE; return;
        }
        const auto &n = routing[off];
        const double hw = 0.5 * (double)n.len;
        if(!gx_extended_overlap_wrap_and_test(n.center[0] - qx, n.center[1] - qy, n.center[2] - qz,
                                              hw, hw, hw, reach)) {off = n.sibling; continue;}
        const int leaf = leafmap.leaf_of_node[off];
        if(leaf >= 0) {
            if(n.child != GX_SENDER_TOP_LEAF || leaf >= leafmap.n_topleaves || leafmap.domain_task[leaf] < 0) {*fallback = 1; return;}
            if(leafmap.domain_task[leaf] != self && !gx_sender_insert_leaf(leaves, *n_leaves, leaf, capacity)) {
                *fallback = 2; return;
            }
            off = n.sibling;
        } else {
            /* A cut without an owner mapping cannot certify this row. */
            if(n.child == GX_SENDER_TOP_LEAF) {*fallback = 1; return;}
            off = n.child;
        }
    }
    if(own) {
        if(span) {
            if(indexed) {*indexed = true;}
            for(int i = span->first; i < span->first + span->count; ++i) {
                const auto &parent = m.reverse_l2[i];
                if(!gx_sender_cluster_overlaps(parent, qx, qy, qz)) {continue;}
                for(int j = parent.first; j < parent.first + parent.count; ++j) {
                    const auto &child = m.reverse_l1[j];
                    if(!gx_sender_cluster_overlaps(child, qx, qy, qz)) {continue;}
                    *fallback = gx_sender_collect_reach(m, child.first, child.first + child.count,
                                                        qx, qy, qz, supply_mask, leaves, *n_leaves, capacity);
                    if(*fallback) {return;}
                }
            }
        } else {
            *fallback = gx_sender_collect_reach(m, own->recv_first, own->recv_end,
                                                qx, qy, qz, supply_mask, leaves, *n_leaves, capacity);
            if(*fallback) {return;}
        }
        if(!has_fb_hier) {
            *fallback = gx_sender_collect_fallback_leaves(m, 0, m.n_fallback, qx, qy, qz, leaves, *n_leaves, capacity);
            if(*fallback) {return;}
        } else {
            for(int i = 0; i < m.n_fb_l2; i++) {
                const auto &c2 = m.fb_l2[i];
                if(!gx_sender_cluster_overlaps(c2, qx, qy, qz)) {continue;}
                if(c2.first < 0 || c2.count <= 0 || c2.first >= m.n_fb_l1 || c2.count > m.n_fb_l1 - c2.first) {
                    *fallback = 1; return;
                }
                for(int j = c2.first; j < c2.first + c2.count; j++) {
                    const auto &c1 = m.fb_l1[j];
                    if(!gx_sender_cluster_overlaps(c1, qx, qy, qz)) {continue;}
                    if(c1.count <= 0) {*fallback = 1; return;}
                    *fallback = gx_sender_collect_fallback_leaves(m, c1.first, c1.count, qx, qy, qz,
                                                                  leaves, *n_leaves, capacity);
                    if(*fallback) {return;}
                }
            }
        }
    } else if(noslot_j_walk) {
        *fallback = gx_sender_collect_top_j(m, qx, qy, qz, leaves, *n_leaves, capacity);
        if(*fallback) {return;}
    }
    for(int k = 0; k < *n_leaves; k++) {
        const int l = leaves[k];
        if(l < 0 || l >= leafmap.n_topleaves) {*fallback = 1; return;}
        const int p = leafmap.domain_task[l], node = leafmap.domain_node_index[l];
        if(p < 0 || p >= ntask || node < node_base || p == self) {*fallback = 1; return;}
        if(!gx_sender_insert_pair(pairs, *n_pairs, p, node, capacity)) {*fallback = 2; return;}
    }
}

static constexpr int GX_SENDER_RETRY_ROWS = 1024;
static constexpr int GX_SENDER_RETRY_ROWS_MAX = 4096;
static constexpr int GX_SENDER_RETRY_CAP = 256;
static constexpr size_t GX_SENDER_CAPTURE_BYTES = 64u * 1024u * 1024u;
static constexpr int GX_SENDER_CAPTURE_PEER_LIMIT = 1 << 16;
static constexpr int GX_SENDER_INDEXED_ROWS = 3;
static constexpr int GX_SENDER_REACH_REJECTIONS = 4;
static constexpr int GX_SENDER_FB3_REASON_BASE = 5; /* [5..8]: no_slot, bad_span, no_rev_span, linear_over */
static constexpr int GX_SENDER_HOST_STATUS_WORDS = 9;
static constexpr int GX_SENDER_CAPTURE_OVERFLOW = 9;
static constexpr int GX_SENDER_CAPTURE_USED = 10;
static constexpr int GX_SENDER_STATUS_WORDS = 11;
// The last scan item can carry the capture flag alongside the envelope count.
// Even INT_MAX queries with GX_SENDER_RETRY_CAP envelopes each fit below it.
static constexpr int64_t GX_SENDER_SCAN_OVERFLOW = int64_t{1} << 62;

struct GxSenderCapture {
    int *row_offsets;
    int *words;
    int capacity;
};

KOKKOS_INLINE_FUNCTION
static void gx_sender_init_envelope(gx_export_envelope_t &e, const gx_query_t &q, int n_nodes)
{
    for(int d = 0; d < 3; d++) {e.pos[d] = q.pos[d];}
    e.h = q.h;
    e.n_nodes = n_nodes;
    e._pad = 0;
}

KOKKOS_INLINE_FUNCTION
static void gx_sender_group_pairs(const gx_query_t &q, const GxSenderLeafPair *pairs, int np,
                                  int64_t *peer_slots, gx_export_envelope_t *envelopes,
                                  GxSenderCapture capture, int qi, int *status)
{
    int *saved = nullptr;
    if(capture.words && np > 0 && !Kokkos::atomic_load(status + GX_SENDER_CAPTURE_OVERFLOW)) {
        // A run stores a packed peer and node count, its peer-relative slot,
        // then the sorted node indices. The query already holds pos and h.
        int words = np + 2;
        for(int k = 1; k < np; k++) {
            if(pairs[k].peer != pairs[k - 1].peer) {words += 2;}
        }
        const int first = Kokkos::atomic_fetch_add(status + GX_SENDER_CAPTURE_USED, words);
        if(first <= capture.capacity - words) {
            capture.row_offsets[qi] = first;
            saved = capture.words + first;
        } else {
            Kokkos::atomic_store(status + GX_SENDER_CAPTURE_OVERFLOW, 1);
        }
    }
    for(int k = 0; k < np;) {
        const int peer = pairs[k].peer;
        int end = k + 1;
        while(end < np && pairs[end].peer == peer) {end++;}
        const int n = 1 + (end - k - 1) / NODELISTLENGTH;
        const int64_t dst = Kokkos::atomic_fetch_add(peer_slots + peer, (int64_t)n);
        if(envelopes) {
            for(int b = 0; b < n; b++) {
                gx_export_envelope_t &e = envelopes[dst + b];
                const int first = k + b * NODELISTLENGTH;
                gx_sender_init_envelope(e, q, Kokkos::min(NODELISTLENGTH, end - first));
                for(int j = 0; j < e.n_nodes; j++) {e.nodes[j] = pairs[first + j].node;}
            }
        } else if(saved) {
            *saved++ = ((end - k) << 16) | peer;
            // Capture admission bounds the total number of nodes below INT_MAX.
            *saved++ = (int)dst;
            for(int j = k; j < end; j++) {*saved++ = pairs[j].node;}
        }
        k = end;
    }
}

template <typename T>
static bool gx_sender_grow_mirror_buffer(T *&ptr, int capacity, int needed, const char *label)
{
    if(needed <= 0 || (ptr && needed <= capacity)) {return true;}
    if(ptr) {
        Kokkos::fence("gx_sender_mirror_grow");
        gx_sender_free_ptr(ptr);
    }
    ptr = static_cast<T *>(gizmo_gpu_alloc_device((size_t) needed * sizeof(T), label));
    return ptr != nullptr;
}

template<class Bounds>
KOKKOS_INLINE_FUNCTION
static SourceReachFallbackCluster gx_sender_reverse_cover(GxReverseRange range, Bounds bounds)
{
    SourceReachFallbackCluster c{};
    c.first = range.first;
    c.count = range.count;
    for(int d = 0; d < 3; ++d) {
        double lo = INFINITY, hi = -INFINITY;
        for(int k = range.first; k < range.first + range.count; ++k) {
            double a, b;
            bounds(k, d, a, b);
            if(!isfinite(a) || !isfinite(b) || a > b) {
                c.half_ext[0] = -1.0;
                return c;
            }
            lo = DMIN(lo, a);
            hi = DMAX(hi, b);
        }
        c.center[d] = lo + 0.5 * (hi - lo);
        const double half = DMAX(c.center[d] - lo, hi - c.center[d]);
        c.half_ext[d] = nextafter(half + 1.e-12 * (fabs(lo) + fabs(hi) + half), INFINITY);
        if(!isfinite(c.half_ext[d])) {
            c.half_ext[0] = -1.0;
            return c;
        }
    }
    return c;
}

/* Plan contiguous Peano-ordered ranges from the host row offsets (cached per static
 * tree/SRM build epoch) and refresh their dynamic covers on the device for each ti_now. */
static void gx_sender_build_reverse_index(GxSenderMirror &m, const SourceReachDeviceSnapshot &s,
                                          const Kokkos::DefaultExecutionSpace &exec) try
{
#if !(defined(BOX_SHEARING) && BOX_SHEARING > 1)
    const long tree_gen = force_treebuild_generation();
    const bool topo_hit = m.rev_topo_valid && m.rev_topo_tree_gen == tree_gen &&
        m.rev_topo_build_gen == s.build_gen && m.rev_topo_n_own == s.n_own &&
        m.rev_topo_n_recv == (int)s.n_recv;
    using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using Device = GIZMO_KOKKOS_DEVICE_SPACE;
    using Policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;
    int n1 = m.reverse_n1, n2 = m.reverse_n2;
    if(!topo_hit) {
        m.n_reverse_spans = 0;
        m.rev_topo_valid = false;
        constexpr size_t GX_SENDER_REVERSE_INDEX_BUDGET_BYTES = 16u << 20;
        constexpr size_t budget = GX_SENDER_REVERSE_INDEX_BUDGET_BYTES;
        constexpr int fanout = SOURCE_REACH_FB_CLUSTER_FANOUT;
        std::vector<SourceReachReverseSpan> spans;
        std::vector<GxReverseRange> l1, l2;
        size_t bytes = 0;
        for(int slot = 0; slot < s.n_own; ++slot) {
            const auto &row = s.own[slot];
            const auto n = row.recv_end - row.recv_first;
            if(n <= SOURCE_REACH_SPLIT_MAX_LINEAR_WORK) {continue;}
            const int low = (n + fanout - 1) / fanout, high = (low + fanout - 1) / fanout;
            const size_t extra = sizeof(SourceReachReverseSpan)
                + (size_t)(low + high) * (sizeof(SourceReachFallbackCluster) + sizeof(GxReverseRange));
            if(extra > budget - bytes) {continue;}
            bytes += extra;
            const int first_l1 = (int)l1.size();
            spans.push_back({slot, (int)l2.size(), high});
            for(int i = 0; i < low; ++i) {
                const int64_t first = row.recv_first + (int64_t)i * fanout;
                l1.push_back({(int)first, (int)std::min<int64_t>(fanout, row.recv_end - first)});
            }
            for(int i = 0; i < low; i += fanout) {
                l2.push_back({first_l1 + i, std::min(fanout, low - i)});
            }
        }
        if(spans.empty()) {
            m.n_reverse_spans = 0;
            m.rev_topo_spans = 0;
            m.reverse_n1 = 0;
            m.reverse_n2 = 0;
            m.rev_topo_tree_gen = tree_gen;
            m.rev_topo_build_gen = s.build_gen;
            m.rev_topo_n_own = s.n_own;
            m.rev_topo_n_recv = (int)s.n_recv;
            m.rev_topo_valid = true;
            return;
        }
        n1 = (int)l1.size();
        n2 = (int)l2.size();
        const int n_ranges = n1 + n2;
        const bool grow = spans.size() > (size_t)m.cap_reverse_spans || l1.size() > (size_t)m.cap_reverse_l1 ||
                          l2.size() > (size_t)m.cap_reverse_l2 || n_ranges > m.cap_reverse_ranges;
        if(grow) {
            Kokkos::fence("gx_sender_reverse_grow");
            gx_sender_release_reverse_index(m);
        }
        const size_t total_bytes = grow ? bytes : 0u;
        if(total_bytes > 0 && !gizmo_gpu_let_hbm_fits(total_bytes)) {return;}
        if(!gx_sender_grow_mirror_buffer(m.reverse_spans, m.cap_reverse_spans, (int)spans.size(), "gx_reverse_spans") ||
           !gx_sender_grow_mirror_buffer(m.reverse_ranges, m.cap_reverse_ranges, n_ranges, "gx_reverse_ranges") ||
           !gx_sender_grow_mirror_buffer(m.reverse_l1, m.cap_reverse_l1, n1, "gx_reverse_l1") ||
           !gx_sender_grow_mirror_buffer(m.reverse_l2, m.cap_reverse_l2, n2, "gx_reverse_l2")) {
            gx_sender_release_reverse_index(m);
            return;
        }
        m.cap_reverse_spans = std::max(m.cap_reverse_spans, (int)spans.size());
        m.cap_reverse_ranges = std::max(m.cap_reverse_ranges, n_ranges);
        m.cap_reverse_l1 = std::max(m.cap_reverse_l1, n1);
        m.cap_reverse_l2 = std::max(m.cap_reverse_l2, n2);
        try {
            Kokkos::deep_copy(exec, Kokkos::View<SourceReachReverseSpan *, Device, Unmanaged>(m.reverse_spans, spans.size()),
                Kokkos::View<const SourceReachReverseSpan *, Kokkos::HostSpace, Unmanaged>(spans.data(), spans.size()));
            Kokkos::deep_copy(exec, Kokkos::View<GxReverseRange *, Device, Unmanaged>(m.reverse_ranges, (size_t)n1),
                Kokkos::View<const GxReverseRange *, Kokkos::HostSpace, Unmanaged>(l1.data(), (size_t)n1));
            Kokkos::deep_copy(exec, Kokkos::View<GxReverseRange *, Device, Unmanaged>(m.reverse_ranges + n1, (size_t)n2),
                Kokkos::View<const GxReverseRange *, Kokkos::HostSpace, Unmanaged>(l2.data(), (size_t)n2));
            /* Fence before host spans/l1/l2 vectors leave scope. */
            exec.fence("gx_sender_reverse_topo_upload");
        } catch(...) {
            exec.fence("gx_sender_reverse_recover");
            gx_sender_release_reverse_index(m);
            throw;
        }
        m.n_reverse_spans = (int)spans.size();
        m.rev_topo_spans = (int)spans.size();
        m.reverse_n1 = n1;
        m.reverse_n2 = n2;
        m.rev_topo_tree_gen = tree_gen;
        m.rev_topo_build_gen = s.build_gen;
        m.rev_topo_n_own = s.n_own;
        m.rev_topo_n_recv = (int)s.n_recv;
        m.rev_topo_valid = true;
    } else {
        m.n_reverse_spans = m.rev_topo_spans;
        if(m.n_reverse_spans == 0) {return;}
    }
    const auto entries = m.recv;
    const auto remote = m.remote;
    const int n_remote = s.n_remote;
    const GxReverseRange *ranges = m.reverse_ranges;
    const auto cover1 = m.reverse_l1, cover2 = m.reverse_l2;
    const auto mask = s.type_mask;
    const double scale = s.j_reach_scale;
    const double max_radius = All.MaxKernelRadius;
    try {
        Kokkos::parallel_for("gx_reverse_cover_entries", Policy(exec, 0, n1), KOKKOS_LAMBDA(int i) {
            cover1[i] = gx_sender_reverse_cover(ranges[i], [&](int k, int d, double &lo, double &hi) {
                const auto &e = entries[k];
                if(e.t_leaf < 0 || e.t_leaf >= n_remote) {
                    lo = -INFINITY;
                    hi = INFINITY;
                    return;
                }
                const auto &rp = remote[e.t_leaf];
                double reach = -1.0;
                for(int t = 0; t < 6; ++t) {
                    if((mask & (1u << t)) && e.reach[t] > reach) {reach = e.reach[t];}
                }
                if(reach < 0.0 || rp.fallback || !(rp.node_h > 0.0)) {
                    lo = hi = rp.center[d];
                    return;
                }
                int invalid = 0;
                const double grown = aggregate_radius_bound(reach, rp.growth, 1.0, max_radius, &invalid);
                if(invalid) {
                    lo = -INFINITY;
                    hi = INFINITY;
                    return;
                }
                const double center = rp.center[d] + 0.5 * ((double)e.lo[d] + (double)e.hi[d]);
                double half = 0.5 * ((double)e.hi[d] - (double)e.lo[d]) + rp.widen;
                half += 1.e-12 * (fabs(rp.center[d]) + half);
                const double extent = half + scale * grown;
                lo = center - extent;
                hi = center + extent;
            });
        });
        Kokkos::parallel_for("gx_reverse_cover_clusters", Policy(exec, 0, n2), KOKKOS_LAMBDA(int i) {
            cover2[i] = gx_sender_reverse_cover(ranges[n1 + i], [&](int k, int d, double &lo, double &hi) {
                const auto &c = cover1[k];
                lo = c.half_ext[0] < 0.0 ? -INFINITY : c.center[d] - c.half_ext[d];
                hi = c.half_ext[0] < 0.0 ? INFINITY : c.center[d] + c.half_ext[d];
            });
        });
    } catch(...) {
        exec.fence("gx_sender_reverse_recover");
        throw;
    }
#else
    m.n_reverse_spans = 0;
    (void)s; (void)exec;
#endif
} catch(const std::bad_alloc &) {
    gx_sender_release_reverse_index(m);
}

bool gx_sender_mirror_is_current(unsigned int supply_mask, double j_reach_scale)
{
    SourceReachDeviceSnapshot s{};
    if(!source_reach_map_get_device_raw_snapshot(&s, supply_mask, j_reach_scale, nullptr)) {return false;}
    const GxSenderMirror &m = g_gx_sender_ws.mirror;
    const long tree_gen = force_treebuild_generation();
    return m.top && m.tree_epoch == tree_gen && m.map_gen == tree_gen &&
           m.build_gen == s.build_gen && m.stale_epoch == s.stale_epoch &&
           m.bound_epoch == s.bound_epoch && m.ti_now == s.ti_now &&
           m.type_mask == s.type_mask && m.j_reach_scale == s.j_reach_scale &&
           m.n_top == s.n_top_walk && m.n_own == s.n_own &&
           m.n_leaf == s.n_leaf_to_own_slot && m.n_recv == (int)s.n_recv &&
           m.n_remote == s.n_remote && m.reverse_built;
}

static bool gx_sender_mirror_static_same(const GxSenderMirror &m, const SourceReachDeviceSnapshot &s, long tree_gen)
{
    return m.top && m.leaf_node_off && m.tree_epoch == tree_gen && m.map_gen == tree_gen &&
           m.meta_tree_gen == tree_gen && m.meta_build_gen == s.build_gen &&
           m.build_gen == s.build_gen && m.n_top == s.n_top_walk && m.n_own == s.n_own &&
           m.n_leaf == s.n_leaf_to_own_slot && m.n_recv == (int)s.n_recv && m.n_remote == s.n_remote;
}

/* Compact top-trees (<=32k leaves) keep per-step remote-leaf bound refresh (<25 us)
 * and dual flat+SRM cache residency (<2 MiB) cheap enough that flat_sym remains the
 * preferred O(n_queries * NTopleaves) device path even while SRM is active. */
static constexpr int GX_SENDER_COMPACT_TOPLEAVES_MAX = 32768;

bool gx_sender_admit_discrete_hbm_sym(int n_queries, unsigned int supply_mask, double j_reach_scale)
{
    if(gx_sender_mirror_is_current(supply_mask, j_reach_scale)) {return true;}
    if(n_queries >= 64 && (long long)n_queries * 16LL >= (long long)NTopleaves) {return true;}
    const bool dev_tree = gpu_tree_node_arrays_on_device() || gpu_gravity_tree_host_aos_stale();
    if(!dev_tree || n_queries < 1 || NTopleaves <= 0) {return false;}
    constexpr int GX_SENDER_LARGE_TOPLEAVES_MAX   = 262144;
    constexpr int GX_SENDER_LARGE_COLD_MIN_Q      = 256;
    constexpr int GX_SENDER_LARGE_WARM_MIN_Q      = 16;
    /* Compact top-trees on discrete-HBM device-AoS/SoA systems (e.g. M13 NTopleaves~16k):
     * GPU warm refresh costs ~40 us vs ~2.8 ms CPU sender walk + barrier. */
    if(NTopleaves <= GX_SENDER_COMPACT_TOPLEAVES_MAX) {return true;}
    /* Larger discrete-HBM top-trees (e.g. 16N CAAR NTopleaves~128k):
     * Admit warm-static mirrors (full static_same key) for n_queries >= 16 (preserving
     * OTH-09 tiny-N discipline on q=1..15) and cold mirrors for n_queries >= 256 so
     * the first medium step uploads the static topology once per treebuild. */
    if(NTopleaves <= GX_SENDER_LARGE_TOPLEAVES_MAX) {
        if(n_queries >= GX_SENDER_LARGE_COLD_MIN_Q) {return true;}
        if(n_queries >= GX_SENDER_LARGE_WARM_MIN_Q) {
            SourceReachDeviceSnapshot s{};
            if(source_reach_map_get_device_raw_snapshot(&s, supply_mask, j_reach_scale, nullptr)) {
                if(gx_sender_mirror_static_same(g_gx_sender_ws.mirror, s, force_treebuild_generation())) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool gx_sender_admit_flat_sym(int n_queries)
{
    if(n_queries < 1 || NTask <= 1 || NTopleaves <= 0 || NTopleaves > 262144
       || NTopnodes <= 0 || NTopnodes > Numnodestree) {return false;}
    if(gizmo_gpu_default_space_is_host() || gizmo_gpu_memory_is_host_coherent()
       || !gizmo_particle_storage_device_reads_in_place()) {return false;}
    if(source_reach_map_is_active() && NTopleaves > GX_SENDER_COMPACT_TOPLEAVES_MAX) {return false;}
    const bool tree_ok = gpu_tree_node_arrays_on_device() || gpu_gravity_tree_host_aos_stale()
        || mode_b_host_tree_view_if_ready() != nullptr || (Nodes_base != nullptr && Extnodes_base != nullptr);
    if(!tree_ok) {return false;}
    if((int64_t)n_queries * (int64_t)NTopleaves > 67108864LL) {return false;}
    if((int64_t)n_queries * (int64_t)NTask > 262144LL) {return false;}
    return true;
}

static bool gx_flat_remote_prepare(unsigned int supply_mask, double jscale)
{
    auto &f = g_gx_sender_ws.flat;
    const long tree_gen = force_treebuild_generation();
    const int n_leaves = NTopleaves;
    const int n_top = NTopnodes;
    const int n_task = NTask;
    const int node_base = All.TreeNodeIndexBase;
    const int self = ThisTask;
    if(n_leaves <= 0 || n_leaves > 262144 || n_top <= 0 || n_top > Numnodestree || n_task <= 1 || node_base <= 0) {return false;}
    const auto *hv = mode_b_host_tree_view_if_ready();
    const bool host_view_ok = hv && hv->tree_base == node_base && hv->num_nodes >= n_top;
    const int authority = gpu_gravity_tree_host_aos_stale() ? 2
        : (gpu_tree_node_arrays_on_device() ? 1
           : (host_view_ok ? 3 : ((Nodes_base && Extnodes_base) ? 4 : 0)));
    if(authority == 0) {return false;}
    const uint64_t be = mode_b_tree_bound_epoch();
    const integertime now = All.Ti_Current;
    const bool topo_hit = f.remote_d && f.leaf_node_off_d && f.active_peers_d && f.peer_to_idx_d && f.n_remote > 0 && f.n_active_peers > 0
        && f.leaf_node_off_host.size() == (size_t)f.n_remote
        && f.topo_tree_gen == tree_gen && f.topo_ntopleaves == n_leaves && f.topo_ntopnodes == n_top
        && f.topo_ntask == n_task && f.topo_node_base == node_base && f.topo_self == self;
    if(topo_hit && f.bounds_tree_gen == tree_gen && f.bounds_epoch == be && f.bounds_ti == now
       && f.bounds_mask == supply_mask && f.bounds_jscale == jscale && f.bounds_authority == authority) {
        return true;
    }

    using Exec = Kokkos::DefaultExecutionSpace;
    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    const Exec exec;

    /* Invalidate dynamic bounds before mutating anything; publish only on success. */
    f.bounds_tree_gen = -1;
    if(!topo_hit) {
        f.topo_tree_gen = -1;
        f.n_active_peers = 0;
        f.n_remote = 0;
        /* Keep host staging vectors alive across the upload catch/fence so an
         * exception during deep_copy never destroys an in-flight DMA source. */
        std::vector<int> active_peers;
        std::vector<int> peer_to_idx;
        std::vector<int> peer_slice_off;
        std::vector<int> leaf_domain_node;
        std::vector<int> leaf_node_off;
        int n_act_peers = 0;
        int total_remote = 0;
        try {
            std::vector<int> peer_counts((size_t)n_task, 0);
            for(int l = 0; l < n_leaves; ++l) {
                const int owner = DomainTask[l];
                const int dnode = DomainNodeIndex[l];
                if(owner < 0 || owner >= n_task || dnode < node_base || dnode >= node_base + n_top) {return false;}
                if(owner != self) {
                    peer_counts[(size_t)owner]++;
                    total_remote++;
                }
            }
            if(total_remote <= 0) {return false;}
            peer_to_idx.assign((size_t)n_task, -1);
            active_peers.reserve((size_t)n_task);
            peer_slice_off.reserve((size_t)n_task + 1u);
            int running = 0;
            for(int p = 0; p < n_task; ++p) {
                if(peer_counts[(size_t)p] > 0) {
                    peer_to_idx[(size_t)p] = (int)active_peers.size();
                    active_peers.push_back(p);
                    peer_slice_off.push_back(running);
                    running += peer_counts[(size_t)p];
                }
            }
            peer_slice_off.push_back(running);
            n_act_peers = (int)active_peers.size();
            if(n_act_peers <= 0) {return false;}

            std::vector<int> cursor(peer_slice_off.begin(), peer_slice_off.begin() + n_act_peers);
            leaf_domain_node.resize((size_t)total_remote);
            for(int l = 0; l < n_leaves; ++l) {
                const int owner = DomainTask[l];
                if(owner == self) {continue;}
                const int pidx = peer_to_idx[(size_t)owner];
                leaf_domain_node[(size_t)cursor[(size_t)pidx]++] = DomainNodeIndex[l];
            }
            leaf_node_off.resize((size_t)total_remote);
            for(int pi = 0; pi < n_act_peers; ++pi) {
                const int lo = peer_slice_off[(size_t)pi];
                const int hi = peer_slice_off[(size_t)pi + 1u];
                std::sort(leaf_domain_node.begin() + lo, leaf_domain_node.begin() + hi);
                for(int k = lo; k < hi; ++k) {
                    if(k > lo && leaf_domain_node[(size_t)k] == leaf_domain_node[(size_t)k - 1u]) {return false;}
                    leaf_node_off[(size_t)k] = leaf_domain_node[(size_t)k] - node_base;
                }
            }
        } catch(...) {
            return false;
        }

        bool upload_submitted = false;
        try {
            size_t grow_bytes = 0;
            if(n_act_peers > f.cap_peers) {
                grow_bytes += ((size_t)n_act_peers * 2u + 1u) * sizeof(int);
            }
            if(n_task > f.cap_peer_to_idx) {
                grow_bytes += (size_t)n_task * sizeof(int);
            }
            if(total_remote > f.cap_remote) {
                grow_bytes += (size_t)total_remote * (2u * sizeof(int) + sizeof(SourceReachRemoteLeafPrep));
            }
            if(grow_bytes > 0 && !gizmo_device_has_room(grow_bytes, 0.5)) {return false;}

            if(n_act_peers > f.cap_peers) {
                Kokkos::fence("gx_flat_grow_peers");
                gx_sender_free_ptr(f.active_peers_d); f.active_peers_d = nullptr;
                gx_sender_free_ptr(f.peer_slice_off_d); f.peer_slice_off_d = nullptr;
                f.cap_peers = 0;
                f.active_peers_d = (int *)gizmo_gpu_alloc_device((size_t)n_act_peers * sizeof(int), "gx_flat_active_peers");
                f.peer_slice_off_d = (int *)gizmo_gpu_alloc_device(((size_t)n_act_peers + 1u) * sizeof(int), "gx_flat_slice_off");
                if(!f.active_peers_d || !f.peer_slice_off_d) {gx_sender_flat_release(); return false;}
                f.cap_peers = n_act_peers;
            }
            if(n_task > f.cap_peer_to_idx) {
                Kokkos::fence("gx_flat_grow_peer_map");
                gx_sender_free_ptr(f.peer_to_idx_d); f.peer_to_idx_d = nullptr;
                f.cap_peer_to_idx = 0;
                f.peer_to_idx_d = (int *)gizmo_gpu_alloc_device((size_t)n_task * sizeof(int), "gx_flat_peer_to_idx");
                if(!f.peer_to_idx_d) {gx_sender_flat_release(); return false;}
                f.cap_peer_to_idx = n_task;
            }
            if(total_remote > f.cap_remote) {
                Kokkos::fence("gx_flat_grow_remote");
                f.remote_pin_inflight = false;
                f.remote_pin_failed = false;
                gx_sender_free_ptr(f.leaf_node_off_d); f.leaf_node_off_d = nullptr;
                gx_sender_free_ptr(f.leaf_domain_node_d); f.leaf_domain_node_d = nullptr;
                gx_sender_free_ptr(f.remote_d); f.remote_d = nullptr;
                gizmo_gpu_free_pinned_host(f.remote_pin); f.remote_pin = nullptr;
                f.cap_remote = 0;
                f.leaf_node_off_d = (int *)gizmo_gpu_alloc_device((size_t)total_remote * sizeof(int), "gx_flat_leaf_off");
                f.leaf_domain_node_d = (int *)gizmo_gpu_alloc_device((size_t)total_remote * sizeof(int), "gx_flat_leaf_dnode");
                f.remote_d = (SourceReachRemoteLeafPrep *)gizmo_gpu_alloc_device((size_t)total_remote * sizeof(SourceReachRemoteLeafPrep), "gx_flat_remote");
                if(!f.leaf_node_off_d || !f.leaf_domain_node_d || !f.remote_d) {gx_sender_flat_release(); return false;}
                f.cap_remote = total_remote;
            }
            upload_submitted = true;
            Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(f.active_peers_d, (size_t)n_act_peers),
                              Kokkos::View<const int *, Kokkos::HostSpace, Unm>(active_peers.data(), (size_t)n_act_peers));
            Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(f.peer_to_idx_d, (size_t)n_task),
                              Kokkos::View<const int *, Kokkos::HostSpace, Unm>(peer_to_idx.data(), (size_t)n_task));
            Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(f.peer_slice_off_d, (size_t)n_act_peers + 1u),
                              Kokkos::View<const int *, Kokkos::HostSpace, Unm>(peer_slice_off.data(), (size_t)n_act_peers + 1u));
            Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(f.leaf_node_off_d, (size_t)total_remote),
                              Kokkos::View<const int *, Kokkos::HostSpace, Unm>(leaf_node_off.data(), (size_t)total_remote));
            Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(f.leaf_domain_node_d, (size_t)total_remote),
                              Kokkos::View<const int *, Kokkos::HostSpace, Unm>(leaf_domain_node.data(), (size_t)total_remote));
            /* Fence before host vectors leave scope. */
            exec.fence("gx_flat_topo_upload");
            upload_submitted = false;
            f.remote_pin_inflight = false;
            f.leaf_node_off_host = std::move(leaf_node_off);
            f.n_active_peers = n_act_peers;
            f.n_remote = total_remote;
            f.topo_tree_gen = tree_gen;
            f.topo_ntopleaves = n_leaves;
            f.topo_ntopnodes = n_top;
            f.topo_ntask = n_task;
            f.topo_node_base = node_base;
            f.topo_self = self;
        } catch(...) {
            if(upload_submitted) {
                try {exec.fence("gx_flat_topo_err");}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "gx_flat_remote_prepare: recovery fence failed while topology upload buffers may still be in use",
                        __FILE__, __LINE__, __FUNCTION__);
                }
            }
            gx_sender_flat_release();
            return false;
        }
    }

    if(authority >= 3) {
        if(!f.remote_pin && !f.remote_pin_failed && f.cap_remote >= f.n_remote) {
            f.remote_pin = (SourceReachRemoteLeafPrep *)gizmo_gpu_alloc_pinned_host(
                (size_t)f.cap_remote * sizeof(SourceReachRemoteLeafPrep), "gx_flat_remote_pin");
            if(!f.remote_pin) {f.remote_pin_failed = true;}
        }
        /* Conservative: early declines later in gx_device_sender_walk_flat_sym may leave
         * remote_pin_inflight set; fencing here guarantees prior DMA completion before reuse. */
        if(f.remote_pin && f.remote_pin_inflight) {
            try {exec.fence("gx_flat_pin_reuse");}
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gx_flat_remote_prepare: recovery fence failed before reusing pinned remote-leaf buffer",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            f.remote_pin_inflight = false;
        }
        if(f.remote_pin) {f.remote_pin_inflight = true;}
    }
    if(gpu_build_sender_remote_leaves(f.remote_d, nullptr, f.leaf_node_off_d,
                                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      f.n_remote, supply_mask, jscale, 0.0, nullptr,
                                      f.leaf_node_off_host.data(), authority >= 3 ? f.remote_pin : nullptr) != 0) {
        return false;
    }
    f.bounds_tree_gen = tree_gen;
    f.bounds_epoch = be;
    f.bounds_ti = now;
    f.bounds_mask = supply_mask;
    f.bounds_jscale = jscale;
    f.bounds_authority = authority;
    return true;
}

static bool gx_sender_reserve_queries(int n_queries);

static constexpr size_t GX_SENDER_QUERY_BYTES_LIMIT = 64u * 1024u * 1024u;

static bool gx_sender_ensure_peer_and_query_ws(const struct gx_query_t *h_queries, int n_queries,
                                               bool queries_device, bool parallel_stage)
{
    if(!gx_sender_reserve_queries(n_queries)) {return false;}
    const size_t query_bytes = (size_t)n_queries * sizeof(gx_query_t);
    const size_t query_pin_limit = GX_SENDER_QUERY_BYTES_LIMIT;
    if(g_gx_sender_ws.cap_peers < NTask) {
        Kokkos::fence("gx_sender_grow_peers");
        gx_sender_free_ptr(g_gx_sender_ws.peer_counts_d); g_gx_sender_ws.peer_counts_d = nullptr;
        gx_sender_free_ptr(g_gx_sender_ws.peer_offsets_d); g_gx_sender_ws.peer_offsets_d = nullptr;
        gx_sender_free_ptr(g_gx_sender_ws.peer_cursor_d); g_gx_sender_ws.peer_cursor_d = nullptr;
        gx_sender_free_ptr(g_gx_sender_ws.send_counts_d); g_gx_sender_ws.send_counts_d = nullptr;
        gx_sender_free_ptr(g_gx_sender_ws.send_displs_d); g_gx_sender_ws.send_displs_d = nullptr;
        gizmo_gpu_free_pinned_host(g_gx_sender_ws.send_counts_pin); g_gx_sender_ws.send_counts_pin = nullptr;
        gizmo_gpu_free_pinned_host(g_gx_sender_ws.send_displs_pin); g_gx_sender_ws.send_displs_pin = nullptr;
        g_gx_sender_ws.cap_peers = 0;
        g_gx_sender_ws.peer_counts_d = (int64_t *)gizmo_gpu_alloc_device((size_t)NTask * sizeof(int64_t), "gx_sender_peer_counts");
        g_gx_sender_ws.peer_offsets_d = (int64_t *)gizmo_gpu_alloc_device(((size_t)NTask + 1u) * sizeof(int64_t), "gx_sender_peer_offsets");
        g_gx_sender_ws.peer_cursor_d = (int64_t *)gizmo_gpu_alloc_device((size_t)NTask * sizeof(int64_t), "gx_sender_peer_cursor");
        g_gx_sender_ws.send_counts_d = (int *)gizmo_gpu_alloc_device((size_t)NTask * sizeof(int), "gx_sender_send_counts_d");
        g_gx_sender_ws.send_displs_d = (int *)gizmo_gpu_alloc_device((size_t)NTask * sizeof(int), "gx_sender_send_displs_d");
        g_gx_sender_ws.send_counts_pin = (int *)gizmo_gpu_alloc_pinned_host((size_t)NTask * sizeof(int), "gx_sender_send_counts_pin");
        g_gx_sender_ws.send_displs_pin = (int *)gizmo_gpu_alloc_pinned_host((size_t)NTask * sizeof(int), "gx_sender_send_displs_pin");
        if(!g_gx_sender_ws.peer_counts_d || !g_gx_sender_ws.peer_offsets_d || !g_gx_sender_ws.peer_cursor_d ||
           !g_gx_sender_ws.send_counts_d || !g_gx_sender_ws.send_displs_d ||
           !g_gx_sender_ws.send_counts_pin || !g_gx_sender_ws.send_displs_pin) {return false;}
        g_gx_sender_ws.cap_peers = NTask;
    }
    if(!queries_device && query_bytes <= query_pin_limit && g_gx_sender_ws.queries_pin_cap < n_queries) {
        gizmo_gpu_free_pinned_host(g_gx_sender_ws.queries_pin);
        g_gx_sender_ws.queries_pin = (gx_query_t *)gizmo_gpu_alloc_pinned_host(query_bytes, "gx_sender_queries_pin");
        g_gx_sender_ws.queries_pin_cap = g_gx_sender_ws.queries_pin ? n_queries : 0;
    }
    if(!g_gx_sender_ws.status_pin) {
        g_gx_sender_ws.status_pin = (int *)gizmo_gpu_alloc_pinned_host(GX_SENDER_STATUS_WORDS * sizeof(int), "gx_sender_status_pin");
    }
    if(!g_gx_sender_ws.total_env_pin) {
        g_gx_sender_ws.total_env_pin = (int64_t *)gizmo_gpu_alloc_pinned_host(sizeof(int64_t), "gx_sender_total_env_pin");
    }
    if(!g_gx_sender_ws.status_pin || !g_gx_sender_ws.total_env_pin) {return false;}
    if(!queries_device) {
        if(g_gx_sender_ws.queries_pin && query_bytes <= query_pin_limit) {
            if(parallel_stage && query_bytes > 65536u) {
                const long npieces = (long)((query_bytes + 65535u) / 65536u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(npieces > 1)
#endif
                for(long q = 0; q < npieces; q++) {
                    const size_t a = (size_t)q * 65536u;
                    const size_t m = (query_bytes - a < 65536u) ? query_bytes - a : 65536u;
                    memcpy((unsigned char *)g_gx_sender_ws.queries_pin + a, (const unsigned char *)h_queries + a, m);
                }
            } else {
                memcpy(g_gx_sender_ws.queries_pin, h_queries, query_bytes);
            }
        } else if(!gizmo_gpu_copy_to_device_staged(g_gx_sender_ws.queries_d, h_queries, query_bytes)) {
            return false;
        }
    }
    return true;
}

struct GxFlatEmitFunctor {
    using Exec = Kokkos::DefaultExecutionSpace;
    using TeamPolicy = Kokkos::TeamPolicy<Exec>;
    using TeamMember = typename TeamPolicy::member_type;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using ScratchI = Kokkos::View<int *, typename Exec::scratch_memory_space, Unm>;

    const gx_query_t *qd;
    const SourceReachRemoteLeafPrep *rem_d;
    const int *slice_off_d;
    const int *dnode_d;
    const int *pair_cnt_d;
    const int64_t *pair_off_d;
    gx_export_envelope_t *envd;
    int *statusd;
    int n_queries;
    int n_pairs;
    int64_t total_env;
    int64_t max_window;
    int tsize_arg;

    KOKKOS_INLINE_FUNCTION
    void operator()(const TeamMember &team) const {
        const int64_t tot_lim = (max_window > 0) ? pair_off_d[n_pairs] : total_env;
        if(max_window > 0 && (tot_lim <= 0 || tot_lim > max_window || statusd[1] != 0 || statusd[2] != 0)) {return;}
        const int pair_id = team.league_rank();
        const int expected_cnt = pair_cnt_d[pair_id];
        if(expected_cnt <= 0) {return;}
        const int p_idx = pair_id / n_queries;
        const int qi = pair_id - p_idx * n_queries;
        const int tid = team.team_rank();
        const int tsize = team.team_size();
        ScratchI s_buf(team.team_scratch(0), tsize_arg + NODELISTLENGTH - 1);
        ScratchI s_scan(team.team_scratch(0), tsize_arg);
        ScratchI s_meta(team.team_scratch(0), 3); /* [0]=carry, [1]=out_rel, [2]=emitted_hits */
        const auto q = qd[qi];
        const double qx = q.pos[0], qy = q.pos[1], qz = q.pos[2], reach = q.h;
        const int lo = slice_off_d[p_idx];
        const int hi = slice_off_d[p_idx + 1];
        const int n_slice = hi - lo;
        const int64_t base_env = pair_off_d[pair_id];
        const int64_t reserved_env = pair_off_d[pair_id + 1] - base_env;
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            s_meta(0) = 0;
            s_meta(1) = 0;
            s_meta(2) = 0;
        });
        team.team_barrier();
        const int n_waves = (n_slice + tsize - 1) / tsize;
        for(int w = 0; w < n_waves; ++w) {
            const int k = w * tsize + tid;
            int hit = 0;
            int dnode = -1;
            if(k < n_slice) {
                const auto &rp = rem_d[lo + k];
                const double R_open = (rp.node_h > reach) ? rp.node_h : reach;
                hit = gx_sender_map_overlap_xyz(rp.center[0] - qx, rp.center[1] - qy, rp.center[2] - qz,
                                                rp.half_len, rp.half_len, rp.half_len, R_open);
                if(hit) {dnode = dnode_d[lo + k];}
            }
            s_scan(tid) = hit;
            team.team_barrier();
            int wave_hits = 0;
            Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, tsize),
                [&](const int i, int &upd, const bool final) {
                    const int v = s_scan(i);
                    if(final) {s_scan(i) = upd;}
                    upd += v;
                }, wave_hits);
            team.team_barrier();
            const int carry = s_meta(0);
            if(hit) {
                const int dst_pos = carry + s_scan(tid);
                if(dst_pos < tsize_arg + NODELISTLENGTH - 1) {s_buf(dst_pos) = dnode;}
            }
            team.team_barrier();
            const int avail = carry + wave_hits;
            const int full = avail / NODELISTLENGTH;
            const int out_rel = s_meta(1);
            if(tid < full) {
                const int64_t dst_slot = base_env + (int64_t)out_rel + (int64_t)tid;
                if((int64_t)out_rel + (int64_t)tid < reserved_env && dst_slot < tot_lim) {
                    auto &e = envd[dst_slot];
                    gx_sender_init_envelope(e, q, NODELISTLENGTH);
                    const int src_off = tid * NODELISTLENGTH;
                    for(int j = 0; j < NODELISTLENGTH; ++j) {e.nodes[j] = s_buf(src_off + j);}
                } else {
                    Kokkos::atomic_store(statusd, 1);
                }
            }
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                const int rem = avail - full * NODELISTLENGTH;
                const int shift_off = full * NODELISTLENGTH;
                for(int r = 0; r < rem; ++r) {s_buf(r) = s_buf(shift_off + r);}
                s_meta(0) = rem;
                s_meta(1) = out_rel + full;
                s_meta(2) += wave_hits;
            });
            team.team_barrier();
        }
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            const int rem = s_meta(0);
            int out_rel = s_meta(1);
            const int emitted = s_meta(2);
            if(rem > 0) {
                const int64_t dst_slot = base_env + (int64_t)out_rel;
                if((int64_t)out_rel < reserved_env && dst_slot < tot_lim) {
                    auto &e = envd[dst_slot];
                    gx_sender_init_envelope(e, q, rem);
                    for(int r = 0; r < rem; ++r) {e.nodes[r] = s_buf(r);}
                } else {
                    Kokkos::atomic_store(statusd, 1);
                }
                out_rel++;
            }
            if(emitted != expected_cnt || (int64_t)out_rel != reserved_env) {
                Kokkos::atomic_store(statusd, 1);
            }
        });
    }
};

static int gx_device_sender_walk_flat_sym(const struct gx_query_t *h_queries, int n_queries,
                                          unsigned int supply_mask, double jscale,
                                          struct gx_walk_export_device_result *out, bool queries_device,
                                          struct gx_export_envelope_t *send_window, size_t window_records)
{
    auto decline = [out](int reason) {
        out->decline_reason = reason;
        return GX_SENDER_DECLINED;
    };
    if(!gx_sender_admit_flat_sym(n_queries)) {return decline(GX_SENDER_FLAT);}
    if(!gx_flat_remote_prepare(supply_mask, jscale)) {return decline(GX_SENDER_FLAT);}
    auto &f = g_gx_sender_ws.flat;
    const int n_act_peers = f.n_active_peers;
    const int64_t n_pairs64 = (int64_t)n_act_peers * (int64_t)n_queries;
    if(n_act_peers <= 0 || f.n_remote <= 0 || n_pairs64 <= 0 || n_pairs64 > 262144LL) {
        return decline(GX_SENDER_FLAT);
    }
    const int n_pairs = (int)n_pairs64;
    if(!gx_sender_ensure_peer_and_query_ws(h_queries, n_queries, queries_device, /*parallel_stage=*/false)) {
        return decline(GX_SENDER_SETUP);
    }
    const size_t query_bytes = (size_t)n_queries * sizeof(gx_query_t);
    const size_t query_pin_limit = GX_SENDER_QUERY_BYTES_LIMIT;
    if(n_pairs > f.cap_pairs) {
        const size_t pair_bytes = (size_t)n_pairs * sizeof(int) + ((size_t)n_pairs + 1u) * sizeof(int64_t);
        if(!gizmo_device_has_room(pair_bytes, 0.5)) {return decline(GX_SENDER_SETUP);}
        Kokkos::fence("gx_flat_grow_pairs");
        gx_sender_free_ptr(f.pair_hit_cnt_d); f.pair_hit_cnt_d = nullptr;
        gx_sender_free_ptr(f.pair_env_off_d); f.pair_env_off_d = nullptr;
        f.cap_pairs = 0;
        f.pair_hit_cnt_d = (int *)gizmo_gpu_alloc_device((size_t)n_pairs * sizeof(int), "gx_flat_pair_cnt");
        f.pair_env_off_d = (int64_t *)gizmo_gpu_alloc_device(((size_t)n_pairs + 1u) * sizeof(int64_t), "gx_flat_pair_off");
        if(!f.pair_hit_cnt_d || !f.pair_env_off_d) {return decline(GX_SENDER_SETUP);}
        f.cap_pairs = n_pairs;
    }

    using Exec = Kokkos::DefaultExecutionSpace;
    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using TeamPolicy = Kokkos::TeamPolicy<Exec>;
    using TeamMember = typename TeamPolicy::member_type;
    using ScratchI = Kokkos::View<int *, typename Exec::scratch_memory_space, Unm>;
    const Exec exec;

    const gx_query_t *qd = queries_device ? h_queries : g_gx_sender_ws.queries_d;
    const SourceReachRemoteLeafPrep *rem_d = f.remote_d;
    const int *slice_off_d = f.peer_slice_off_d;
    const int *act_peers_d = f.active_peers_d;
    const int *dnode_d = f.leaf_domain_node_d;
    int *pair_cnt_d = f.pair_hit_cnt_d;
    int64_t *pair_off_d = f.pair_env_off_d;
    int *statusd = g_gx_sender_ws.status_d;
    int *send_counts_d = g_gx_sender_ws.send_counts_d;
    int *send_displs_d = g_gx_sender_ws.send_displs_d;
    const int ntask = NTask;

    try {
        if(!queries_device && g_gx_sender_ws.queries_pin && query_bytes <= query_pin_limit
           && g_gx_sender_ws.queries_pin_cap >= n_queries) {
            Kokkos::deep_copy(exec,
                Kokkos::View<gx_query_t *, DevSp, Unm>(g_gx_sender_ws.queries_d, (size_t)n_queries),
                Kokkos::View<const gx_query_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.queries_pin, (size_t)n_queries));
        }
        Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(statusd, GX_SENDER_STATUS_WORDS), 0);

        auto count_functor = KOKKOS_LAMBDA(const TeamMember &team) {
            const int pair_id = team.league_rank();
            const int p_idx = pair_id / n_queries;
            const int qi = pair_id - p_idx * n_queries;
            const auto q = qd[qi];
            const double qx = q.pos[0], qy = q.pos[1], qz = q.pos[2], reach = q.h;
            const bool finite_q = !gx_sender_nonfinite(qx) && !gx_sender_nonfinite(qy)
                && !gx_sender_nonfinite(qz) && !gx_sender_nonfinite(reach);
            if(!finite_q) {
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    pair_cnt_d[pair_id] = 0;
                    if(p_idx == 0) {Kokkos::atomic_inc(statusd + 1);}
                });
                return;
            }
            const int lo = slice_off_d[p_idx];
            const int hi = slice_off_d[p_idx + 1];
            const int n_slice = hi - lo;
            int cnt = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_slice), [&](const int k, int &acc) {
                const auto &rp = rem_d[lo + k];
                const double R_open = (rp.node_h > reach) ? rp.node_h : reach;
                acc += gx_sender_map_overlap_xyz(rp.center[0] - qx, rp.center[1] - qy, rp.center[2] - qz,
                                                 rp.half_len, rp.half_len, rp.half_len, R_open);
            }, cnt);
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                pair_cnt_d[pair_id] = cnt;
            });
        };
        static int s_flat_cnt_team = 0;
        if(s_flat_cnt_team <= 0) {
            const int mt = TeamPolicy(exec, 1, Kokkos::AUTO, 1).team_size_max(count_functor, Kokkos::ParallelForTag());
            s_flat_cnt_team = (mt > 0 && mt < 64) ? mt : 64;
        }
        const int use_cnt_team = s_flat_cnt_team;
        Kokkos::parallel_for("gx_flat_sender_count", TeamPolicy(exec, n_pairs, use_cnt_team, 1), count_functor);

        const int *peer_to_idx_d = f.peer_to_idx_d;
        auto run_flat_emit = [&](gx_export_envelope_t *envd, int64_t total_arg, int64_t max_win_arg) {
            static int s_flat_emit_team = 0;
            if(s_flat_emit_team <= 0) {
                const GxFlatEmitFunctor probe_f{qd, rem_d, slice_off_d, dnode_d, pair_cnt_d, pair_off_d,
                                                envd, statusd, n_queries, n_pairs, total_arg, max_win_arg, 64};
                const size_t sh64 = ScratchI::shmem_size(64 + NODELISTLENGTH - 1) + ScratchI::shmem_size(64) + ScratchI::shmem_size(3);
                TeamPolicy ppol(exec, 1, Kokkos::AUTO, 1);
                ppol.set_scratch_size(0, Kokkos::PerTeam(sh64));
                const int mt = ppol.team_size_max(probe_f, Kokkos::ParallelForTag());
                s_flat_emit_team = (mt > 0 && mt < 64) ? mt : 64;
            }
            const int use_emit_team = s_flat_emit_team;
            const size_t emit_sh = ScratchI::shmem_size(use_emit_team + NODELISTLENGTH - 1)
                + ScratchI::shmem_size(use_emit_team) + ScratchI::shmem_size(3);
            TeamPolicy emit_pol(exec, n_pairs, use_emit_team, 1);
            emit_pol.set_scratch_size(0, Kokkos::PerTeam(emit_sh));
            const GxFlatEmitFunctor emit_f{qd, rem_d, slice_off_d, dnode_d, pair_cnt_d, pair_off_d,
                                           envd, statusd, n_queries, n_pairs, total_arg, max_win_arg, use_emit_team};
            Kokkos::parallel_for("gx_flat_sender_emit", emit_pol, emit_f);
        };

        auto launch_peer_meta = [&]() {
            Kokkos::parallel_for("gx_flat_sender_peer_meta", Kokkos::RangePolicy<Exec>(exec, 0, ntask),
                KOKKOS_LAMBDA(const int p) {
                    const int pi = peer_to_idx_d[p];
                    if(pi < 0) {
                        send_counts_d[p] = 0;
                        send_displs_d[p] = 0;
                    } else {
                        const int64_t lo_env = pair_off_d[(int64_t)pi * n_queries];
                        const int64_t hi_env = pair_off_d[(int64_t)(pi + 1) * n_queries];
                        send_displs_d[p] = (int)lo_env;
                        send_counts_d[p] = (int)(hi_env - lo_env);
                    }
                });
        };

        int64_t total_env = 0;
        bool emit_to_window = false;
        const bool fast_single_fence = (send_window != nullptr && window_records > 0 && g_gx_sender_ws.total_env_pin != nullptr);
        if(fast_single_fence) {
            const int64_t win_cap = (window_records > (size_t)INT_MAX) ? (int64_t)INT_MAX : (int64_t)window_records;
            constexpr bool pin_dev_ok = Kokkos::SpaceAccessibility<Exec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
            const bool use_fused_flat_scan = !gizmo_gpu_default_space_is_host() && n_pairs <= 4096 && ntask <= 1024;
            if(use_fused_flat_scan) {
                using ScratchI64 = Kokkos::View<int64_t *, typename Exec::scratch_memory_space, Unm>;
                constexpr int kScanTeam = 256;
                int64_t *const total_env_pin_v = g_gx_sender_ws.total_env_pin;
                int *const sc_pin_v = g_gx_sender_ws.send_counts_pin;
                int *const sd_pin_v = g_gx_sender_ws.send_displs_pin;
                TeamPolicy spol(exec, 1, kScanTeam, 1);
                spol.set_scratch_size(0, Kokkos::PerTeam(ScratchI64::shmem_size(kScanTeam)));
                Kokkos::parallel_for("gx_flat_sender_scan_fused", spol,
                    KOKKOS_LAMBDA(const TeamMember &team) {
                        const int tid = team.team_rank();
                        const int tsize = team.team_size();
                        ScratchI64 s_blk(team.team_scratch(0), tsize);
                        const int chunk = (n_pairs + tsize - 1) / tsize;
                        const int lo = (tid * chunk < n_pairs) ? (tid * chunk) : n_pairs;
                        const int hi = (lo + chunk < n_pairs) ? (lo + chunk) : n_pairs;
                        int64_t my_sum = 0;
                        for(int k = lo; k < hi; ++k) {
                            const int c = pair_cnt_d[k];
                            if(c > 0) {my_sum += (int64_t)((c + NODELISTLENGTH - 1) / NODELISTLENGTH);}
                        }
                        s_blk(tid) = my_sum;
                        team.team_barrier();
                        int64_t grand = 0;
                        Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, tsize),
                            [&](const int i, int64_t &upd, const bool final) {
                                const int64_t v = s_blk(i);
                                if(final) {s_blk(i) = upd;}
                                upd += v;
                            }, grand);
                        team.team_barrier();
                        int64_t cur = s_blk(tid);
                        for(int k = lo; k < hi; ++k) {
                            pair_off_d[k] = cur;
                            const int c = pair_cnt_d[k];
                            if(c > 0) {cur += (int64_t)((c + NODELISTLENGTH - 1) / NODELISTLENGTH);}
                        }
                        if(tid == 0) {
                            pair_off_d[n_pairs] = grand;
                            if(grand < 0 || grand > win_cap) {statusd[2] = 1;}
                            if constexpr (pin_dev_ok) {*total_env_pin_v = grand;}
                        }
                        team.team_barrier();
                        for(int p = tid; p < ntask; p += tsize) {
                            const int pi = peer_to_idx_d[p];
                            int sc_v = 0, sd_v = 0;
                            if(pi >= 0) {
                                const int64_t lo_env = pair_off_d[(int64_t)pi * n_queries];
                                const int64_t hi_env = pair_off_d[(int64_t)(pi + 1) * n_queries];
                                sd_v = (int)lo_env;
                                sc_v = (int)(hi_env - lo_env);
                            }
                            send_counts_d[p] = sc_v;
                            send_displs_d[p] = sd_v;
                            if constexpr (pin_dev_ok) {
                                sc_pin_v[p] = sc_v;
                                sd_pin_v[p] = sd_v;
                            }
                        }
                    });
                run_flat_emit(send_window, 0, win_cap);
                if constexpr (!pin_dev_ok) {
                    Kokkos::deep_copy(exec, Kokkos::View<int64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.total_env_pin, 1),
                                      Kokkos::View<const int64_t *, DevSp, Unm>(pair_off_d + n_pairs, 1));
                    Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_counts_pin, (size_t)ntask),
                                      Kokkos::View<const int *, DevSp, Unm>(send_counts_d, (size_t)ntask));
                    Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_displs_pin, (size_t)ntask),
                                      Kokkos::View<const int *, DevSp, Unm>(send_displs_d, (size_t)ntask));
                }
                /* Always copy statusd AFTER run_flat_emit because GxFlatEmitFunctor can write statusd[0]. */
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.status_pin, GX_SENDER_HOST_STATUS_WORDS),
                                  Kokkos::View<const int *, DevSp, Unm>(statusd, GX_SENDER_HOST_STATUS_WORDS));
            } else {
                Kokkos::parallel_scan("gx_flat_sender_scan", Kokkos::RangePolicy<Exec>(exec, 0, n_pairs + 1),
                    KOKKOS_LAMBDA(const int k, int64_t &u, const bool final) {
                        if(final) {
                            pair_off_d[k] = u;
                            if(k == n_pairs && (u < 0 || u > win_cap)) {statusd[2] = 1;}
                        }
                        if(k < n_pairs) {
                            const int c = pair_cnt_d[k];
                            if(c > 0) {u += (int64_t)((c + NODELISTLENGTH - 1) / NODELISTLENGTH);}
                        }
                    });
                launch_peer_meta();
                run_flat_emit(send_window, 0, win_cap);
                Kokkos::deep_copy(exec, Kokkos::View<int64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.total_env_pin, 1),
                                  Kokkos::View<const int64_t *, DevSp, Unm>(pair_off_d + n_pairs, 1));
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.status_pin, GX_SENDER_HOST_STATUS_WORDS),
                                  Kokkos::View<const int *, DevSp, Unm>(statusd, GX_SENDER_HOST_STATUS_WORDS));
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_counts_pin, (size_t)ntask),
                                  Kokkos::View<const int *, DevSp, Unm>(send_counts_d, (size_t)ntask));
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_displs_pin, (size_t)ntask),
                                  Kokkos::View<const int *, DevSp, Unm>(send_displs_d, (size_t)ntask));
            }
            exec.fence("gx_flat_sender_done");
            f.remote_pin_inflight = false;
            if(gizmo_gpu_check_last_error("gx_flat_sender_emit", n_pairs) != 0) {return decline(GX_SENDER_SETUP);}
            if(g_gx_sender_ws.status_pin[1] != 0) {return GX_SENDER_FAILED;}
            total_env = *g_gx_sender_ws.total_env_pin;
            if(total_env < 0 || total_env > (int64_t)INT_MAX) {return decline(GX_SENDER_SETUP);}
            if(total_env > 0 && (uint64_t)total_env <= window_records) {
                emit_to_window = true;
                if(g_gx_sender_ws.status_pin[0] != 0) {return decline(GX_SENDER_SETUP);}
            } else if(total_env > 0) {
                /* Window overflow fallback: guarded emit above was a no-op; emit into envelopes_d. */
                const size_t env_bytes = (size_t)total_env * sizeof(gx_export_envelope_t);
                if(g_gx_sender_ws.cap_envelopes < total_env) {
                    if(!gizmo_device_has_room(env_bytes, 0.5)) {return decline(GX_SENDER_SETUP);}
                    Kokkos::fence("gx_flat_grow_env");
                    gx_sender_free_ptr(g_gx_sender_ws.envelopes_d); g_gx_sender_ws.envelopes_d = nullptr;
                    gizmo_gpu_free_pinned_host(g_gx_sender_ws.envelopes_pin); g_gx_sender_ws.envelopes_pin = nullptr;
                    g_gx_sender_ws.envelopes_pin_cap = 0;
                    g_gx_sender_ws.envelopes_d = (gx_export_envelope_t *)gizmo_gpu_alloc_device(env_bytes, "gx_sender_envelopes");
                    g_gx_sender_ws.cap_envelopes = g_gx_sender_ws.envelopes_d ? total_env : 0;
                    if(!g_gx_sender_ws.envelopes_d) {return decline(GX_SENDER_SETUP);}
                    if(env_bytes <= 128u * 1024u * 1024u) {
                        g_gx_sender_ws.envelopes_pin = (gx_export_envelope_t *)gizmo_gpu_alloc_pinned_host(env_bytes, "gx_sender_envelopes_pin");
                        g_gx_sender_ws.envelopes_pin_cap = g_gx_sender_ws.envelopes_pin ? total_env : 0;
                    }
                }
                run_flat_emit(g_gx_sender_ws.envelopes_d, total_env, 0);
                if(g_gx_sender_ws.envelopes_pin_cap >= total_env) {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<gx_export_envelope_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.envelopes_pin, (size_t)total_env),
                        Kokkos::View<const gx_export_envelope_t *, DevSp, Unm>(g_gx_sender_ws.envelopes_d, (size_t)total_env));
                }
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.status_pin, GX_SENDER_HOST_STATUS_WORDS),
                                  Kokkos::View<const int *, DevSp, Unm>(statusd, GX_SENDER_HOST_STATUS_WORDS));
                exec.fence("gx_flat_sender_overflow_done");
                if(gizmo_gpu_check_last_error("gx_flat_sender_emit_fb", (int)total_env) != 0) {return decline(GX_SENDER_SETUP);}
                if(g_gx_sender_ws.status_pin[1] != 0) {return GX_SENDER_FAILED;}
                if(g_gx_sender_ws.status_pin[0] != 0) {return decline(GX_SENDER_SETUP);}
            }
        } else {
            int64_t total_env64 = 0;
            Kokkos::parallel_scan("gx_flat_sender_scan", Kokkos::RangePolicy<Exec>(exec, 0, n_pairs + 1),
                KOKKOS_LAMBDA(const int k, int64_t &u, const bool final) {
                    if(final) {pair_off_d[k] = u;}
                    if(k < n_pairs) {
                        const int c = pair_cnt_d[k];
                        if(c > 0) {u += (int64_t)((c + NODELISTLENGTH - 1) / NODELISTLENGTH);}
                    } else if(statusd[1] > 0) {
                        u += GX_SENDER_SCAN_OVERFLOW;
                    }
                }, total_env64);
            if(gizmo_gpu_check_last_error("gx_flat_sender_scan", n_pairs) != 0) {
                exec.fence("gx_flat_err");
                f.remote_pin_inflight = false;
                return decline(GX_SENDER_SETUP);
            }
            /* Non-finite query detected after pre-discovery validation: fail loudly for controlled stop. */
            if(total_env64 >= GX_SENDER_SCAN_OVERFLOW) {
                exec.fence("gx_flat_badq");
                f.remote_pin_inflight = false;
                return GX_SENDER_FAILED;
            }
            if(total_env64 < 0 || total_env64 > (int64_t)INT_MAX) {
                exec.fence("gx_flat_overflow");
                f.remote_pin_inflight = false;
                return decline(GX_SENDER_SETUP);
            }
            total_env = total_env64;
            emit_to_window = send_window && total_env > 0 && (uint64_t)total_env <= window_records;
            if(total_env > 0 && !emit_to_window) {
                const size_t env_bytes = (size_t)total_env * sizeof(gx_export_envelope_t);
                if(g_gx_sender_ws.cap_envelopes < total_env) {
                    if(!gizmo_device_has_room(env_bytes, 0.5)) {return decline(GX_SENDER_SETUP);}
                    Kokkos::fence("gx_flat_grow_env");
                    gx_sender_free_ptr(g_gx_sender_ws.envelopes_d); g_gx_sender_ws.envelopes_d = nullptr;
                    gizmo_gpu_free_pinned_host(g_gx_sender_ws.envelopes_pin); g_gx_sender_ws.envelopes_pin = nullptr;
                    g_gx_sender_ws.envelopes_pin_cap = 0;
                    g_gx_sender_ws.envelopes_d = (gx_export_envelope_t *)gizmo_gpu_alloc_device(env_bytes, "gx_sender_envelopes");
                    g_gx_sender_ws.cap_envelopes = g_gx_sender_ws.envelopes_d ? total_env : 0;
                    if(!g_gx_sender_ws.envelopes_d) {return decline(GX_SENDER_SETUP);}
                    if(env_bytes <= 128u * 1024u * 1024u) {
                        g_gx_sender_ws.envelopes_pin = (gx_export_envelope_t *)gizmo_gpu_alloc_pinned_host(env_bytes, "gx_sender_envelopes_pin");
                        g_gx_sender_ws.envelopes_pin_cap = g_gx_sender_ws.envelopes_pin ? total_env : 0;
                    }
                }
            }
            launch_peer_meta();
            if(total_env > 0) {
                gx_export_envelope_t *const envd = emit_to_window ? send_window : g_gx_sender_ws.envelopes_d;
                run_flat_emit(envd, total_env, 0);
                if(!emit_to_window && g_gx_sender_ws.envelopes_pin_cap >= total_env) {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<gx_export_envelope_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.envelopes_pin, (size_t)total_env),
                        Kokkos::View<const gx_export_envelope_t *, DevSp, Unm>(envd, (size_t)total_env));
                }
            }
            Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.status_pin, GX_SENDER_HOST_STATUS_WORDS),
                              Kokkos::View<const int *, DevSp, Unm>(statusd, GX_SENDER_HOST_STATUS_WORDS));
            Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_counts_pin, (size_t)ntask),
                              Kokkos::View<const int *, DevSp, Unm>(send_counts_d, (size_t)ntask));
            Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_displs_pin, (size_t)ntask),
                              Kokkos::View<const int *, DevSp, Unm>(send_displs_d, (size_t)ntask));
            exec.fence("gx_flat_sender_done");
            f.remote_pin_inflight = false;
            if(gizmo_gpu_check_last_error("gx_flat_sender_emit", (int)total_env) != 0) {return decline(GX_SENDER_SETUP);}
            if(g_gx_sender_ws.status_pin[1] != 0) {return GX_SENDER_FAILED;}
            if(g_gx_sender_ws.status_pin[0] != 0) {return decline(GX_SENDER_SETUP);}
        }

        auto *host_envelopes = g_gx_sender_ws.envelopes_pin;
        if(emit_to_window) {
            host_envelopes = nullptr;
        } else if(total_env > 0 && total_env > g_gx_sender_ws.envelopes_pin_cap) {
            auto &staged = g_gx_sender_ws.envelopes_host;
            staged.resize((size_t)total_env);
            if(!gizmo_gpu_copy_from_device_staged(staged.data(), g_gx_sender_ws.envelopes_d,
                                                   staged.size() * sizeof(staged[0]))) {
                staged.clear();
                return decline(GX_SENDER_SETUP);
            }
            host_envelopes = staged.data();
        }
        out->n_envelopes = (long)total_env;
        out->envelopes_pin = host_envelopes;
        out->envelopes_device = emit_to_window ? send_window : nullptr;
        out->send_counts_pin = g_gx_sender_ws.send_counts_pin;
        out->send_displs_pin = g_gx_sender_ws.send_displs_pin;
        out->fallback_pin = nullptr;
        out->fallback_queries = 0;
        out->used_flat_sym = true;
    } catch(...) {
        try {Kokkos::fence("gx_flat_sender_recover"); f.remote_pin_inflight = false;}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "gx_device_sender_walk_flat_sym: recovery fence failed while sender buffers may still be in use",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gx_device_sender_result_release(out);
        return decline(GX_SENDER_SETUP);
    }
    return GX_SENDER_COMPLETED;
}

/* Build parent pointers, per-node direct child counts, top-leaf list, and remote-leaf-to-top-node map
 * from threaded octree s.top_walk in a single O(n_top) host DFS pass (once per treebuild). */
static bool gx_sender_build_top_j_topology(const SourceReachDeviceSnapshot::TopWalkNode *top_walk, int n_top, int n_remote,
                                           std::vector<int> &h_parent, std::vector<int> &h_child_cnt,
                                           std::vector<int> &h_top_leaves, std::vector<int> &h_rem_node)
{
    if(!top_walk || n_top <= 0 || n_remote <= 0) {return false;}
    try {
        h_parent.assign((size_t)n_top, -1);
        h_child_cnt.assign((size_t)n_top, 0);
        h_top_leaves.clear();
        h_top_leaves.reserve((size_t)n_remote);
        h_rem_node.assign((size_t)n_remote, -1);
        std::vector<unsigned char> visited((size_t)n_top, 0);
        struct Frame { int node; int exit_sib; };
        std::vector<Frame> st;
        st.reserve(64);
        int cur = 0;
        while(cur >= 0) {
            if(cur >= n_top || visited[(size_t)cur]) {return false;}
            visited[(size_t)cur] = 1;
            while(!st.empty() && st.back().exit_sib == cur) {st.pop_back();}
            if(st.size() >= 127u) {return false;}
            const int par = st.empty() ? -1 : st.back().node;
            h_parent[(size_t)cur] = par;
            if(par >= 0) {h_child_cnt[(size_t)par]++;}
            const auto &nd = top_walk[cur];
            if(nd.leaf >= 0) {
                h_top_leaves.push_back(cur);
                if(nd.leaf < n_remote && DomainTask[nd.leaf] != ThisTask) {
                    h_rem_node[(size_t)nd.leaf] = cur;
                }
                cur = nd.sib_rel;
            } else {
                if(nd.next_rel < 0 || nd.next_rel >= n_top) {return false;}
                st.push_back(Frame{cur, nd.sib_rel});
                cur = nd.next_rel;
            }
        }
        if(h_top_leaves.empty()) {return false;}
        for(int i = 0; i < n_top; ++i) {
            if(visited[(size_t)i] && top_walk[i].leaf < 0 && h_child_cnt[(size_t)i] <= 0) {return false;}
        }
        return true;
    } catch(...) {
        return false;
    }
}

/* Refresh conservative per-top-node remote j-side extent m.top_j_ext[0..n_top) on GPU
 * via O(n_top) bottom-up atomic-countdown reduction (max 8 direct children contend per internal
 * node instead of n_remote-way root CAS contention). Optional under HBM pressure: returns false
 * cleanly without failing the mirror, leaving noslot rows on existing fallback=3. */
static bool gx_sender_refresh_top_j_ext(GxSenderMirror &m, int n_top, int n_remote,
                                        const Kokkos::DefaultExecutionSpace &exec)
{
    if(!m.top_topo_ready || !m.top_parent || !m.top_child_cnt || !m.top_leaves || !m.remote_top_node ||
       !m.top || !m.remote || n_top <= 0 || n_remote <= 0 || m.n_top_leaves <= 0) {return false;}
    if(!m.top_j_ext || !m.top_done || n_top > m.cap_top_j) {
        const size_t need_bytes = (size_t)n_top * (sizeof(double) + sizeof(int));
        if(!gizmo_gpu_let_hbm_fits(need_bytes)) {return false;}
        if(!gx_sender_grow_mirror_buffer(m.top_j_ext, m.cap_top_j, n_top, "gx_sender_top_j_ext") ||
           !gx_sender_grow_mirror_buffer(m.top_done, m.cap_top_j, n_top, "gx_sender_top_done")) {
            if(!m.top_j_ext || !m.top_done) {m.cap_top_j = 0;}
            return false;
        }
        m.cap_top_j = std::max(m.cap_top_j, n_top);
    }
    using Policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;
    const GxSenderTopWalkNode *top = m.top;
    const int *parent = m.top_parent;
    const int *child_cnt = m.top_child_cnt;
    const int *top_leaves = m.top_leaves;
    const int *rem_node = m.remote_top_node;
    const GxSenderRemoteLeaf *remote = m.remote;
    double *top_j_ext = m.top_j_ext;
    int *top_done = m.top_done;
    const int n_leaves = m.n_top_leaves;
    Kokkos::parallel_for("gx_sender_top_j_init", Policy(exec, 0, n_top),
        KOKKOS_LAMBDA(const int no) {
            top_j_ext[no] = -1.0;
            top_done[no] = 0;
        });
    Kokkos::parallel_for("gx_sender_top_j_prop", Policy(exec, 0, n_leaves),
        KOKKOS_LAMBDA(const int k) {
            const int no = top_leaves[k];
            if(no < 0 || no >= n_top) {return;}
            const int l = top[no].leaf;
            double cur_ext = -1.0;
            if(l >= 0 && l < n_remote && rem_node[l] == no) {
                const GxSenderRemoteLeaf &rp = remote[l];
                if(gx_sender_nonfinite(rp.node_h) || rp.node_h > 0.0) {
                    const bool leaf_finite = !gx_sender_nonfinite(rp.node_h) && !gx_sender_nonfinite(rp.half_len) &&
                        !gx_sender_nonfinite(rp.center[0]) && !gx_sender_nonfinite(rp.center[1]) && !gx_sender_nonfinite(rp.center[2]) &&
                        !gx_sender_nonfinite(top[no].center[0]) && !gx_sender_nonfinite(top[no].center[1]) && !gx_sender_nonfinite(top[no].center[2]);
                    if(!leaf_finite) {
                        cur_ext = INFINITY;
                    } else {
                        double dx = rp.center[0] - top[no].center[0];
                        double dy = rp.center[1] - top[no].center[1];
                        double dz = rp.center[2] - top[no].center[2];
                        gx_sender_nearest_image(dx, dy, dz);
                        const double dmax = Kokkos::fmax(Kokkos::fmax(fabs(dx), fabs(dy)), fabs(dz));
                        const double safe_ext = (dmax + rp.half_len + rp.node_h) * (1.0 + 1.e-11) + 1.e-12;
                        bool wraps = false;
#ifdef BOX_PERIODIC
                        const double min_box = Kokkos::fmin(Kokkos::fmin((double)boxSize_X, (double)boxSize_Y), (double)boxSize_Z);
                        if(safe_ext >= 0.49 * min_box) {wraps = true;}
#endif
#if defined(BOX_SHEARING) && (BOX_SHEARING > 1)
                        wraps = true;
#endif
                        cur_ext = wraps ? INFINITY : safe_ext;
                    }
                }
            }
            top_j_ext[no] = cur_ext;
            int c = no;
            int p = parent[c];
            int guard = 0;
            while(p >= 0 && p < n_top && guard++ < 128) {
                if(cur_ext >= 0.0) {
                    double need_ext = INFINITY;
                    if(!gx_sender_nonfinite(cur_ext) &&
                       !gx_sender_nonfinite(top[c].center[0]) && !gx_sender_nonfinite(top[c].center[1]) && !gx_sender_nonfinite(top[c].center[2]) &&
                       !gx_sender_nonfinite(top[p].center[0]) && !gx_sender_nonfinite(top[p].center[1]) && !gx_sender_nonfinite(top[p].center[2])) {
                        double dx = top[c].center[0] - top[p].center[0];
                        double dy = top[c].center[1] - top[p].center[1];
                        double dz = top[c].center[2] - top[p].center[2];
                        gx_sender_nearest_image(dx, dy, dz);
                        const double dmax = Kokkos::fmax(Kokkos::fmax(fabs(dx), fabs(dy)), fabs(dz));
                        const double safe_ext = (dmax + cur_ext) * (1.0 + 1.e-11) + 1.e-12;
                        bool wraps = false;
#ifdef BOX_PERIODIC
                        const double min_box = Kokkos::fmin(Kokkos::fmin((double)boxSize_X, (double)boxSize_Y), (double)boxSize_Z);
                        if(safe_ext >= 0.49 * min_box) {wraps = true;}
#endif
#if defined(BOX_SHEARING) && (BOX_SHEARING > 1)
                        wraps = true;
#endif
                        need_ext = wraps ? INFINITY : safe_ext;
                    }
                    gx_atomic_max_double(&top_j_ext[p], need_ext);
                }
                Kokkos::memory_fence();
                const int done = Kokkos::atomic_fetch_add(&top_done[p], 1) + 1;
                if(done < child_cnt[p]) {break;}
                Kokkos::memory_fence();
                cur_ext = Kokkos::atomic_load(&top_j_ext[p]);
                c = p;
                p = parent[p];
            }
        });
    return gizmo_gpu_check_last_error("gx_sender_top_j_prop", n_leaves) == 0;
}

/* Build GxSenderMirror's per-step remote bounds, fallback list, and fallback clusters
 * directly on the GPU from gpu_gravity_tree_soa() / device AoS without invoking CPU
 * source_reach_map_build_split_prep() or D2H top-node packing. Always builds the reverse
 * index on update (amortized by the caller's work-proportional admission gate) so long-span
 * own leaves never bounce queries back to the CPU with fallback=3. */
static int gx_sender_alloc_mirror_gpu(const SourceReachDeviceSnapshot &s, double now_drift)
{
    if(s.n_recv < 0 || s.n_recv > (int64_t)INT_MAX || s.n_top_walk <= 0 || s.n_own <= 0 ||
       s.n_leaf_to_own_slot <= 0 || s.n_remote <= 0 || !s.widen_allowed || !s.growth_allowed || !s.stale) {
        return 0;
    }
    GxSenderMirror &m = g_gx_sender_ws.mirror;
    const long tree_gen = force_treebuild_generation();
    const bool static_same = gx_sender_mirror_static_same(m, s, tree_gen);
    const bool prep_same = static_same && m.stale_epoch == s.stale_epoch &&
        m.bound_epoch == s.bound_epoch && m.ti_now == s.ti_now &&
        m.type_mask == s.type_mask && m.j_reach_scale == s.j_reach_scale;
    if(prep_same && m.reverse_built) {return 1;}

    const Kokkos::DefaultExecutionSpace exec;
    using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using Policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;

    if(prep_same) {
        try {
            gx_sender_build_reverse_index(m, s, exec);
            m.reverse_built = true;
            return 1;
        } catch(...) {
            gx_sender_mirror_release();
            return 0;
        }
    }

    /* Aggregate HBM headroom precheck before mutating or growing mirror buffers (excluding borrowed recv). */
    {
        size_t grow_bytes = 0;
        auto add_grow = [&](int cap, int need, size_t elem) {
            if(need > cap && need > 0) {grow_bytes += (size_t)need * elem;}
        };
        if(!static_same) {
            add_grow(m.cap_top, s.n_top_walk, sizeof(*m.top));
            add_grow(m.cap_own, s.n_own, sizeof(*m.own));
            add_grow(m.cap_leaf, s.n_leaf_to_own_slot, sizeof(*m.leaf_to_slot));
            if(!s.recv_on_device) {
                const int cur_recv_cap = m.recv_borrowed ? 0 : m.cap_recv;
                add_grow(cur_recv_cap, (int)s.n_recv, sizeof(*m.recv));
            }
        }
        add_grow(m.cap_remote, s.n_remote, sizeof(*m.remote));
        if(s.n_remote > m.cap_leaf_meta && s.n_remote > 0) {
            grow_bytes += (size_t)s.n_remote * (sizeof(int) + 2u * sizeof(float) + 2u * sizeof(unsigned char));
        }
        if(grow_bytes > 0 && !gizmo_gpu_let_hbm_fits(grow_bytes)) {return 0;}
    }

    /* Invalidate epochs and top_j_ready before mutating buffers; republish only after full build succeeds. */
    const bool stale_same = static_same && m.stale_uploaded_epoch == s.stale_epoch;
    m.tree_epoch = -1;
    m.map_gen = -1;
    m.reverse_built = false;
    m.n_reverse_spans = 0;
    m.top_j_ready = false;
    if(!static_same) {m.top_topo_ready = false;}

    int fb_count = 0, n_l1 = 0, n_l2 = 0;
    bool top_j_ok = false;
    try {
        if(!static_same) {
            if(s.recv_on_device) {
                if(!m.recv_borrowed && m.recv) {
                    Kokkos::fence("gx_sender_release_owned_recv");
                    gx_sender_free_ptr(m.recv);
                }
                m.recv = const_cast<GxSenderReachEntry *>(s.recv);
                m.cap_recv = 0;
                m.recv_borrowed = true;
            } else {
                gx_sender_invalidate_srm_recv();
            }
        }
        if((!static_same &&
            (!gx_sender_grow_mirror_buffer(m.top, m.cap_top, s.n_top_walk, "gx_sender_top") ||
             !gx_sender_grow_mirror_buffer(m.own, m.cap_own, s.n_own, "gx_sender_own") ||
             !gx_sender_grow_mirror_buffer(m.leaf_to_slot, m.cap_leaf, s.n_leaf_to_own_slot, "gx_sender_leaf_slot") ||
             (!m.recv_borrowed && !gx_sender_grow_mirror_buffer(m.recv, m.cap_recv, (int)s.n_recv, "gx_sender_recv")))) ||
           !gx_sender_grow_mirror_buffer(m.remote, m.cap_remote, s.n_remote, "gx_sender_remote") ||
           !gx_sender_grow_mirror_buffer(m.leaf_node_off, m.cap_leaf_meta, s.n_remote, "gx_sender_leaf_off") ||
           !gx_sender_grow_mirror_buffer(m.widen_allowed, m.cap_leaf_meta, s.n_remote, "gx_sender_widen_allow") ||
           !gx_sender_grow_mirror_buffer(m.growth_allowed, m.cap_leaf_meta, s.n_remote, "gx_sender_growth_allow") ||
           !gx_sender_grow_mirror_buffer(m.stale, m.cap_leaf_meta, s.n_remote, "gx_sender_stale") ||
           !gx_sender_grow_mirror_buffer(m.fb_flag, m.cap_leaf_meta, s.n_remote, "gx_sender_fb_flag")) {
            gx_sender_mirror_release();
            return 0;
        }
        m.cap_top = std::max(m.cap_top, s.n_top_walk);
        m.cap_own = std::max(m.cap_own, s.n_own);
        m.cap_leaf = std::max(m.cap_leaf, s.n_leaf_to_own_slot);
        if(!m.recv_borrowed) {m.cap_recv = std::max(m.cap_recv, (int)s.n_recv);}
        m.cap_remote = std::max(m.cap_remote, s.n_remote);
        m.cap_leaf_meta = std::max(m.cap_leaf_meta, s.n_remote);

        auto copy = [&](void *dst, const void *src, size_t bytes) {
            Kokkos::deep_copy(exec,
                Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>((char *)dst, bytes),
                Kokkos::View<const char *, Kokkos::HostSpace, Unmanaged>((const char *)src, bytes));
        };
        if(!static_same) {
            /* Keep h_leaf_off, h_top_parent, h_rem_node alive across the upload catch/fence. */
            std::vector<int> h_leaf_off((size_t)s.n_remote);
            const int node_base = All.TreeNodeIndexBase;
            for(int l = 0; l < s.n_remote; ++l) {
                h_leaf_off[(size_t)l] = (DomainTask[l] == ThisTask) ? -1 : (DomainNodeIndex[l] - node_base);
            }
            std::vector<int> h_top_parent, h_top_child_cnt, h_top_leaves, h_rem_node;
            bool topo_ok = gx_sender_build_top_j_topology(s.top_walk, s.n_top_walk, s.n_remote,
                                                          h_top_parent, h_top_child_cnt, h_top_leaves, h_rem_node);
            const int n_tl = topo_ok ? (int)h_top_leaves.size() : 0;
            if(topo_ok) {
                const size_t topo_grow = ((!m.top_parent || !m.top_child_cnt || s.n_top_walk > m.cap_top_parent) ? 2u * (size_t)s.n_top_walk * sizeof(int) : 0u)
                    + ((!m.top_leaves || n_tl > m.cap_top_leaves) ? (size_t)n_tl * sizeof(int) : 0u)
                    + ((!m.remote_top_node || s.n_remote > m.cap_remote_top) ? (size_t)s.n_remote * sizeof(int) : 0u);
                if((topo_grow > 0 && !gizmo_gpu_let_hbm_fits(topo_grow)) ||
                   !gx_sender_grow_mirror_buffer(m.top_parent, m.cap_top_parent, s.n_top_walk, "gx_sender_top_parent") ||
                   !gx_sender_grow_mirror_buffer(m.top_child_cnt, m.cap_top_parent, s.n_top_walk, "gx_sender_top_child_cnt") ||
                   !gx_sender_grow_mirror_buffer(m.top_leaves, m.cap_top_leaves, n_tl, "gx_sender_top_leaves") ||
                   !gx_sender_grow_mirror_buffer(m.remote_top_node, m.cap_remote_top, s.n_remote, "gx_sender_rem_top_node")) {
                    if(!m.top_parent || !m.top_child_cnt) {m.cap_top_parent = 0;}
                    if(!m.top_leaves) {m.cap_top_leaves = 0;}
                    if(!m.remote_top_node) {m.cap_remote_top = 0;}
                    topo_ok = false;
                } else {
                    m.cap_top_parent = std::max(m.cap_top_parent, s.n_top_walk);
                    m.cap_top_leaves = std::max(m.cap_top_leaves, n_tl);
                    m.cap_remote_top = std::max(m.cap_remote_top, s.n_remote);
                }
            }
            bool upload_submitted = false;
            try {
                upload_submitted = true;
                copy(m.top, s.top_walk, (size_t)s.n_top_walk * sizeof(*m.top));
                copy(m.own, s.own, (size_t)s.n_own * sizeof(*m.own));
                copy(m.leaf_to_slot, s.leaf_to_own_slot, (size_t)s.n_leaf_to_own_slot * sizeof(*m.leaf_to_slot));
                if(!m.recv_borrowed && s.n_recv > 0) {copy(m.recv, s.recv, (size_t)s.n_recv * sizeof(*m.recv));}
                copy(m.leaf_node_off, h_leaf_off.data(), (size_t)s.n_remote * sizeof(int));
                copy(m.widen_allowed, s.widen_allowed, (size_t)s.n_remote * sizeof(float));
                copy(m.growth_allowed, s.growth_allowed, (size_t)s.n_remote * sizeof(float));
                copy(m.stale, s.stale, (size_t)s.n_remote * sizeof(unsigned char));
                if(topo_ok) {
                    copy(m.top_parent, h_top_parent.data(), (size_t)s.n_top_walk * sizeof(int));
                    copy(m.top_child_cnt, h_top_child_cnt.data(), (size_t)s.n_top_walk * sizeof(int));
                    copy(m.top_leaves, h_top_leaves.data(), (size_t)n_tl * sizeof(int));
                    copy(m.remote_top_node, h_rem_node.data(), (size_t)s.n_remote * sizeof(int));
                }
                /* Fence before host vectors leave scope. */
                exec.fence("gx_sender_mirror_static_upload");
                upload_submitted = false;
            } catch(...) {
                if(upload_submitted) {
                    try {exec.fence("gx_sender_mirror_static_err");}
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "gx_sender_mirror_prepare: recovery fence failed while static upload buffer may still be in use",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                throw;
            }
            m.n_top_leaves = topo_ok ? n_tl : 0;
            m.top_topo_ready = topo_ok;
            m.meta_tree_gen = tree_gen;
            m.meta_build_gen = s.build_gen;
            m.stale_uploaded_epoch = s.stale_epoch;
        } else if(!stale_same) {
            bool stale_submitted = false;
            try {
                stale_submitted = true;
                copy(m.stale, s.stale, (size_t)s.n_remote * sizeof(unsigned char));
                exec.fence("gx_sender_mirror_stale_upload");
                stale_submitted = false;
            } catch(...) {
                if(stale_submitted) {
                    try {exec.fence("gx_sender_mirror_stale_err");}
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "gx_sender_mirror_prepare: recovery fence failed while stale upload buffer may still be in use",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                throw;
            }
            m.stale_uploaded_epoch = s.stale_epoch;
        }

        if(gpu_build_sender_remote_leaves(m.remote, m.fb_flag, m.leaf_node_off, m.widen_allowed,
                                          m.growth_allowed, m.stale, s.widen_allowed, s.growth_allowed,
                                          s.stale, s.n_remote, s.type_mask,
                                          s.j_reach_scale, now_drift, &fb_count,
                                          nullptr, nullptr) != 0 ||
           fb_count < 0 || fb_count > SOURCE_REACH_SPLIT_MAX_FALLBACK) {
            return 0;
        }

        top_j_ok = gx_sender_refresh_top_j_ext(m, s.n_top_walk, s.n_remote, exec);

        if(fb_count > 0) {
            constexpr int fanout = SOURCE_REACH_FB_CLUSTER_FANOUT;
            const int need_l1 = (fb_count > fanout) ? (fb_count + fanout - 1) / fanout : 0;
            const int need_l2 = (need_l1 > 0) ? (need_l1 + fanout - 1) / fanout : 0;
            size_t fb_grow_bytes = 0;
            if(fb_count > m.cap_fallback) {fb_grow_bytes += (size_t)fb_count * sizeof(*m.fallback_leaves);}
            if(need_l1 > m.cap_fb_l1) {fb_grow_bytes += (size_t)need_l1 * sizeof(*m.fb_l1);}
            if(need_l2 > m.cap_fb_l2) {fb_grow_bytes += (size_t)need_l2 * sizeof(*m.fb_l2);}
            if(fb_grow_bytes > 0 && !gizmo_gpu_let_hbm_fits(fb_grow_bytes)) {
                return 0;
            }
            if(!gx_sender_grow_mirror_buffer(m.fallback_leaves, m.cap_fallback, fb_count, "gx_sender_fallback")) {
                gx_sender_mirror_release();
                return 0;
            }
            m.cap_fallback = std::max(m.cap_fallback, fb_count);
            const unsigned char *fb_flag = m.fb_flag;
            int *fb_leaves = m.fallback_leaves;
            int scan_total = 0;
            Kokkos::parallel_scan("gx_sender_compact_fb", Policy(exec, 0, s.n_remote),
                KOKKOS_LAMBDA(int leaf, int &pos, bool final) {
                    const int take = fb_flag[leaf] ? 1 : 0;
                    if(final && take) {fb_leaves[pos] = leaf;}
                    pos += take;
                }, scan_total);
            if(gizmo_gpu_check_last_error("gx_sender_compact_fb", s.n_remote) || scan_total != fb_count) {
                return 0;
            }
            if(fb_count > SOURCE_REACH_FB_CLUSTER_FANOUT) {
                n_l1 = need_l1;
                n_l2 = need_l2;
                if(!gx_sender_grow_mirror_buffer(m.fb_l1, m.cap_fb_l1, n_l1, "gx_sender_fb_l1") ||
                   !gx_sender_grow_mirror_buffer(m.fb_l2, m.cap_fb_l2, n_l2, "gx_sender_fb_l2")) {
                    gx_sender_mirror_release();
                    return 0;
                }
                m.cap_fb_l1 = std::max(m.cap_fb_l1, n_l1);
                m.cap_fb_l2 = std::max(m.cap_fb_l2, n_l2);
                const GxSenderRemoteLeaf *remote = m.remote;
                SourceReachFallbackCluster *l1 = m.fb_l1;
                SourceReachFallbackCluster *l2 = m.fb_l2;
                int bad1 = 0, bad2 = 0;
                Kokkos::parallel_reduce("gx_sender_fb_l1", Policy(exec, 0, n_l1),
                    KOKKOS_LAMBDA(int i, int &bad) {
                        const int first = i * fanout;
                        const int cnt = Kokkos::min(fanout, fb_count - first);
                        const auto c = gx_sender_reverse_cover({first, cnt},
                            [&](int k, int d, double &lo, double &hi) {
                                const auto &rp = remote[fb_leaves[k]];
                                const double extent = rp.half_len + rp.node_h;
                                lo = rp.center[d] - extent;
                                hi = rp.center[d] + extent;
                            });
                        l1[i] = c;
                        if(c.half_ext[0] < 0.0) {bad += 1;}
                    }, Kokkos::Sum<int>(bad1));
                if(gizmo_gpu_check_last_error("gx_sender_fb_l1", n_l1) || bad1 > 0) {return 0;}
                Kokkos::parallel_reduce("gx_sender_fb_l2", Policy(exec, 0, n_l2),
                    KOKKOS_LAMBDA(int i, int &bad) {
                        const int first = i * fanout;
                        const int cnt = Kokkos::min(fanout, n_l1 - first);
                        const auto c = gx_sender_reverse_cover({first, cnt},
                            [&](int k, int d, double &lo, double &hi) {
                                const auto &ch = l1[k];
                                lo = ch.half_ext[0] < 0.0 ? -INFINITY : ch.center[d] - ch.half_ext[d];
                                hi = ch.half_ext[0] < 0.0 ? INFINITY : ch.center[d] + ch.half_ext[d];
                            });
                        l2[i] = c;
                        if(c.half_ext[0] < 0.0) {bad += 1;}
                    }, Kokkos::Sum<int>(bad2));
                if(gizmo_gpu_check_last_error("gx_sender_fb_l2", n_l2) || bad2 > 0) {return 0;}
            }
        }
        gx_sender_build_reverse_index(m, s, exec);
        m.reverse_built = true;
    } catch(...) {
        gx_sender_mirror_release();
        return 0;
    }
    m.top_j_ready = top_j_ok;
    m.n_top = s.n_top_walk; m.n_own = s.n_own; m.n_leaf = s.n_leaf_to_own_slot; m.n_recv = (int)s.n_recv;
    m.n_remote = s.n_remote; m.n_fallback = fb_count;
    m.n_fb_l1 = n_l1; m.n_fb_l2 = n_l2;
    m.tree_epoch = tree_gen; m.map_gen = tree_gen; m.build_gen = s.build_gen;
    m.stale_epoch = s.stale_epoch; m.bound_epoch = s.bound_epoch; m.ti_now = s.ti_now;
    m.type_mask = s.type_mask; m.j_reach_scale = s.j_reach_scale;
    return 1;
}

static int gx_sender_alloc_mirror(const SourceReachDeviceSnapshot &s)
{
    if(s.n_recv < 0 || s.n_recv > (int64_t)INT_MAX || s.n_top_walk <= 0 || s.n_own <= 0 || s.n_leaf_to_own_slot <= 0 || s.n_remote <= 0) {
        return 0;
    }
    GxSenderMirror &m = g_gx_sender_ws.mirror;
    const long tree_gen = force_treebuild_generation();
    const bool static_same = m.top && m.tree_epoch == tree_gen && m.map_gen == tree_gen &&
        m.build_gen == s.build_gen && m.n_top == s.n_top_walk && m.n_own == s.n_own &&
        m.n_leaf == s.n_leaf_to_own_slot && m.n_recv == (int)s.n_recv && m.n_remote == s.n_remote;
    /* Invalidate epochs before mutating buffers; only republish after copies & fence succeed. */
    const bool reverse_same = static_same && m.stale_epoch == s.stale_epoch &&
        m.bound_epoch == s.bound_epoch && m.ti_now == s.ti_now &&
        m.type_mask == s.type_mask && m.j_reach_scale == s.j_reach_scale;
    if(reverse_same && m.reverse_built) {return 1;}
    m.tree_epoch = -1;
    m.map_gen = -1;
    if(!reverse_same) {m.reverse_built = false; m.n_reverse_spans = 0; m.top_j_ready = false;}
    if(!static_same) {m.top_topo_ready = false;}
    bool top_j_ok = reverse_same ? m.top_j_ready : false;
    /* Keep host staging vectors alive across catch/gx_sender_mirror_release fence. */
    std::vector<int> h_top_parent, h_top_child_cnt, h_top_leaves, h_rem_node;
    try {
        if(!static_same) {
            if(s.recv_on_device) {
                if(!m.recv_borrowed && m.recv) {
                    Kokkos::fence("gx_sender_release_owned_recv");
                    gx_sender_free_ptr(m.recv);
                }
                m.recv = const_cast<GxSenderReachEntry *>(s.recv);
                m.cap_recv = 0;
                m.recv_borrowed = true;
            } else {
                gx_sender_invalidate_srm_recv();
            }
        }
        if((!static_same &&
            (!gx_sender_grow_mirror_buffer(m.top, m.cap_top, s.n_top_walk, "gx_sender_top") ||
             !gx_sender_grow_mirror_buffer(m.own, m.cap_own, s.n_own, "gx_sender_own") ||
             !gx_sender_grow_mirror_buffer(m.leaf_to_slot, m.cap_leaf, s.n_leaf_to_own_slot, "gx_sender_leaf_slot") ||
             (!m.recv_borrowed && !gx_sender_grow_mirror_buffer(m.recv, m.cap_recv, (int)s.n_recv, "gx_sender_recv")))) ||
           !gx_sender_grow_mirror_buffer(m.remote, m.cap_remote, s.n_remote, "gx_sender_remote") ||
           !gx_sender_grow_mirror_buffer(m.fallback_leaves, m.cap_fallback, s.fallback_count, "gx_sender_fallback") ||
           !gx_sender_grow_mirror_buffer(m.fb_l1, m.cap_fb_l1, s.n_fb_l1, "gx_sender_fb_l1") ||
           !gx_sender_grow_mirror_buffer(m.fb_l2, m.cap_fb_l2, s.n_fb_l2, "gx_sender_fb_l2")) {
            gx_sender_mirror_release();
            return 0;
        }
        m.cap_top = std::max(m.cap_top, s.n_top_walk); m.cap_own = std::max(m.cap_own, s.n_own);
        m.cap_leaf = std::max(m.cap_leaf, s.n_leaf_to_own_slot); if(!m.recv_borrowed) {m.cap_recv = std::max(m.cap_recv, (int)s.n_recv);}
        m.cap_remote = std::max(m.cap_remote, s.n_remote); m.cap_fallback = std::max(m.cap_fallback, s.fallback_count);
        m.cap_fb_l1 = std::max(m.cap_fb_l1, s.n_fb_l1); m.cap_fb_l2 = std::max(m.cap_fb_l2, s.n_fb_l2);
        const Kokkos::DefaultExecutionSpace exec;
        using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        auto copy = [&](void *dst, const void *src, size_t bytes) {
            Kokkos::deep_copy(exec,
                Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>((char *)dst, bytes),
                Kokkos::View<const char *, Kokkos::HostSpace, Unmanaged>((const char *)src, bytes));
        };
        bool topo_ok = m.top_topo_ready;
        if(!static_same) {
            topo_ok = gx_sender_build_top_j_topology(s.top_walk, s.n_top_walk, s.n_remote,
                                                     h_top_parent, h_top_child_cnt, h_top_leaves, h_rem_node);
            const int n_tl = topo_ok ? (int)h_top_leaves.size() : 0;
            if(topo_ok) {
                const size_t topo_grow = ((!m.top_parent || !m.top_child_cnt || s.n_top_walk > m.cap_top_parent) ? 2u * (size_t)s.n_top_walk * sizeof(int) : 0u)
                    + ((!m.top_leaves || n_tl > m.cap_top_leaves) ? (size_t)n_tl * sizeof(int) : 0u)
                    + ((!m.remote_top_node || s.n_remote > m.cap_remote_top) ? (size_t)s.n_remote * sizeof(int) : 0u);
                if((topo_grow > 0 && !gizmo_gpu_let_hbm_fits(topo_grow)) ||
                   !gx_sender_grow_mirror_buffer(m.top_parent, m.cap_top_parent, s.n_top_walk, "gx_sender_top_parent") ||
                   !gx_sender_grow_mirror_buffer(m.top_child_cnt, m.cap_top_parent, s.n_top_walk, "gx_sender_top_child_cnt") ||
                   !gx_sender_grow_mirror_buffer(m.top_leaves, m.cap_top_leaves, n_tl, "gx_sender_top_leaves") ||
                   !gx_sender_grow_mirror_buffer(m.remote_top_node, m.cap_remote_top, s.n_remote, "gx_sender_rem_top_node")) {
                    if(!m.top_parent || !m.top_child_cnt) {m.cap_top_parent = 0;}
                    if(!m.top_leaves) {m.cap_top_leaves = 0;}
                    if(!m.remote_top_node) {m.cap_remote_top = 0;}
                    topo_ok = false;
                } else {
                    m.cap_top_parent = std::max(m.cap_top_parent, s.n_top_walk);
                    m.cap_top_leaves = std::max(m.cap_top_leaves, n_tl);
                    m.cap_remote_top = std::max(m.cap_remote_top, s.n_remote);
                }
            }
            copy(m.top, s.top_walk, (size_t)s.n_top_walk * sizeof(*m.top));
            copy(m.own, s.own, (size_t)s.n_own * sizeof(*m.own));
            copy(m.leaf_to_slot, s.leaf_to_own_slot, (size_t)s.n_leaf_to_own_slot * sizeof(*m.leaf_to_slot));
            if(!m.recv_borrowed && s.n_recv > 0) copy(m.recv, s.recv, (size_t)s.n_recv * sizeof(*m.recv));
            if(topo_ok) {
                copy(m.top_parent, h_top_parent.data(), (size_t)s.n_top_walk * sizeof(int));
                copy(m.top_child_cnt, h_top_child_cnt.data(), (size_t)s.n_top_walk * sizeof(int));
                copy(m.top_leaves, h_top_leaves.data(), (size_t)n_tl * sizeof(int));
                copy(m.remote_top_node, h_rem_node.data(), (size_t)s.n_remote * sizeof(int));
            }
            m.n_top_leaves = topo_ok ? n_tl : 0;
            m.top_topo_ready = topo_ok;
        }
        if(!reverse_same) {
            copy(m.remote, s.remote, (size_t)s.n_remote * sizeof(*m.remote));
            if(s.fallback_count > 0) copy(m.fallback_leaves, s.fallback_leaves, (size_t)s.fallback_count * sizeof(*m.fallback_leaves));
            if(s.n_fb_l1 > 0) copy(m.fb_l1, s.fb_l1, (size_t)s.n_fb_l1 * sizeof(*m.fb_l1));
            if(s.n_fb_l2 > 0) copy(m.fb_l2, s.fb_l2, (size_t)s.n_fb_l2 * sizeof(*m.fb_l2));
            top_j_ok = gx_sender_refresh_top_j_ext(m, s.n_top_walk, s.n_remote, exec);
        }
        if(!m.reverse_built) {
            gx_sender_build_reverse_index(m, s, exec);
            m.reverse_built = true;
        }
        exec.fence("gx_sender_mirror_upload");
    } catch(...) {
        gx_sender_mirror_release();
        return 0;
    }
    m.top_j_ready = top_j_ok;
    m.n_top = s.n_top_walk; m.n_own = s.n_own; m.n_leaf = s.n_leaf_to_own_slot; m.n_recv = (int)s.n_recv;
    m.n_remote = s.n_remote; m.n_fallback = s.fallback_count;
    m.n_fb_l1 = s.n_fb_l1; m.n_fb_l2 = s.n_fb_l2;
    m.tree_epoch = tree_gen; m.map_gen = tree_gen; m.build_gen = s.build_gen;
    m.stale_epoch = s.stale_epoch; m.bound_epoch = s.bound_epoch; m.ti_now = s.ti_now;
    m.type_mask = s.type_mask; m.j_reach_scale = s.j_reach_scale;
    return 1;
}

static bool gx_sender_reserve_queries(int n_queries)
{
    if(g_gx_sender_ws.cap_queries < n_queries) {
        // Previous users have finished before this workspace is borrowed again.
        gx_sender_free_ptr(g_gx_sender_ws.queries_d); g_gx_sender_ws.queries_d = nullptr;
        gx_sender_free_ptr(g_gx_sender_ws.env_count_d); g_gx_sender_ws.env_count_d = nullptr;
        gx_sender_free_ptr(g_gx_sender_ws.fallback_d); g_gx_sender_ws.fallback_d = nullptr;
        gx_sender_free_ptr(g_gx_sender_ws.status_d); g_gx_sender_ws.status_d = nullptr;
        gx_sender_free_ptr(g_gx_sender_ws.retry_rows_d); g_gx_sender_ws.retry_rows_d = nullptr;
        g_gx_sender_ws.cap_queries = 0;
        g_gx_sender_ws.queries_d = (gx_query_t*)gizmo_gpu_alloc_device((size_t)n_queries * sizeof(gx_query_t), "gx_sender_queries");
        g_gx_sender_ws.env_count_d = (int*)gizmo_gpu_alloc_device((size_t)n_queries * sizeof(int), "gx_sender_env_counts");
        g_gx_sender_ws.fallback_d = (unsigned char*)gizmo_gpu_alloc_device((size_t)n_queries, "gx_sender_fallback_flags");
        g_gx_sender_ws.status_d = (int*)gizmo_gpu_alloc_device(GX_SENDER_STATUS_WORDS * sizeof(int), "gx_sender_status");
        g_gx_sender_ws.retry_rows_d = (int *)gizmo_gpu_alloc_device((size_t)n_queries * sizeof(int), "gx_sender_retry_rows");
        if(!g_gx_sender_ws.queries_d || !g_gx_sender_ws.env_count_d || !g_gx_sender_ws.fallback_d ||
           !g_gx_sender_ws.status_d || !g_gx_sender_ws.retry_rows_d) {
            return false;
        }
        g_gx_sender_ws.cap_queries = n_queries;
    }
    return true;
}

const gx_query_t *gx_sender_build_active_queries(const int *active, int n_active, double safety, int *n_queries,
                                                bool all_gas, int reserve_for)
{
    *n_queries = 0;
    const bool discrete_hbm = !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent()
        && gizmo_particle_storage_device_reads_in_place();
    const int min_q = discrete_hbm ? 1 : GX_SENDER_MIN_QUERIES;
    const int reserve_count = std::max(n_active, reserve_for);
    if((!active && !all_gas) || n_active < min_q
       || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host() || (size_t)reserve_count > GX_SENDER_QUERY_BYTES_LIMIT / sizeof(gx_query_t)
       || !gx_sender_reserve_queries(reserve_count)) {return nullptr;}

    GIZMO_GPU_ENSURE_ALL_FRESH();
    const auto *particles = P;
    const int num_local = NumPart;
    auto *queries = g_gx_sender_ws.queries_d;
    const Kokkos::DefaultExecutionSpace exec;
    uint64_t result = 0;
    try {
        Kokkos::parallel_scan("gx_sender_active_queries", Kokkos::RangePolicy<>(exec, 0, n_active),
            KOKKOS_LAMBDA(int k, uint64_t &out, bool final) {
                const int i = all_gas ? k : active[k];
                if(i < 0 || i >= num_local || particles[i].Type != 0) {return;}
                volatile int eligible = all_gas ? !(particles[i].Mass <= 0) : particles[i].Mass > 0;
                if(!eligible) {return;}
                const auto &p = particles[i];
                gx_query_t q{};
                for(int d = 0; d < 3; d++) {q.pos[d] = (double)p.Pos[d];}
                q.h = (double)p.KernelRadius * safety;
                if(all_gas) {q.type = -1;}
                const bool bad = gx_sender_nonfinite(q.h) || gx_sender_nonfinite(q.pos[0])
                    || gx_sender_nonfinite(q.pos[1]) || gx_sender_nonfinite(q.pos[2]);
                if(final) {queries[(uint32_t)out] = q;}
                out += 1ULL + (bad ? (1ULL << 32) : 0ULL);
            }, result);
    } catch(...) {
        exec.fence("gx_sender_active_queries_recover");
        return nullptr;
    }
    // Nonfinite rows go through the existing host report and collective stop.
    const int count = (int)(uint32_t)result;
    if(gizmo_gpu_check_last_error("gx_sender_active_queries", n_active) || (result >> 32)
        || count < min_q) {return nullptr;}
    *n_queries = count;
    return queries;
}

const gx_query_t *gx_sender_build_ordered_queries(const int *device_ids, const double *raw_radii,
                                                  int count, double safety, uint64_t layout_generation,
                                                  int reserve_for)
{
    using namespace particle_arena;
    const int capacity = std::max(count, reserve_for);
    if(!device_ids || !raw_radii || count <= 0 || !std::isfinite(safety)
       || gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_device_reads_in_place()
       || layout_generation != layout_stamp().generation || gizmo_controlled_stop_local_reason()
       || (size_t)capacity > GX_SENDER_QUERY_BYTES_LIMIT / sizeof(gx_query_t)
       || !gx_sender_reserve_queries(capacity)) {return nullptr;}

    auto phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN), 0, "gx_sender_ordered_queries");
    const auto *particles = phase.p;
    const int num_local = ghost_get_num_local();
    const integertime now = All.Ti_Current;
    auto *queries = g_gx_sender_ws.queries_d;
    const Kokkos::DefaultExecutionSpace exec;
    int invalid = 0;
    try {
        Kokkos::parallel_reduce("gx_sender_ordered_queries", Kokkos::RangePolicy<>(exec, 0, count),
            KOKKOS_LAMBDA(int row, int &bad) {
                const int id = device_ids[row];
                if(id < 0 || id >= num_local || particles[id].Ti_current != now) {++bad; return;}
                gx_query_t q{};
                for(int axis = 0; axis < 3; ++axis) {q.pos[axis] = (double)particles[id].Pos[axis];}
                q.h = raw_radii[row] * safety;
                q.type = -1;  // Same schema as the caller-explicit host queries.
                if(gx_sender_nonfinite(q.h) || gx_sender_nonfinite(q.pos[0])
                   || gx_sender_nonfinite(q.pos[1]) || gx_sender_nonfinite(q.pos[2])) {++bad; return;}
                queries[row] = q;
            }, invalid);
    } catch(...) {
        try {exec.fence("gx_sender_ordered_queries_recover");}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "ordered ghost query recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        invalid = 1;
    }
    const int device_error = gizmo_gpu_check_last_error("gx_sender_ordered_queries", count);
    device_end(phase);
    if(invalid || device_error || gizmo_controlled_stop_local_reason()) {return nullptr;}
    return queries;
}

bool gx_sender_ordered_queries_current(const gx_query_t *device_queries, int count)
{
    return device_queries && device_queries == g_gx_sender_ws.queries_d
        && count > 0 && count <= g_gx_sender_ws.cap_queries;
}

static bool gx_sender_prepare_routing(const GxDeviceTreeView &tree, int count)
{
    auto &ws = g_gx_sender_ws;
    const long generation = force_treebuild_generation();
    const uint64_t epoch = mode_b_tree_bound_epoch();
    const integertime now = All.Ti_Current;
    if(ws.routing && ws.routing_generation == generation && ws.routing_bound_epoch == epoch &&
       ws.routing_time == now && ws.routing_base == tree.node_base && ws.routing_top_count == count &&
       ws.routing_foreign_base == tree.foreign_base && ws.routing_pseudo_start == tree.pseudo_start) {return true;}
    ws.routing_generation = -1;
    const size_t bytes = (size_t)count * sizeof(GxSenderRoutingNode);
    if(count > ws.routing_cap) {
        if(!gizmo_device_has_room(bytes, 0.5)) {return false;}
        gx_sender_free_ptr(ws.routing);
        ws.routing = static_cast<GxSenderRoutingNode *>(gizmo_gpu_alloc_device(bytes, "gx_sender_routing"));
        ws.routing_cap = ws.routing ? count : 0;
    }
    if(!ws.routing || gpu_build_sender_routing_nodes(ws.routing, count)) {return false;}
    ws.routing_generation = generation;
    ws.routing_bound_epoch = epoch;
    ws.routing_time = now;
    ws.routing_base = tree.node_base;
    ws.routing_top_count = count;
    ws.routing_foreign_base = tree.foreign_base;
    ws.routing_pseudo_start = tree.pseudo_start;
    return true;
}

int gx_device_sender_walk(const struct gx_query_t *h_queries, int n_queries,
                          unsigned int supply_mask, int search_mode,
                          mode_b_radius_policy_t radius_policy,
                          double j_radius_scale, double safety_factor,
                          struct gx_walk_export_device_result *out, bool queries_device,
                          struct gx_export_envelope_t *send_window, size_t window_records,
                          bool allow_flat_sym)
{
    if(out) *out = gx_walk_export_device_result{};
    const bool discrete_hbm_sym = !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent()
        && gizmo_particle_storage_device_reads_in_place() && search_mode == MODE_B_SEARCH_SYMMETRIC;
    const int min_sender_q = discrete_hbm_sym ? 1 : GX_SENDER_MIN_QUERIES;
    if(!out || !h_queries || n_queries < min_sender_q || gizmo_gpu_default_space_is_host() ||
       !gizmo_particle_storage_device_reads_in_place() || All.TreeNodeIndexBase <= 0 || Numnodestree <= 0 ||
       (search_mode != MODE_B_SEARCH_ONEWAY && search_mode != MODE_B_SEARCH_SYMMETRIC)) return GX_SENDER_DECLINED;
    auto decline = [out](int reason) {
        out->decline_reason = reason;
        return GX_SENDER_DECLINED;
    };
    if(NTopnodes <= 0 || (!discrete_hbm_sym && (long long)n_queries * 16 < NTopnodes)) {return decline(GX_SENDER_TREE_VIEW);}
    try {GIZMO_GPU_ENSURE_ALL_FRESH();} catch(...) {return decline(GX_SENDER_SETUP);}
    const double jscale = j_radius_scale * safety_factor;
    if(allow_flat_sym && search_mode == MODE_B_SEARCH_SYMMETRIC) {
        (void)radius_policy;
        const int flat_rc = gx_device_sender_walk_flat_sym(h_queries, n_queries, supply_mask, jscale,
                                                           out, queries_device, send_window, window_records);
        if(flat_rc != GX_SENDER_DECLINED || !source_reach_map_is_valid_for_gpu_sender(supply_mask, jscale)) {
            return flat_rc;
        }
        /* Flat path declined while SRM is valid: fall through to SRM device walk instead of host. */
        *out = gx_walk_export_device_result{};
    }
    if(source_reach_map_is_active() && NTopleaves > GX_SENDER_COMPACT_TOPLEAVES_MAX && g_gx_sender_ws.flat.remote_d) {
        Kokkos::fence("gx_flat_release_for_srm");
        gx_sender_flat_release();
    }
    GxDeviceTreeView tree{};
    if(gx_device_tree_view_build_impl(&tree, ghost_get_num_local(), "gx_device_sender_walk", false) != 0) {
        return decline(GX_SENDER_TREE_VIEW);
    }
    SourceReachDeviceSnapshot snap{};
    if(search_mode == MODE_B_SEARCH_SYMMETRIC) {
        bool raw_ok = false;
        double now_drift = 0.0;
        if(source_reach_map_get_device_raw_snapshot(&snap, supply_mask, jscale, &now_drift)) {
            raw_ok = (gx_sender_alloc_mirror_gpu(snap, now_drift) != 0);
        }
        if(!raw_ok) {
            if(!source_reach_map_get_device_snapshot(&snap, supply_mask, jscale)) return decline(GX_SENDER_REACH);
            if(!gx_sender_alloc_mirror(snap)) return decline(GX_SENDER_REACH_UPLOAD);
        }
    }
    GxTopLeafMapView leafmap;
    try {
        if(gx_top_leaf_map_acquire(&tree, &leafmap) != GX_TOP_LEAF_MAP_OK || leafmap.span != NTopnodes) {
            return decline(GX_SENDER_TREE_VIEW);
        }
        if(!gx_sender_prepare_routing(tree, leafmap.span)) {return decline(GX_SENDER_TREE_TIME);}
    } catch(...) {
        try {Kokkos::fence("gx_sender_routing_recover");} catch(...) {}
        return decline(GX_SENDER_SETUP);
    }
    using Exec = Kokkos::DefaultExecutionSpace;
    if(!gx_sender_ensure_peer_and_query_ws(h_queries, n_queries, queries_device, /*parallel_stage=*/true)) {
        return decline(GX_SENDER_SETUP);
    }
    const size_t query_bytes = (size_t)n_queries * sizeof(gx_query_t);
    const size_t query_pin_limit = GX_SENDER_QUERY_BYTES_LIMIT;
    if(!g_gx_sender_ws.retry_leaves_d || !g_gx_sender_ws.retry_pairs_d || g_gx_sender_ws.retry_rows_cap <= 0) {
        if(g_gx_sender_ws.retry_leaves_d || g_gx_sender_ws.retry_pairs_d) {
            Kokkos::fence("gx_sender_retry_reset");
            gx_sender_free_ptr(g_gx_sender_ws.retry_leaves_d);
            gx_sender_free_ptr(g_gx_sender_ws.retry_pairs_d);
            g_gx_sender_ws.retry_leaves_d = nullptr;
            g_gx_sender_ws.retry_pairs_d = nullptr;
            g_gx_sender_ws.retry_rows_cap = 0;
        }
        const int try_rows[2] = {GX_SENDER_RETRY_ROWS_MAX, GX_SENDER_RETRY_ROWS};
        for(int ti = 0; ti < 2; ++ti) {
            const int r_rows = try_rows[ti];
            const size_t rl_b = (size_t)r_rows * GX_SENDER_RETRY_CAP * sizeof(int);
            const size_t rp_b = (size_t)r_rows * GX_SENDER_RETRY_CAP * sizeof(GxSenderLeafPair);
            if(!gizmo_device_has_room(rl_b + rp_b, 0.5)) {continue;}
            int *rl = (int *)gizmo_gpu_alloc_device(rl_b, "gx_sender_retry_leaves");
            if(!rl) {continue;}
            GxSenderLeafPair *rp = (GxSenderLeafPair *)gizmo_gpu_alloc_device(rp_b, "gx_sender_retry_pairs");
            if(!rp) {gx_sender_free_ptr(rl); continue;}
            g_gx_sender_ws.retry_leaves_d = rl;
            g_gx_sender_ws.retry_pairs_d = rp;
            g_gx_sender_ws.retry_rows_cap = r_rows;
            break;
        }
    }
    int *retry_leaves = g_gx_sender_ws.retry_leaves_d;
    GxSenderLeafPair *retry_pairs = g_gx_sender_ws.retry_pairs_d;
    int *retry_rows = g_gx_sender_ws.retry_rows_d;
    const int retry_workers = g_gx_sender_ws.retry_rows_cap;
    const bool can_retry = retry_leaves && retry_pairs && retry_workers > 0;
    const int team_size = 64;
    const int n_teams = 1 + (n_queries - 1) / team_size;
    const size_t leaves_bytes = ((size_t)team_size * GX_SENDER_LANE_CAP * sizeof(int) + 15u) & ~(size_t)15u;
    const size_t pairs_bytes = (size_t)team_size * GX_SENDER_LANE_CAP * sizeof(GxSenderLeafPair);
    const size_t scratch_bytes = leaves_bytes + pairs_bytes;
    const GxSenderMirror mirror = g_gx_sender_ws.mirror;
    const GxSenderRoutingNode *routing = g_gx_sender_ws.routing;
    const int node_base = tree.node_base;
    const GxTopLeafMapView lm = leafmap;
    const int self = ThisTask, ntask = NTask;
    gx_query_t *qd = g_gx_sender_ws.queries_d;
    int *ecd = g_gx_sender_ws.env_count_d;
    unsigned char *fbd = g_gx_sender_ws.fallback_d;
    int *statusd = g_gx_sender_ws.status_d;
    int64_t *peer_counts_d = g_gx_sender_ws.peer_counts_d;
    int64_t *peer_offsets_d = g_gx_sender_ws.peer_offsets_d;
    int64_t *peer_cursor_d = g_gx_sender_ws.peer_cursor_d;
    int *send_counts_d = g_gx_sender_ws.send_counts_d;
    int *send_displs_d = g_gx_sender_ws.send_displs_d;
    GxSenderCapture capture{};
    // Three words per node is the worst case (one node per peer run).
    // Bound the reservation counter even if every row races past overflow.
    constexpr int capture_words = GX_SENDER_CAPTURE_BYTES / sizeof(int);
    if(send_window && ntask <= GX_SENDER_CAPTURE_PEER_LIMIT && n_queries < capture_words
       && n_queries <= INT_MAX / (3 * GX_SENDER_RETRY_CAP)) {
        if(!g_gx_sender_ws.capture_d && gizmo_device_has_room(GX_SENDER_CAPTURE_BYTES, 0.5)) {
            g_gx_sender_ws.capture_d = (int *)gizmo_gpu_alloc_device(GX_SENDER_CAPTURE_BYTES, "gx_sender_capture");
        }
        if(g_gx_sender_ws.capture_d) {
            capture = {g_gx_sender_ws.capture_d, g_gx_sender_ws.capture_d + n_queries, capture_words - n_queries};
        }
    }
    Exec exec;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    Kokkos::View<gx_query_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unm> qdv(qd, (size_t)n_queries);
    auto policy = Kokkos::TeamPolicy<Exec>(exec, n_teams, team_size).set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));
    try {
        if(!queries_device && g_gx_sender_ws.queries_pin && query_bytes <= query_pin_limit
           && g_gx_sender_ws.queries_pin_cap >= n_queries) {
            Kokkos::View<const gx_query_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm> qhv(
                g_gx_sender_ws.queries_pin, (size_t)n_queries);
            Kokkos::deep_copy(exec, qdv, qhv);
        }
        Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(statusd, GX_SENDER_STATUS_WORDS), 0);
        Kokkos::deep_copy(exec, Kokkos::View<int64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(peer_counts_d, (size_t)ntask), (int64_t)0);
        Kokkos::parallel_for("gx_sender_count", policy, KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
            char *base = (char *)team.team_scratch(0).get_shmem(scratch_bytes);
            const int lane = team.team_rank();
            const int qi = team.league_rank() * team_size + lane;
            if(qi >= n_queries) {return;}
            int *leaves = (int *)base + lane * GX_SENDER_LANE_CAP;
            GxSenderLeafPair *pairs = (GxSenderLeafPair *)(base + leaves_bytes) + lane * GX_SENDER_LANE_CAP;
            int nl = 0, np = 0, fb = 0, an = 0, fb3_r = -1;
            bool indexed = false;
            gx_sender_walk_one(qd[qi], routing, node_base, lm, mirror, supply_mask, search_mode,
                               leaves, &nl, pairs, &np, self, ntask, GX_SENDER_LANE_CAP, &fb, &an, &indexed, &fb3_r,
                               /*skip_noslot_fast=*/can_retry);
            ecd[qi] = 0;
            fbd[qi] = 0;
            if(an) {
                Kokkos::atomic_store(statusd, an);
            } else if(fb == 2 && can_retry) {
                retry_rows[Kokkos::atomic_fetch_add(statusd + 2, 1)] = qi;
            } else if(fb) {
                fbd[qi] = 1;
                Kokkos::atomic_inc(statusd + 1);
                if(fb == 3) {
                    Kokkos::atomic_inc(statusd + GX_SENDER_REACH_REJECTIONS);
                    if(fb3_r >= 0 && fb3_r < 4) {Kokkos::atomic_inc(statusd + GX_SENDER_FB3_REASON_BASE + fb3_r);}
                }
            } else {
                if(indexed) {Kokkos::atomic_inc(statusd + GX_SENDER_INDEXED_ROWS);}
                ecd[qi] = np;
                gx_sender_group_pairs(qd[qi], pairs, np, peer_counts_d, nullptr, capture, qi, statusd);
            }
        });

        // Each worker reuses one bounded global row. The device queue holds
        // rows that hit the fast leaf-capacity limit or out-of-leaf noslot rows routed straight to retry.
        auto retry_rows_pass = [&](gx_export_envelope_t *envelopes, int64_t *peer_slots) {
            if(!can_retry) {return;}
            const GxSenderCapture retry_capture = envelopes ? GxSenderCapture{} : capture;
            Kokkos::parallel_for(envelopes ? "gx_sender_retry_emit" : "gx_sender_retry_count",
                Kokkos::RangePolicy<Exec>(exec, 0, retry_workers), KOKKOS_LAMBDA(const int worker) {
                    int *leaves = retry_leaves + (size_t)worker * GX_SENDER_RETRY_CAP;
                    auto *pairs = retry_pairs + (size_t)worker * GX_SENDER_RETRY_CAP;
                    for(int64_t r = worker; r < statusd[2]; r += retry_workers) {
                        const int qi = retry_rows[r];
                        if(envelopes && fbd[qi]) {continue;}
                        int nl = 0, np = 0, fb = 0, an = 0;
                        bool indexed = false;
                        gx_sender_walk_one(qd[qi], routing, node_base, lm, mirror, supply_mask, search_mode,
                                           leaves, &nl, pairs, &np, self, ntask, GX_SENDER_RETRY_CAP, &fb, &an, &indexed);
                        if(an || (envelopes && fb)) {
                            Kokkos::atomic_store(statusd, GX_WALK_ANOMALY_MALFORMED_TREE);
                        } else if(fb) {
                            fbd[qi] = 1;
                            Kokkos::atomic_inc(statusd + 1);
                        } else {
                            if(indexed && !envelopes) {Kokkos::atomic_inc(statusd + GX_SENDER_INDEXED_ROWS);}
                            gx_sender_group_pairs(qd[qi], pairs, np, peer_slots, envelopes, retry_capture, qi, statusd);
                            // Negative counts identify retry rows to the ordinary emitter.
                            if(retry_capture.words) {ecd[qi] = -np;}
                        }
                    }
                });
        };
        retry_rows_pass(nullptr, peer_counts_d);
        int64_t total_env = 0;
        bool capture_overflow = false;
        bool emit_to_window = false;
        const bool fast_srm_single_fence = (send_window != nullptr && window_records > 0 &&
                                            capture.words != nullptr && g_gx_sender_ws.total_env_pin != nullptr);
        if(fast_srm_single_fence) {
            const int64_t win_cap = (window_records > (size_t)INT_MAX) ? (int64_t)INT_MAX : (int64_t)window_records;
            constexpr bool pin_dev_ok = Kokkos::SpaceAccessibility<Exec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
            const bool use_fused_srm_scan = !gizmo_gpu_default_space_is_host() && ntask <= 1024;
            if(use_fused_srm_scan) {
                using ScratchI64 = Kokkos::View<int64_t *, typename Exec::scratch_memory_space, Unm>;
                constexpr int kScanTeam = 256;
                int64_t *const total_env_pin_v = g_gx_sender_ws.total_env_pin;
                int *const status_pin_v = g_gx_sender_ws.status_pin;
                int *const sc_pin_v = g_gx_sender_ws.send_counts_pin;
                int *const sd_pin_v = g_gx_sender_ws.send_displs_pin;
                Kokkos::TeamPolicy<Exec> spol(exec, 1, kScanTeam, 1);
                spol.set_scratch_size(0, Kokkos::PerTeam(ScratchI64::shmem_size(kScanTeam)));
                Kokkos::parallel_for("gx_sender_peer_scan_fused", spol,
                    KOKKOS_LAMBDA(const typename Kokkos::TeamPolicy<Exec>::member_type &team) {
                        const int tid = team.team_rank();
                        const int tsize = team.team_size();
                        ScratchI64 s_blk(team.team_scratch(0), tsize);
                        const int chunk = (ntask + tsize - 1) / tsize;
                        const int lo = (tid * chunk < ntask) ? (tid * chunk) : ntask;
                        const int hi = (lo + chunk < ntask) ? (lo + chunk) : ntask;
                        int64_t my_sum = 0;
                        for(int i = lo; i < hi; ++i) {my_sum += peer_counts_d[i];}
                        s_blk(tid) = my_sum;
                        team.team_barrier();
                        int64_t grand = 0;
                        Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, tsize),
                            [&](const int i, int64_t &upd, const bool final) {
                                const int64_t v = s_blk(i);
                                if(final) {s_blk(i) = upd;}
                                upd += v;
                            }, grand);
                        team.team_barrier();
                        int64_t cur = s_blk(tid);
                        for(int i = lo; i < hi; ++i) {
                            const int64_t cnt = peer_counts_d[i];
                            peer_offsets_d[i] = cur;
                            peer_cursor_d[i] = cur;
                            send_counts_d[i] = (int)cnt;
                            send_displs_d[i] = (int)cur;
                            if constexpr (pin_dev_ok) {
                                sc_pin_v[i] = (int)cnt;
                                sd_pin_v[i] = (int)cur;
                            }
                            cur += cnt;
                        }
                        if(tid == 0) {
                            peer_offsets_d[ntask] = grand;
                            if constexpr (pin_dev_ok) {*total_env_pin_v = grand;}
                        }
                        if constexpr (pin_dev_ok) {
                            /* All writers of statusd finished before this scan; gx_sender_scatter is read-only on statusd. */
                            if(tid < GX_SENDER_STATUS_WORDS) {status_pin_v[tid] = statusd[tid];}
                        }
                    });
            } else {
                Kokkos::parallel_scan("gx_sender_peer_scan", Kokkos::RangePolicy<Exec>(exec, 0, ntask + 1),
                    KOKKOS_LAMBDA(const int i, int64_t &u, const bool final) {
                        if(final) {peer_offsets_d[i] = u;}
                        if(i < ntask) {u += peer_counts_d[i];}
                    });
                Kokkos::parallel_for("gx_sender_peer_cursor", Kokkos::RangePolicy<Exec>(exec, 0, ntask),
                    KOKKOS_LAMBDA(const int i) {
                        peer_cursor_d[i] = peer_offsets_d[i];
                        send_counts_d[i] = (int)peer_counts_d[i];
                        send_displs_d[i] = (int)peer_offsets_d[i];
                    });
            }
            gx_export_envelope_t *envd = send_window;
            Kokkos::parallel_for("gx_sender_scatter", Kokkos::RangePolicy<Exec>(exec, 0, n_queries),
                KOKKOS_LAMBDA(const int qi) {
                    const int64_t tot = peer_offsets_d[ntask];
                    if(tot <= 0 || tot > win_cap || statusd[0] != 0 || statusd[GX_SENDER_CAPTURE_OVERFLOW] != 0) {return;}
                    int remaining = ecd[qi] < 0 ? -ecd[qi] : ecd[qi];
                    if(remaining == 0) {return;}
                    const int *saved = capture.words + capture.row_offsets[qi];
                    const auto &q = qd[qi];
                    while(remaining > 0) {
                        const int header = *saved++;
                        const int peer = header & (GX_SENDER_CAPTURE_PEER_LIMIT - 1);
                        const int count = header >> 16;
                        int64_t dst = peer_offsets_d[peer] + *saved++;
                        for(int first = 0; first < count; first += NODELISTLENGTH) {
                            auto &e = envd[dst++];
                            gx_sender_init_envelope(e, q, Kokkos::min(NODELISTLENGTH, count - first));
                            for(int j = 0; j < e.n_nodes; j++) {e.nodes[j] = *saved++;}
                        }
                        remaining -= count;
                    }
                });
            if(!use_fused_srm_scan || !pin_dev_ok) {
                Kokkos::deep_copy(exec, Kokkos::View<int64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.total_env_pin, 1),
                                  Kokkos::View<const int64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(peer_offsets_d + ntask, 1));
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.status_pin, GX_SENDER_STATUS_WORDS),
                                  Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(statusd, GX_SENDER_STATUS_WORDS));
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_counts_pin, (size_t)ntask),
                                  Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(send_counts_d, (size_t)ntask));
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_displs_pin, (size_t)ntask),
                                  Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(send_displs_d, (size_t)ntask));
            }
            exec.fence("gx_sender_finish");
            if(gizmo_gpu_check_last_error("gx_sender_emit", n_queries) != 0) {return decline(GX_SENDER_SETUP);}
            if(g_gx_sender_ws.status_pin[0]) {out->anomaly = g_gx_sender_ws.status_pin[0]; return GX_SENDER_FAILED;}
            total_env = *g_gx_sender_ws.total_env_pin;
            capture_overflow = (g_gx_sender_ws.status_pin[GX_SENDER_CAPTURE_OVERFLOW] != 0);
            if(total_env < 0 || total_env > (int64_t)INT_MAX) {return decline(GX_SENDER_SETUP);}
            emit_to_window = (total_env > 0 && (uint64_t)total_env <= window_records);
            if(total_env > 0 && (capture_overflow || !emit_to_window)) {
                /* Guarded scatter above was a clean no-op; run fallback emit pass. */
                if(!emit_to_window) {
                    if(g_gx_sender_ws.cap_envelopes < total_env) {
                        gx_sender_free_ptr(g_gx_sender_ws.envelopes_d); g_gx_sender_ws.envelopes_d = nullptr;
                        gizmo_gpu_free_pinned_host(g_gx_sender_ws.envelopes_pin);
                        g_gx_sender_ws.envelopes_pin = nullptr;
                        g_gx_sender_ws.envelopes_pin_cap = 0;
                        g_gx_sender_ws.envelopes_d = (gx_export_envelope_t*)gizmo_gpu_alloc_device(
                            (size_t)total_env * sizeof(gx_export_envelope_t), "gx_sender_envelopes");
                        g_gx_sender_ws.cap_envelopes = g_gx_sender_ws.envelopes_d ? total_env : 0;
                        if(!g_gx_sender_ws.envelopes_d) {return decline(GX_SENDER_SETUP);}
                        const size_t env_bytes = (size_t)total_env * sizeof(gx_export_envelope_t);
                        if(env_bytes <= 128u * 1024u * 1024u) {
                            g_gx_sender_ws.envelopes_pin = (gx_export_envelope_t*)gizmo_gpu_alloc_pinned_host(
                                (size_t)total_env * sizeof(gx_export_envelope_t), "gx_sender_envelopes_pin");
                            if(g_gx_sender_ws.envelopes_pin)
                                g_gx_sender_ws.envelopes_pin_cap = total_env;
                            else {
                                gizmo_gpu_free_pinned_host(g_gx_sender_ws.envelopes_pin);
                                g_gx_sender_ws.envelopes_pin = nullptr;
                            }
                        }
                    }
                }
                gx_export_envelope_t *fb_envd = emit_to_window ? send_window : g_gx_sender_ws.envelopes_d;
                Kokkos::parallel_for("gx_sender_emit", policy, KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                    char *base = (char *)team.team_scratch(0).get_shmem(scratch_bytes);
                    const int lane = team.team_rank();
                    const int qi = team.league_rank() * team_size + lane;
                    if(qi >= n_queries || ecd[qi] <= 0) {return;}
                    int *leaves = (int *)base + lane * GX_SENDER_LANE_CAP;
                    GxSenderLeafPair *pairs = (GxSenderLeafPair *)(base + leaves_bytes) + lane * GX_SENDER_LANE_CAP;
                    int nl = 0, np = 0, fb = 0, an = 0;
                    gx_sender_walk_one(qd[qi], routing, node_base, lm, mirror, supply_mask, search_mode,
                                       leaves, &nl, pairs, &np, self, ntask, GX_SENDER_LANE_CAP, &fb, &an);
                    if(fb || an || np != ecd[qi]) {
                        Kokkos::atomic_store(statusd, GX_WALK_ANOMALY_MALFORMED_TREE);
                    } else {
                        gx_sender_group_pairs(qd[qi], pairs, np, peer_cursor_d, fb_envd, GxSenderCapture{}, qi, statusd);
                    }
                });
                retry_rows_pass(fb_envd, peer_cursor_d);
                if(!emit_to_window && g_gx_sender_ws.envelopes_pin_cap >= total_env) {
                    Kokkos::deep_copy(exec, Kokkos::View<gx_export_envelope_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(
                                          g_gx_sender_ws.envelopes_pin, (size_t)total_env),
                                      Kokkos::View<const gx_export_envelope_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(
                                          fb_envd, (size_t)total_env));
                }
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.status_pin, GX_SENDER_HOST_STATUS_WORDS),
                                  Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(statusd, GX_SENDER_HOST_STATUS_WORDS));
                exec.fence("gx_sender_emit_fallback_done");
                if(gizmo_gpu_check_last_error("gx_sender_emit_fb", (int)total_env) != 0) {return decline(GX_SENDER_SETUP);}
            }
        } else {
            int64_t total_env64 = 0;
            Kokkos::parallel_scan("gx_sender_peer_scan", Kokkos::RangePolicy<Exec>(exec, 0, ntask + 1),
                KOKKOS_LAMBDA(const int i, int64_t &u, const bool final) {
                    if(final) peer_offsets_d[i] = u;
                    if(i < ntask) u += peer_counts_d[i];
                    else if(capture.words && statusd[GX_SENDER_CAPTURE_OVERFLOW]) u += GX_SENDER_SCAN_OVERFLOW;
                }, total_env64);
            capture_overflow = total_env64 >= GX_SENDER_SCAN_OVERFLOW;
            if(capture_overflow) {total_env64 -= GX_SENDER_SCAN_OVERFLOW;}
            if(gizmo_gpu_check_last_error("gx_sender_count_scan", n_queries) != 0) {
                exec.fence("gx_sender_err");
                return decline(GX_SENDER_SETUP);
            }
            if(total_env64 < 0 || total_env64 > (int64_t)INT_MAX) {
                exec.fence("gx_sender_err");
                return decline(GX_SENDER_SETUP);
            }
            total_env = total_env64;
            emit_to_window = send_window && total_env > 0 && (uint64_t)total_env <= window_records;
            if(total_env > 0 && !emit_to_window) {
                if(g_gx_sender_ws.cap_envelopes < total_env) {
                    gx_sender_free_ptr(g_gx_sender_ws.envelopes_d); g_gx_sender_ws.envelopes_d = nullptr;
                    gizmo_gpu_free_pinned_host(g_gx_sender_ws.envelopes_pin);
                    g_gx_sender_ws.envelopes_pin = nullptr;
                    g_gx_sender_ws.envelopes_pin_cap = 0;
                    g_gx_sender_ws.envelopes_d = (gx_export_envelope_t*)gizmo_gpu_alloc_device(
                        (size_t)total_env * sizeof(gx_export_envelope_t), "gx_sender_envelopes");
                    g_gx_sender_ws.cap_envelopes = g_gx_sender_ws.envelopes_d ? total_env : 0;
                    if(!g_gx_sender_ws.envelopes_d) {return decline(GX_SENDER_SETUP);}
                    const size_t env_bytes = (size_t)total_env * sizeof(gx_export_envelope_t);
                    if(env_bytes <= 128u * 1024u * 1024u) {
                        g_gx_sender_ws.envelopes_pin = (gx_export_envelope_t*)gizmo_gpu_alloc_pinned_host(
                            (size_t)total_env * sizeof(gx_export_envelope_t), "gx_sender_envelopes_pin");
                        if(g_gx_sender_ws.envelopes_pin)
                            g_gx_sender_ws.envelopes_pin_cap = total_env;
                        else {
                            gizmo_gpu_free_pinned_host(g_gx_sender_ws.envelopes_pin);
                            g_gx_sender_ws.envelopes_pin = nullptr;
                        }
                    }
                }
            }
            Kokkos::parallel_for("gx_sender_peer_cursor", Kokkos::RangePolicy<Exec>(exec, 0, ntask),
                KOKKOS_LAMBDA(const int i) {
                    peer_cursor_d[i] = peer_offsets_d[i];
                    send_counts_d[i] = (int)peer_counts_d[i];
                    send_displs_d[i] = (int)peer_offsets_d[i];
                });
            if(total_env > 0) {
                gx_export_envelope_t *envd = emit_to_window ? send_window : g_gx_sender_ws.envelopes_d;
                if(emit_to_window && capture.words && !capture_overflow) {
                    Kokkos::parallel_for("gx_sender_scatter", Kokkos::RangePolicy<Exec>(exec, 0, n_queries),
                        KOKKOS_LAMBDA(const int qi) {
                            int remaining = ecd[qi] < 0 ? -ecd[qi] : ecd[qi];
                            if(remaining == 0) {return;}
                            const int *saved = capture.words + capture.row_offsets[qi];
                            const auto &q = qd[qi];
                            while(remaining > 0) {
                                const int header = *saved++;
                                const int peer = header & (GX_SENDER_CAPTURE_PEER_LIMIT - 1);
                                const int count = header >> 16;
                                int64_t dst = peer_offsets_d[peer] + *saved++;
                                for(int first = 0; first < count; first += NODELISTLENGTH) {
                                    auto &e = envd[dst++];
                                    gx_sender_init_envelope(e, q, Kokkos::min(NODELISTLENGTH, count - first));
                                    for(int j = 0; j < e.n_nodes; j++) {e.nodes[j] = *saved++;}
                                }
                                remaining -= count;
                            }
                        });
                } else {
                    Kokkos::parallel_for("gx_sender_emit", policy, KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                        char *base = (char *)team.team_scratch(0).get_shmem(scratch_bytes);
                        const int lane = team.team_rank();
                        const int qi = team.league_rank() * team_size + lane;
                        if(qi >= n_queries || ecd[qi] <= 0) {return;}
                        int *leaves = (int *)base + lane * GX_SENDER_LANE_CAP;
                        GxSenderLeafPair *pairs = (GxSenderLeafPair *)(base + leaves_bytes) + lane * GX_SENDER_LANE_CAP;
                        int nl = 0, np = 0, fb = 0, an = 0;
                        gx_sender_walk_one(qd[qi], routing, node_base, lm, mirror, supply_mask, search_mode,
                                           leaves, &nl, pairs, &np, self, ntask, GX_SENDER_LANE_CAP, &fb, &an);
                        if(fb || an || np != ecd[qi]) {
                            Kokkos::atomic_store(statusd, GX_WALK_ANOMALY_MALFORMED_TREE);
                        } else {
                            gx_sender_group_pairs(qd[qi], pairs, np, peer_cursor_d, envd, GxSenderCapture{}, qi, statusd);
                        }
                    });
                    retry_rows_pass(envd, peer_cursor_d);
                }
                // MPI consumes a host buffer. A failed or over-budget pinned allocation
                // takes a staged copy below instead of discarding the device walk.
                if(!emit_to_window && g_gx_sender_ws.envelopes_pin_cap >= total_env) {
                    Kokkos::deep_copy(exec, Kokkos::View<gx_export_envelope_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(
                                          g_gx_sender_ws.envelopes_pin, (size_t)total_env),
                                      Kokkos::View<const gx_export_envelope_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(
                                          envd, (size_t)total_env));
                }
            }
            Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.status_pin, GX_SENDER_HOST_STATUS_WORDS),
                              Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(statusd, GX_SENDER_HOST_STATUS_WORDS));
            Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_counts_pin, (size_t)ntask),
                              Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(send_counts_d, (size_t)ntask));
            Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_sender_ws.send_displs_pin, (size_t)ntask),
                              Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(send_displs_d, (size_t)ntask));
            exec.fence("gx_sender_finish");
            if(gizmo_gpu_check_last_error("gx_sender_emit", (int)total_env) != 0) return decline(GX_SENDER_SETUP);
        }
        const int anomaly = g_gx_sender_ws.status_pin[0];
        if(anomaly) {out->anomaly = anomaly; return GX_SENDER_FAILED;}
        auto *host_envelopes = g_gx_sender_ws.envelopes_pin;
        const int fb_cnt = g_gx_sender_ws.status_pin[1];
        /* Keep GPU-emitted envelopes in send_window even when fb_cnt > 0 so the caller can
         * splice rare host-walked fallback rows on device (hybrid GPU-direct) instead of
         * downloading the entire rank's envelopes to host tsend vectors. */
        if(emit_to_window) {
            host_envelopes = nullptr;
        } else if(total_env > 0 && total_env > g_gx_sender_ws.envelopes_pin_cap) {
            auto &staged = g_gx_sender_ws.envelopes_host;
            staged.resize((size_t)total_env);
            if(!gizmo_gpu_copy_from_device_staged(staged.data(), g_gx_sender_ws.envelopes_d,
                                                   staged.size() * sizeof(staged[0]))) {
                staged.clear();
                return decline(GX_SENDER_SETUP);
            }
            host_envelopes = staged.data();
        }
        gx_query_t *compacted_fb_pin = nullptr;
        if(fb_cnt > 0) {
            /* Compact only the fb_cnt fallback queries on device (O(N_fb) D2H instead of
             * downloading all n_queries + fallback mask on rare host fallbacks). */
            constexpr size_t kFbQueriesPinBudgetBytes = 16u * 1024u * 1024u;
            const int need_fb = std::max(fb_cnt, 256);
            const size_t need_fb_bytes = (size_t)need_fb * sizeof(gx_query_t);
            if(need_fb_bytes <= kFbQueriesPinBudgetBytes && g_gx_sender_ws.fb_queries_cap < fb_cnt &&
               gizmo_device_has_room(need_fb_bytes, 0.5)) {
                gx_sender_free_ptr(g_gx_sender_ws.fb_queries_d);
                g_gx_sender_ws.fb_queries_d = (gx_query_t *)gizmo_gpu_alloc_device(
                    need_fb_bytes, "gx_sender_fb_queries");
                g_gx_sender_ws.fb_queries_cap = g_gx_sender_ws.fb_queries_d ? need_fb : 0;
            }
            if(need_fb_bytes <= kFbQueriesPinBudgetBytes && g_gx_sender_ws.fb_queries_d &&
               g_gx_sender_ws.fb_queries_pin_cap < fb_cnt) {
                gizmo_gpu_free_pinned_host(g_gx_sender_ws.fb_queries_pin);
                g_gx_sender_ws.fb_queries_pin = (gx_query_t *)gizmo_gpu_alloc_pinned_host(
                    need_fb_bytes, "gx_sender_fb_queries_pin");
                g_gx_sender_ws.fb_queries_pin_cap = g_gx_sender_ws.fb_queries_pin ? need_fb : 0;
            }
            if(g_gx_sender_ws.fb_queries_d && g_gx_sender_ws.fb_queries_pin &&
               g_gx_sender_ws.fb_queries_cap >= fb_cnt && g_gx_sender_ws.fb_queries_pin_cap >= fb_cnt) {
                gx_query_t *fb_qd = g_gx_sender_ws.fb_queries_d;
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(statusd + 1, 1), 0);
                Kokkos::parallel_for("gx_sender_compact_fb", Kokkos::RangePolicy<Exec>(exec, 0, n_queries),
                    KOKKOS_LAMBDA(const int qi) {
                        if(fbd[qi]) {
                            const int idx = Kokkos::atomic_fetch_add(statusd + 1, 1);
                            if(idx < fb_cnt) {fb_qd[idx] = qd[qi];}
                        }
                    });
                Kokkos::deep_copy(exec, Kokkos::View<gx_query_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(
                                      g_gx_sender_ws.fb_queries_pin, (size_t)fb_cnt),
                                  Kokkos::View<const gx_query_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(
                                      fb_qd, (size_t)fb_cnt));
                Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(
                                      g_gx_sender_ws.status_pin + 1, 1),
                                  Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(statusd + 1, 1));
                exec.fence("gx_sender_compact_fb");
                if(gizmo_gpu_check_last_error("gx_sender_compact_fb", fb_cnt) == 0 &&
                   g_gx_sender_ws.status_pin[1] == fb_cnt) {
                    compacted_fb_pin = g_gx_sender_ws.fb_queries_pin;
                }
            }
            if(!compacted_fb_pin) {
                if(g_gx_sender_ws.fallback_pin_cap < n_queries) {
                    gizmo_gpu_free_pinned_host(g_gx_sender_ws.fallback_pin);
                    g_gx_sender_ws.fallback_pin = (unsigned char *)gizmo_gpu_alloc_pinned_host((size_t)n_queries, "gx_sender_fallback_pin");
                    g_gx_sender_ws.fallback_pin_cap = g_gx_sender_ws.fallback_pin ? n_queries : 0;
                }
                if(!g_gx_sender_ws.fallback_pin
                   || !gizmo_gpu_copy_from_device_staged(g_gx_sender_ws.fallback_pin, fbd, (size_t)n_queries)) {
                    std::vector<gx_export_envelope_t>().swap(g_gx_sender_ws.envelopes_host);
                    return decline(GX_SENDER_SETUP);
                }
            }
        }
        out->capture_overflow = capture_overflow;
        out->captured_envelopes = emit_to_window && capture.words && !capture_overflow ? (long)total_env : 0;
        out->n_envelopes = (long)total_env;
        out->envelopes_pin = host_envelopes;
        out->envelopes_device = emit_to_window ? send_window : nullptr;
        out->retry_queries = g_gx_sender_ws.status_pin[2];
        out->retry_reach_queries = g_gx_sender_ws.status_pin[GX_SENDER_REACH_REJECTIONS];
        out->fb3_indexed_rows = g_gx_sender_ws.status_pin[GX_SENDER_INDEXED_ROWS];
        for(int r = 0; r < 4; ++r) {out->fb3_reasons[r] = g_gx_sender_ws.status_pin[GX_SENDER_FB3_REASON_BASE + r];}
        out->fallback_queries = fb_cnt;
        out->send_counts_pin = g_gx_sender_ws.send_counts_pin;
        out->send_displs_pin = g_gx_sender_ws.send_displs_pin;
        out->fallback_queries_pin = compacted_fb_pin;
        out->fallback_pin = (fb_cnt > 0 && !compacted_fb_pin) ? g_gx_sender_ws.fallback_pin : nullptr;
    } catch(...) {
        try { Kokkos::fence("gx_sender_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "gx_device_sender_walk: recovery fence failed while sender buffers may still be in use",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gx_device_sender_result_release(out);
        return decline(GX_SENDER_SETUP);
    }
    (void)radius_policy; return GX_SENDER_COMPLETED;
}

bool gx_device_sender_merge_hybrid_window(const struct gx_export_envelope_t *gpu_src,
                                          struct gx_export_envelope_t *dst_win,
                                          const int *gpu_sc, const int *gpu_sd,
                                          const struct gx_export_envelope_t *fb_flat,
                                          const int *fb_sc, const int *fb_sd,
                                          const int *merged_sd, int ntask,
                                          long tot_gpu, long tot_fb,
                                          long dst_cap, long gpu_cap)
{
    if(!dst_win || !gpu_sc || !gpu_sd || !fb_sc || !fb_sd || !merged_sd || ntask <= 0
       || tot_gpu < 0 || tot_fb <= 0 || !fb_flat || (tot_gpu > 0 && !gpu_src)
       || dst_cap < tot_gpu + tot_fb || gpu_cap < tot_gpu) {
        return false;
    }
    if(gpu_src && gpu_cap > 0) {
        const uintptr_t g_lo = reinterpret_cast<uintptr_t>(gpu_src);
        const uintptr_t g_hi = g_lo + (size_t)gpu_cap * sizeof(gx_export_envelope_t);
        const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst_win);
        const uintptr_t d_hi = d_lo + (size_t)dst_cap * sizeof(gx_export_envelope_t);
        if(g_hi < g_lo || d_hi < d_lo || (g_lo < d_hi && d_lo < g_hi)) {return false;}
    }
    for(int t = 0; t < ntask; ++t) {
        if(gpu_sc[t] < 0 || gpu_sd[t] < 0 || fb_sc[t] < 0 || fb_sd[t] < 0 || merged_sd[t] < 0) {return false;}
        if((long)gpu_sd[t] + (long)gpu_sc[t] > gpu_cap) {return false;}
        if((long)fb_sd[t] + (long)fb_sc[t] > tot_fb) {return false;}
        if((long)merged_sd[t] + (long)gpu_sc[t] + (long)fb_sc[t] > dst_cap) {return false;}
    }
    using Exec = Kokkos::DefaultExecutionSpace;
    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    const size_t meta_words = (size_t)ntask * 5u;
    const bool grow_meta = (g_gx_sender_ws.cap_hybrid_meta < (int)meta_words);
    const bool grow_fb = (g_gx_sender_ws.cap_envelopes < (int64_t)tot_fb);
    const size_t mb = meta_words * sizeof(int);
    const size_t fb_bytes = (size_t)tot_fb * sizeof(gx_export_envelope_t);
    const size_t need_bytes = (grow_meta ? mb : 0u) + (grow_fb ? fb_bytes : 0u);
    if(need_bytes > 0 && !gizmo_gpu_let_hbm_fits(need_bytes)) {return false;}
    if(grow_meta) {
        gx_sender_free_ptr(g_gx_sender_ws.hybrid_meta_d);
        g_gx_sender_ws.hybrid_meta_d = (int *)gizmo_gpu_alloc_device(mb, "gx_sender_hybrid_meta");
        g_gx_sender_ws.cap_hybrid_meta = g_gx_sender_ws.hybrid_meta_d ? (int)meta_words : 0;
        if(!g_gx_sender_ws.hybrid_meta_d) {return false;}
    }
    if(grow_fb) {
        gx_sender_free_ptr(g_gx_sender_ws.envelopes_d);
        g_gx_sender_ws.envelopes_d = (gx_export_envelope_t *)gizmo_gpu_alloc_device(fb_bytes, "gx_sender_hybrid_fb");
        g_gx_sender_ws.cap_envelopes = g_gx_sender_ws.envelopes_d ? (int64_t)tot_fb : 0;
        if(!g_gx_sender_ws.envelopes_d) {return false;}
    }
    std::vector<int> meta_h;
    try {
        meta_h.resize(meta_words);
    } catch(const std::bad_alloc &) {
        return false;
    }
    for(int t = 0; t < ntask; ++t) {
        meta_h[(size_t)t]                 = gpu_sc[t];
        meta_h[(size_t)ntask + t]         = gpu_sd[t];
        meta_h[(size_t)2 * ntask + t]     = fb_sc[t];
        meta_h[(size_t)3 * ntask + t]     = fb_sd[t];
        meta_h[(size_t)4 * ntask + t]     = merged_sd[t];
    }
    const Exec exec;
    int *const meta_d = g_gx_sender_ws.hybrid_meta_d;
    gx_export_envelope_t *const fb_d = g_gx_sender_ws.envelopes_d;
    bool submitted = false;
    try {
        submitted = true;
        Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(meta_d, meta_words),
                          Kokkos::View<const int *, Kokkos::HostSpace, Unm>(meta_h.data(), meta_words));
        Kokkos::deep_copy(exec, Kokkos::View<gx_export_envelope_t *, DevSp, Unm>(fb_d, (size_t)tot_fb),
                          Kokkos::View<const gx_export_envelope_t *, Kokkos::HostSpace, Unm>(fb_flat, (size_t)tot_fb));
        const int tsize = gizmo_gpu_default_space_is_host() ? 1 : 64;
        Kokkos::parallel_for("gx_sender_hybrid_merge",
            Kokkos::TeamPolicy<Exec>(exec, ntask, tsize),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int p = team.league_rank();
                const int g_n = meta_d[p];
                const int g_s = meta_d[ntask + p];
                const int f_n = meta_d[2 * ntask + p];
                const int f_s = meta_d[3 * ntask + p];
                const int d_s = meta_d[4 * ntask + p];
                if(g_n > 0) {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, g_n), [&](int k) {
                        dst_win[d_s + k] = gpu_src[g_s + k];
                    });
                }
                if(f_n > 0) {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, f_n), [&](int k) {
                        dst_win[d_s + g_n + k] = fb_d[f_s + k];
                    });
                }
            });
        exec.fence("gx_sender_hybrid_merge");
        submitted = false;
        return gizmo_gpu_check_last_error("gx_sender_hybrid_merge", (int)(tot_gpu + tot_fb)) == 0;
    } catch(...) {
        if(submitted) {
            try { exec.fence("gx_sender_hybrid_merge_err"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gx_device_sender_merge_hybrid_window: recovery fence failed while merge buffers may still be in use",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        return false;
    }
}

void gx_device_sender_result_release(struct gx_walk_export_device_result *out)
{
    if(!out) {return;}
    if(out->envelopes_pin && out->envelopes_pin == g_gx_sender_ws.envelopes_host.data()) {
        std::vector<gx_export_envelope_t>().swap(g_gx_sender_ws.envelopes_host);
    }
    *out = {};
}


/* ---- Keeping the kept index's bounds true (sfc_tiles.h) ----------------------------------------
 * A member's velocity range is re-read when its velocity changes, and its reach when its radius does;
 * the tile and the nodes above it are widened to cover the new value.  Bounds only ever widen.  A
 * raise costs the members it is handed and the paths from their tiles to the root -- or, when those
 * paths together cost more than one sweep of the index, one sweep of it, level by level. */

/* What one member contributes to the bounds of its tile and of the nodes above it. */
struct SidxRaise {
    double u_min[3], u_max[3];
    double rho;
    double hmax;
    double hmax_by_type[TILE_NUM_PTYPES];
};

/* Widen the bounds of a tile or node to cover `m` (a member, a tile or a node).  Called concurrently
 * -- members of one tile, walks up shared ancestors -- so each field is checked with an atomic load
 * and raised atomically; skips the atomic RMW when the bound already covers the value.  Returns 1 if a bound moved. */
template <class Box, class Src>
KOKKOS_INLINE_FUNCTION
int sidx_widen(Box *b, const Src &m)
{
    int moved = 0;
    for(int k = 0; k < 3; k++) {
        if(m.u_min[k] < Kokkos::atomic_load(&b->u_min[k]) && Kokkos::atomic_fetch_min(&b->u_min[k], m.u_min[k]) > m.u_min[k]) {moved = 1;}
        if(m.u_max[k] > Kokkos::atomic_load(&b->u_max[k]) && Kokkos::atomic_fetch_max(&b->u_max[k], m.u_max[k]) < m.u_max[k]) {moved = 1;}
    }
    if(m.rho  > Kokkos::atomic_load(&b->rho)  && Kokkos::atomic_fetch_max(&b->rho,  m.rho)  < m.rho)  {moved = 1;}
    if(m.hmax > Kokkos::atomic_load(&b->hmax) && Kokkos::atomic_fetch_max(&b->hmax, m.hmax) < m.hmax) {moved = 1;}
    for(int t = 0; t < TILE_NUM_PTYPES; t++) {
        if(m.hmax_by_type[t] > Kokkos::atomic_load(&b->hmax_by_type[t]) &&
           Kokkos::atomic_fetch_max(&b->hmax_by_type[t], m.hmax_by_type[t]) < m.hmax_by_type[t]) {moved = 1;}
    }
    return moved;
}

/* The same widening by a single writer: each bound is raised in place, with no atomics. */
template <class Box, class Src>
KOKKOS_INLINE_FUNCTION
void sidx_widen_plain(Box *b, const Src &m)
{
    for(int k = 0; k < 3; k++) {
        if(m.u_min[k] < b->u_min[k]) {b->u_min[k] = m.u_min[k];}
        if(m.u_max[k] > b->u_max[k]) {b->u_max[k] = m.u_max[k];}
    }
    if(m.rho  > b->rho)  {b->rho  = m.rho;}
    if(m.hmax > b->hmax) {b->hmax = m.hmax;}
    for(int t = 0; t < TILE_NUM_PTYPES; t++) {if(m.hmax_by_type[t] > b->hmax_by_type[t]) {b->hmax_by_type[t] = m.hmax_by_type[t];}}
}

/* Re-establish, level by level from the leaves, that every node covers its children.  Each node of a
 * level has one writer, and its children were finished at the level before, so the union is plain.
 * Returns 0 on success, 1 if any level reported a GPU error (segment is marked rebuild_needed). */
static int sidx_widen_all_levels(gpu_index_segment_t *seg)
{
    const sfc_tile_t *tiles = seg->d_tiles;
    tile_bvh_node_t *bvh = seg->d_bvh;
    const int *level_nodes = seg->d_level_nodes;
    /* Pre-construct fence labels before submitting work so recovery fencing cannot allocate. */
    std::string fence_label, recover_label;
    try {
        fence_label.assign("sidx_widen_all_levels");
        recover_label.assign("sidx_widen_all_levels_recover");
    } catch(...) {
        seg->rebuild_needed = 1;
        sidx_clear_pending_motion();
        gizmo_request_controlled_stop(7711, "GPU neighbor-index BVH widen could not allocate fence labels",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    /* Each level reads the one below it.  The levels are launched in order on one execution space instance, which runs
     * them in order, so the host waits once, after the last. */
    try {
        for(int L = 0; L < seg->nlevels; L++) {
            Kokkos::parallel_for("sidx_widen_level",
                                 Kokkos::RangePolicy<>(seg->h_level_offsets[L], seg->h_level_offsets[L + 1]),
                                 KOKKOS_LAMBDA(int q) {
                tile_bvh_node_t *node = &bvh[level_nodes[q]];
                if(node->left < 0) {sidx_widen_plain(node, tiles[-(node->left + 1)]);}
                else {sidx_widen_plain(node, bvh[node->left]); sidx_widen_plain(node, bvh[node->right]);}
            });
        }
        Kokkos::fence(fence_label);
    } catch(...) {
        try { Kokkos::fence(recover_label); }
        catch(...) {
            gizmo_fatal_fast_exit(7711, "sidx_widen_all_levels: recovery fence failed after Kokkos exception");
        }
        seg->rebuild_needed = 1;
        sidx_clear_pending_motion();
        gizmo_request_controlled_stop(7711, "GPU neighbor-index BVH widen raised a device exception",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    if(gizmo_gpu_check_last_error("sidx_widen_level", seg->nlevels)) {
        seg->rebuild_needed = 1;
        return 1;
    }
    return 0;
}

/* ======================================================================================================
 * Building a segment of the index.
 *
 * One builder for every route, templated on where it runs: the host (its working space in the memory
 * arena, then one copy of the finished index to the device) or the device (built in place).  The steps:
 *   1. the members of the source range, compacted in particle order by a prefix sum;
 *   2. one key per member: its position at the reference time, in its primary-box image, on the Morton
 *      curve, with members outside the key extent in a class of their own after the rest;
 *   3. members and keys sorted together (only the 16-byte key and the member index move);
 *   4. one team per tile folds its members, recomputing each from the particle data, into the rows, the
 *      membership pool and the tile bounds;
 *   5. the BVH: its shape depends only on the number of tiles (midpoint split of the tile range), and its
 *      bounds are the union of its children, level by level from the leaves.
 * Two positions per member, for two jobs.  The ROW is where the drift puts it, unwrapped -- the position
 * the pair test reads, so an exact frame's list is exact.  The tile and BVH boxes hold its primary-box
 * IMAGE, so a tile stays compact however many of its members have crossed a box face since the last
 * wrapping; the walk tests boxes and rows through the canonical wrap either way.  Members outside the
 * key extent start at a fresh tile, so they never widen the tile of a member inside it.
 * ====================================================================================================== */

/* Where member j is at the reference time ti_ref, unwrapped: the drift's position (particle_motion_envelope)
 * and how far from it the member can be.  A member the envelope will not predict because a reflecting or
 * outflow wall may turn it round is bounded instead by its speed from where it stands.  Returns 1 when its
 * clock cannot be advanced to ti_ref or its position is not finite: no search can bound it. */
KOKKOS_INLINE_FUNCTION
int sidx_member_position(int j, const struct particle_data *P, const struct gas_cell_data *cells, integertime ti_ref,
                         const struct DriftKickTableView &tables, double center[3], double *hw, int *current)
{
    const integertime ti_j = P[j].Ti_current;
    if(ti_j < 0 || ti_j > ti_ref) {return 1;}
    const int motion = particle_motion_envelope(j, P, cells, ti_ref, &tables, center, hw);
    if(motion == PARTICLE_MOTION_UNBOUNDED) {
        const double dl = motion_bound_widening(particle_motion_speed_bound(j, P, cells), ti_j, ti_ref, &tables);
        if(!motion_bound_widening_is_valid(dl)) {return 1;}
        for(int k = 0; k < 3; k++) {center[k] = (double)P[j].Pos[k];}
        *hw = 0.5 * dl + motion_envelope_rounding_floor(center, 0.5 * dl);
    }
    for(int k = 0; k < 3; k++) {if(!(center[k] - center[k] == 0.0)) {return 1;}}   /* NaN or Inf, fast-math safe */
    *current = (motion == PARTICLE_MOTION_CURRENT);
    return 0;
}

/* The primary-box image of a member's unwrapped position, and the half-width its box needs there: its own,
 * plus the rounding of the fold, at the largest scale the fold worked at -- the unwrapped and the folded
 * coordinates, the box lengths and the shearing offset -- never at the folded result alone, which can be
 * tiny where the fold rounded at the box length. */
KOKKOS_INLINE_FUNCTION
void sidx_member_image(const double center[3], double hw, double image[3], double *box_hw, int *folds_up, int *folds_down)
{
    Vec3<MyDouble> img = {{center[0], center[1], center[2]}};
    const struct box_wrap_x_folds folds = box_wrap_position_to_primary_image(img);
    *folds_up = folds.up_from_below; *folds_down = folds.down_from_above;
    int moved = 0;
    for(int k = 0; k < 3; k++) {image[k] = img[k]; if(image[k] != center[k]) {moved = 1;}}
    *box_hw = hw;
    if(moved) {
        double scale = hw;
        for(int k = 0; k < 3; k++) {if(fabs(center[k]) > scale) {scale = fabs(center[k]);}}
#if defined(BOX_PERIODIC)
        if(boxSize_X > scale) {scale = boxSize_X;}
        if(boxSize_Y > scale) {scale = boxSize_Y;}
        if(boxSize_Z > scale) {scale = boxSize_Z;}
#endif
#if defined(BOX_SHEARING) && (BOX_SHEARING > 1)
        if(fabs(Shearing_Box_Pos_Offset) > scale) {scale = fabs(Shearing_Box_Pos_Offset);}
#endif
        *box_hw += motion_envelope_rounding_floor(image, scale);
    }
}

/* A member's velocity range must hold its motion in both frames the index reads it in: unwrapped, where the
 * leaf moves its row, and in its primary-box image, where its tile's box moves.  The two differ only in a
 * shearing box with a position offset (BOX_SHEARING > 1): there the image of a member folded across an x face
 * moves, along the shearing coordinate, at its velocity shifted by the shearing velocity offset once per fold,
 * up folds first -- the shift the box wrapping gives the velocity itself (do_box_wrapping).  So the range is
 * widened to cover the shifted velocity as well. */
KOKKOS_INLINE_FUNCTION
void sidx_image_velocity_union(double u_lo[3], double u_hi[3], int folds_up, int folds_down)
{
#if defined(BOX_SHEARING) && (BOX_SHEARING > 1)
    const int k = BOX_SHEARING_PHI_COORDINATE;
    double lo = u_lo[k], hi = u_hi[k];
    for(int f = 0; f < folds_up; f++) {lo -= Shearing_Box_Vel_Offset; hi -= Shearing_Box_Vel_Offset;}
    for(int f = 0; f < folds_down; f++) {lo += Shearing_Box_Vel_Offset; hi += Shearing_Box_Vel_Offset;}
    if(lo < u_lo[k]) {u_lo[k] = lo;}
    if(hi > u_hi[k]) {u_hi[k] = hi;}
#else
    (void)u_lo; (void)u_hi; (void)folds_up; (void)folds_down;
#endif
}

/* What the index holds about one member at its reference time ti_ref. */
struct SidxMember {
    double center[3];       /* the row: unwrapped, where the drift puts it at ti_ref */
    double hw;              /* how far from there it can be */
    double image[3];        /* its primary-box image, which its tile's box holds */
    double box_hw;          /* the half-width its box needs at the image */
    double u_lo[3], u_hi[3];/* the velocity range it can advance at, in both frames (sidx_image_velocity_union) */
    double rho;             /* its residual speed */
    double r, r_drifted;    /* its reach at its own clock, and the most it can be once drifted */
    int type;
    int current;            /* already at ti_ref */
    int folds_up, folds_down;
};

/* Member j's reach at its own clock, and the most it can be once drifted (never below the reach). */
KOKKOS_INLINE_FUNCTION
void sidx_member_reaches(int j, struct particle_data *P, mode_b_radius_policy_t policy, double growth, double kernel_floor,
                         double *r, double *r_drifted)
{
    *r = nlr_particle_symmetric_radius(P[j], policy);
    *r_drifted = nlr_particle_symmetric_radius_after_drift_P(j, P, growth, kernel_floor, policy);
    if(*r_drifted < *r) {*r_drifted = *r;}
}

/* What the index holds about a member that is read only at its reference time: an imported particle, which
 * is at that time when it arrives and whose segment never outlives it.  Its position (and the half-width the
 * envelope gave it, zero for a particle already at that time), its primary-box image with the rounding of
 * the fold, its reaches and its type -- and no motion: a search at the reference time moves nothing. */
KOKKOS_INLINE_FUNCTION
void sidx_describe_exact_member(const double center[3], double hw, int current, double r, double r_drifted, int type,
                                struct SidxMember &m)
{
    for(int k = 0; k < 3; k++) {m.center[k] = center[k]; m.u_lo[k] = 0.0; m.u_hi[k] = 0.0;}
    m.hw = hw;
    m.rho = 0.0;
    sidx_member_image(m.center, m.hw, m.image, &m.box_hw, &m.folds_up, &m.folds_down);
    m.r = r;
    m.r_drifted = (r_drifted < r) ? r : r_drifted;
    m.type = type;
    m.current = current;
}

/* The one rule for what the index holds about member j; exact: it is read only at the reference time
 * (sidx_describe_exact_member).  Returns 1 when no search can bound it. */
KOKKOS_INLINE_FUNCTION
int sidx_describe_member(int j, struct particle_data *P, const struct gas_cell_data *cells,
                         mode_b_radius_policy_t policy, integertime ti_ref,
                         const struct DriftKickTableView &tables, double growth, double kernel_floor, int exact,
                         struct SidxMember &m)
{
    double center[3], hw = 0.0, r, r_drifted;
    int current = 0;
    if(sidx_member_position(j, P, cells, ti_ref, tables, center, &hw, &current)) {return 1;}
    /* A member whose motion cannot be bounded is refused whether or not the index reads its motion. */
    if(sfc_member_motion_range(j, P, cells, m.u_lo, m.u_hi, &m.rho)) {return 1;}
    sidx_member_reaches(j, P, policy, growth, kernel_floor, &r, &r_drifted);
    if(exact) {sidx_describe_exact_member(center, hw, current, r, r_drifted, (int)P[j].Type, m); return 0;}
    for(int k = 0; k < 3; k++) {m.center[k] = center[k];}
    m.hw = hw; m.current = current;
    sidx_member_image(m.center, m.hw, m.image, &m.box_hw, &m.folds_up, &m.folds_down);
    sidx_image_velocity_union(m.u_lo, m.u_hi, m.folds_up, m.folds_down);
    m.r = r; m.r_drifted = r_drifted;
    m.type = (int)P[j].Type;
    return 0;
}

/* Where an index's members come from: the particles [base, base + count) of P[], read where they live.  A
 * member is named by its ordinal o in that range -- the slot map is indexed by ordinal -- and by its global
 * particle index base + o everywhere else (the pool, the neighbour lists).  Particles below owned_end are the
 * rank's own.  exact: the members are read only at the reference time (the imported particles).  as_stored:
 * an array of the caller's own (group finding), searched where its particles stand, as the caller tests them:
 * no clock, no motion and no cell data are read (cells is then NULL). */
struct SidxParticleSource {
    struct particle_data *P;
    const struct gas_cell_data *cells;
    int base, count, owned_end, type_bitmask, exact, as_stored;
    KOKKOS_INLINE_FUNCTION int global(int o) const {return base + o;}
    KOKKOS_INLINE_FUNCTION int is_member(int o) const {return sfc_pool_member(&P[base + o], type_bitmask);}
    KOKKOS_INLINE_FUNCTION int is_owned(int o) const {return base + o < owned_end;}
    KOKKOS_INLINE_FUNCTION int position(int o, integertime ti_ref, const struct DriftKickTableView &tables,
                                        double center[3], double *hw, int *current) const
    {
        if(!as_stored) {return sidx_member_position(base + o, P, cells, ti_ref, tables, center, hw, current);}
        for(int k = 0; k < 3; k++) {center[k] = (double)P[base + o].Pos[k];}
        for(int k = 0; k < 3; k++) {if(!(center[k] - center[k] == 0.0)) {return 1;}}   /* NaN or Inf, fast-math safe */
        *hw = 0.0; *current = 1;
        return 0;
    }
    KOKKOS_INLINE_FUNCTION int describe(int o, mode_b_radius_policy_t policy, integertime ti_ref,
                                        const struct DriftKickTableView &tables, double growth, double kernel_floor,
                                        struct SidxMember &m) const
    {
        if(!as_stored) {return sidx_describe_member(base + o, P, cells, policy, ti_ref, tables, growth, kernel_floor, exact, m);}
        double center[3], hw, r, r_drifted;
        int current;
        if(position(o, ti_ref, tables, center, &hw, &current)) {return 1;}
        sidx_member_reaches(base + o, P, policy, growth, kernel_floor, &r, &r_drifted);
        sidx_describe_exact_member(center, hw, current, r, r_drifted, (int)P[base + o].Type, m);
        return 0;
    }
};

/* The most tiles num_members members can fill: the members inside the key extent fill tiles from the first,
 * and those outside start a fresh one. */
static int sidx_tiles_bound(int num_members)
{
    return num_members / TILE_TARGET_SIZE + (num_members % TILE_TARGET_SIZE != 0) + 1;
}

/* A BVH over at most INT_MAX tiles has at most this many levels (sidx_bvh_levels). */
static constexpr int SIDX_BVH_MAX_LEVELS = 32;

/* The levels of the BVH over ntiles tiles (sidx_bvh_shape: a midpoint split, so ceil(log2(ntiles)) + 1). */
static int sidx_bvh_levels(int ntiles)
{
    int levels = 1;
    while(((long long)1 << (levels - 1)) < (long long)ntiles) {levels++;}
    return levels;
}

/* The compact records of count imported particles (SidxRecordSource), at least one: rows, types, states. */
static void sidx_record_bytes(int count, size_t *rows, size_t *types, size_t *states)
{
    const size_t n = (size_t)(count > 0 ? count : 1);
    *rows = n * SIDX_ROW_WIDTH * sizeof(double); *types = n * sizeof(signed char); *states = n * sizeof(signed char);
}

/* Every allocation one index build makes, in bytes: what the segment keeps (on the device), the build's
 * working space, and the compact records of a build that reads the imported particles away from the particle
 * arrays.  The builder takes each size from here, so what is projected is what is taken.  Sized for ntiles
 * tiles: sidx_tiles_bound(num_members) before the members are sorted into tiles, the exact count after. */
struct SidxBuildMemoryPlan {
    int fits;   /* 0: the counts exceed what one segment can index, and no size below is set */
    int ntiles, nnodes, nslots, nlevels;
    /* kept by the segment: what a walk reads, then what keeps a maintained segment's bounds true */
    size_t tiles, bvh, pool, rows, level_nodes, slot_of, shear_folds, level_offsets, looseness;
    /* the build's working space; bvh_shape is on the host on either route (sidx_bvh_shape) */
    size_t members, keys, leaf_of_tile, bvh_shape;
    /* one record per imported particle: its row, its type, its state */
    size_t record_rows, record_types, record_states;
};

static struct SidxBuildMemoryPlan sidx_build_memory_plan(int num_source, int num_members, int ntiles,
                                                         int maintained, int presorted)
{
    struct SidxBuildMemoryPlan m = {};
    const size_t n_source = (size_t)(num_source > 0 ? num_source : 1);
    const size_t n_mem = (size_t)(num_members > 0 ? num_members : 1);
    /* Node and slot counts are ints throughout the index; every size below is such a count, or the source
     * count, times a structure size, so none overflows once these fit. */
    if(ntiles < 1 || 2LL * ntiles - 1 > INT_MAX || (long long)ntiles * TILE_TARGET_SIZE > INT_MAX) {return m;}
    m.fits = 1;
    m.ntiles = ntiles; m.nnodes = 2 * ntiles - 1; m.nslots = ntiles * TILE_TARGET_SIZE; m.nlevels = sidx_bvh_levels(ntiles);
    m.tiles = (size_t)m.ntiles * sizeof(sfc_tile_t);
    m.bvh = (size_t)m.nnodes * sizeof(tile_bvh_node_t);
    m.pool = (size_t)m.nslots * sizeof(int);
    m.rows = (size_t)m.nslots * SIDX_ROW_WIDTH * sizeof(double);
    m.level_nodes = (size_t)m.nnodes * sizeof(int);
    if(maintained) {
        m.slot_of = n_source * sizeof(int);
#if defined(BOX_SHEARING) && (BOX_SHEARING > 1)
        m.shear_folds = (size_t)m.nslots * 2 * sizeof(int);
#endif
        m.level_offsets = (size_t)(m.nlevels + 1) * sizeof(int);
        m.looseness = sizeof(double);
    }
    m.members = n_mem * sizeof(int);
    m.keys = presorted ? 0 : n_mem * sizeof(Morton128);
    m.leaf_of_tile = (size_t)m.ntiles * sizeof(int);
    m.bvh_shape = (size_t)m.nnodes * sizeof(tile_bvh_node_t) + ((size_t)m.ntiles + 2 * (size_t)m.nnodes + (size_t)m.nlevels) * sizeof(int);
    sidx_record_bytes(num_source, &m.record_rows, &m.record_types, &m.record_states);
    return m;
}

/* The imported particles [base, base + count) as compact records, for a build that runs where the particle
 * arrays are not.  Per particle a row (position at the reference time, reach, drifted reach), its type (-1: not
 * a member under the index's mask) and its state, all packed on the host by the particle source's own rule
 * (sidx_describe_member, exact): so the build refuses a member exactly when it would refuse the particle, and
 * reports a member not at the reference time as the particle build does.  Exact members only. */
enum { SIDX_RECORD_CURRENT = 0, SIDX_RECORD_NOT_CURRENT = 1, SIDX_RECORD_REFUSED = 2 };
struct SidxRecordSource {
    const double *row;
    const signed char *type;
    const signed char *state;
    int base, count;
    KOKKOS_INLINE_FUNCTION int global(int o) const {return base + o;}
    KOKKOS_INLINE_FUNCTION int is_member(int o) const {return type[o] >= 0;}
    KOKKOS_INLINE_FUNCTION int is_owned(int) const {return 0;}
    KOKKOS_INLINE_FUNCTION int position(int o, integertime, const struct DriftKickTableView &,
                                        double center[3], double *hw, int *current) const
    {
        if(state[o] == SIDX_RECORD_REFUSED) {return 1;}
        for(int k = 0; k < 3; k++) {center[k] = row[(size_t)o * SIDX_ROW_WIDTH + k];}
        *hw = 0.0; *current = (state[o] == SIDX_RECORD_CURRENT);
        return 0;
    }
    KOKKOS_INLINE_FUNCTION int describe(int o, mode_b_radius_policy_t, integertime ti_ref,
                                        const struct DriftKickTableView &tables, double, double,
                                        struct SidxMember &m) const
    {
        double center[3], hw; int current;
        if(position(o, ti_ref, tables, center, &hw, &current)) {return 1;}
        const double *x = &row[(size_t)o * SIDX_ROW_WIDTH];
        sidx_describe_exact_member(center, hw, current, x[3], x[4], (int)type[o], m);
        return 0;
    }
};

/* The sort's own working space, per member sorted: an allowance for projecting a build's peak, and the size
 * reported, as an estimate, when the sort is refused its memory.  The sort allocates it internally; it is
 * measured only on the OpenMP backend (20 bytes), and device backends are allowed 64.  A device sort refused
 * its memory as an allocation failure is retried on the host; any other failure of the sort stops the run. */
static constexpr size_t SIDX_SORT_BYTES_PER_MEMBER = 64;

/* What a build reports besides the index itself. */
struct SidxBuildReport {
    int refused;          /* a member no search can bound: the index is left unbuilt */
    int all_current;      /* every member was at ti_ref: the rows are positions, not predictions */
    int n_outside;        /* members outside the key extent */
    int n_outside_owned;  /* of those, the rank's own particles */
    size_t bytes_failed;  /* the request that could not be had, when one could not */
    int failed_memory;    /* where that request was made (SidxMemory) */
    int failed_estimated; /* bytes_failed is an estimate (the sort sizes its own request) */
    int failed_kept;      /* that request was for the arrays the segment keeps, which every route places on the device */
    char failure[160];    /* what failed, when it was not a request of known size */
};

/* How a build ended.  An allocation refused is a request of the build's own that an allocator positively
 * declined: the arena's preflight, or an allocator that returns null.  That is not proof the memory was
 * exhausted (the device allocator returns null for any error it meets), only that the request was not had.
 * Anything else that goes wrong is a failure. */
enum SidxBuildStatus {SIDX_BUILT = 0, SIDX_REFUSED_MEMBER = 1, SIDX_ALLOCATION_REFUSED = 2, SIDX_FAILED = 3};

/* Where a build's request is made. */
enum SidxMemory {SIDX_MEM_DEVICE = 0, SIDX_MEM_ARENA = 1, SIDX_MEM_HOST = 2, SIDX_MEM_SHARED = 3};
static const char *sidx_memory_name(int memory)
{
    return memory == SIDX_MEM_ARENA ? "the memory arena" : memory == SIDX_MEM_HOST ? "host memory"
         : memory == SIDX_MEM_SHARED ? "shared memory" : "device memory";
}

/* Thrown by the build when a request of its own is refused; the build then returns SIDX_ALLOCATION_REFUSED. */
struct SidxAllocationRefused {
    size_t bytes; int memory; int estimated = 0;
    /* constructed, not brace-initialised: nvcc's front end fails an internal assertion on a two-member aggregate
     * thrown here */
    SidxAllocationRefused(size_t b, int mem, int est = 0) : bytes(b), memory(mem), estimated(est) {}
};

/* The build's working space, released when the build returns, on every path.  On the host it comes from
 * the memory arena (so the memory ledger and the arena sizing see it, as they saw the host build this
 * replaces) and is released in reverse; on the device, from the device allocator. */
template <bool kStageOnHost>
struct SidxScratch {
    static constexpr int CAPACITY = 16;   /* more than the build ever holds at once */
    void *held[CAPACITY];
    int n = 0;
    void *take(size_t bytes, const char *label) {
        if(n >= CAPACITY) {throw std::runtime_error("index build working space: more blocks than it holds");}
        if(bytes == 0) {bytes = 1;}
        void *p;
        /* Every request asks the arena first, so a build that does not fit stops cleanly instead of failing
         * inside the allocator; what it already holds is given back on the way out. */
        if(kStageOnHost && !gizmo_alloc_fits_this_rank(gizmo_mymalloc_rounded_size(bytes), 1)) {throw SidxAllocationRefused(bytes, SIDX_MEM_ARENA);}
        if(kStageOnHost) {p = mymalloc(label, bytes);}
        else if(!(p = gizmo_gpu_alloc_device(bytes, label))) {throw SidxAllocationRefused(bytes, SIDX_MEM_DEVICE);}
        held[n++] = p;
        return p;
    }
    int mark() const {return n;}
    void release_to(int m, bool complete = false) {
        if(!complete && !kStageOnHost && n > m) {Kokkos::fence();}   /* no kernel may still read what is given back (sidx_segment_free) */
        while(n > m) {
            void *p = held[--n];
            if(kStageOnHost) {myfree(p);} else {gizmo_gpu_free_device_unfenced(p);}
        }
    }
    ~SidxScratch() {release_to(0);}
};

/* The records of SidxRecordSource, on the device: pack() reads P[] on the host, staging the records in the
 * memory arena, and copies them once; the device memory is given back by release() or when the object goes.
 * pack returns 0; 1 when a request could not be had (the report says which). */
struct SidxGhostRecords {
    double *d_row = NULL;
    signed char *d_type = NULL, *d_state = NULL;
    int base = 0, count = 0;
    SidxGhostRecords() = default;
    SidxGhostRecords(const SidxGhostRecords &) = delete;
    SidxGhostRecords &operator=(const SidxGhostRecords &) = delete;
    ~SidxGhostRecords() {release();}
    int pack(const struct SidxParticleSource &src, mode_b_radius_policy_t policy, integertime ti_ref,
             const struct DriftKickTableView &tables, struct SidxBuildReport *report)
    {
        release();
        base = src.base; count = src.count;
        const size_t n = (size_t)(count > 0 ? count : 1);   /* one record per particle, at least one */
        size_t row_bytes, type_bytes, state_bytes;
        sidx_record_bytes(count, &row_bytes, &type_bytes, &state_bytes);
        try {
            SidxScratch<true> stage;   /* given back to the arena, in reverse, on every way out */
            double *h_row = (double *) stage.take(row_bytes, "ngl_sidx_ghost_stage_rows");
            signed char *h_type = (signed char *) stage.take(type_bytes, "ngl_sidx_ghost_stage_types");
            signed char *h_state = (signed char *) stage.take(state_bytes, "ngl_sidx_ghost_stage_states");
            const double growth = kernel_radius_drift_max_growth_factor(), kernel_floor = All.MinKernelRadius;
#pragma omp parallel for
            for(size_t o = 0; o < n; o++) {
                double *x = &h_row[o * SIDX_ROW_WIDTH];
                for(int k = 0; k < SIDX_ROW_WIDTH; k++) {x[k] = 0.0;}
                h_type[o] = (signed char)-1; h_state[o] = (signed char)SIDX_RECORD_REFUSED;
                const int j = src.base + (int)o;
                if((int)o >= count || !sfc_pool_member(&src.P[j], src.type_bitmask)) {continue;}
                h_type[o] = (signed char)src.P[j].Type;
                struct SidxMember m;
                if(sidx_describe_member(j, src.P, src.cells, policy, ti_ref, tables, growth, kernel_floor, 1, m)) {continue;}
                x[0] = m.center[0]; x[1] = m.center[1]; x[2] = m.center[2]; x[3] = m.r; x[4] = m.r_drifted;
                h_state[o] = (signed char)(m.current ? SIDX_RECORD_CURRENT : SIDX_RECORD_NOT_CURRENT);
            }
            using UV = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            if(!(d_row = (double *) gizmo_gpu_alloc_device(row_bytes, "ngl_sidx_ghost_record_rows"))) {throw SidxAllocationRefused(row_bytes, SIDX_MEM_DEVICE);}
            if(!(d_type = (signed char *) gizmo_gpu_alloc_device(type_bytes, "ngl_sidx_ghost_record_types"))) {throw SidxAllocationRefused(type_bytes, SIDX_MEM_DEVICE);}
            if(!(d_state = (signed char *) gizmo_gpu_alloc_device(state_bytes, "ngl_sidx_ghost_record_states"))) {throw SidxAllocationRefused(state_bytes, SIDX_MEM_DEVICE);}
            const Kokkos::DefaultExecutionSpace cp_ex;
            try {
                Kokkos::deep_copy(cp_ex, Kokkos::View<double*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(d_row, n * SIDX_ROW_WIDTH),
                                  Kokkos::View<const double*, Kokkos::HostSpace, UV>(h_row, n * SIDX_ROW_WIDTH));
                Kokkos::deep_copy(cp_ex, Kokkos::View<signed char*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(d_type, n),
                                  Kokkos::View<const signed char*, Kokkos::HostSpace, UV>(h_type, n));
                Kokkos::deep_copy(cp_ex, Kokkos::View<signed char*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(d_state, n),
                                  Kokkos::View<const signed char*, Kokkos::HostSpace, UV>(h_state, n));
                cp_ex.fence("sidx_ghost_records_pack");
            } catch(...) {
                try { cp_ex.fence("sidx_ghost_records_pack_err"); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "SidxGhostRecords::pack: recovery fence failed while staging buffers live",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                throw;
            }
        } catch(const SidxAllocationRefused &e) {
            report->bytes_failed = e.bytes; report->failed_memory = e.memory; report->failed_estimated = e.estimated;
            release();
            return 1;
        }
        return 0;
    }
    struct SidxRecordSource source() const {return {d_row, d_type, d_state, base, count};}
    void release()
    {
        base = 0; count = 0;   /* nothing to read, whether or not anything was allocated */
        if(!d_row && !d_type && !d_state) {return;}
        Kokkos::fence("sidx_ghost_records_release");   /* no kernel may still read them */
        if(d_row) {gizmo_gpu_free_device_unfenced(d_row); d_row = NULL;}
        if(d_type) {gizmo_gpu_free_device_unfenced(d_type); d_type = NULL;}
        if(d_state) {gizmo_gpu_free_device_unfenced(d_state); d_state = NULL;}
    }
};

/* Widen a box (a tile or a node) to cover `s`, its position bounds as well as what sidx_widen_plain covers,
 * by a single writer. */
template <class Box, class Src>
KOKKOS_INLINE_FUNCTION
void sidx_union_plain(Box *b, const Src &s)
{
    for(int k = 0; k < 3; k++) {
        if(s.lo[k] < b->lo[k]) {b->lo[k] = s.lo[k];}
        if(s.hi[k] > b->hi[k]) {b->hi[k] = s.hi[k];}
    }
    sidx_widen_plain(b, s);
}

/* A tile or node that covers nothing: bounds inverted, so a union is neutral and a gap test always fails. */
template <class Box>
KOKKOS_INLINE_FUNCTION
void sidx_box_empty(Box *b)
{
    for(int k = 0; k < 3; k++) {
        b->lo[k] = MAX_REAL_NUMBER; b->hi[k] = -MAX_REAL_NUMBER;
        b->u_min[k] = MAX_REAL_NUMBER; b->u_max[k] = -MAX_REAL_NUMBER;
    }
    b->rho = 0; b->hmax = 0;
    for(int t = 0; t < TILE_NUM_PTYPES; t++) {b->hmax_by_type[t] = 0;}
}

/* A tile's bounds as its members' team builds them: each member contributes its own, the team joins them,
 * and one lane writes the result into the tile.  Also counts what the build reports about the members. */
struct SidxTileSummary {
    double lo[3], hi[3], u_min[3], u_max[3], rho, hmax, hmax_by_type[TILE_NUM_PTYPES], hw;
    int refused;       /* members no search can bound */
    int not_current;   /* members not at the reference time */
};

/* The join of tile summaries, as a Kokkos reducer: the union of the bounds, the sum of the counts. */
struct SidxTileJoin {
    using reducer = SidxTileJoin;
    using value_type = SidxTileSummary;
    using result_view_type = Kokkos::View<value_type, Kokkos::AnonymousSpace, Kokkos::MemoryUnmanaged>;
    /* The lanes exchange the summary by shuffles of int-sized pieces (sizeof / sizeof(int), truncating), so a
     * summary that is not a whole number of them would lose its tail on the device only (NlrAccumReducer). */
    static_assert(sizeof(value_type) % sizeof(int) == 0, "SidxTileSummary must be a whole number of int-sized pieces");
    value_type &value;
    KOKKOS_INLINE_FUNCTION SidxTileJoin(value_type &v) : value(v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const
    {
        sidx_union_plain(&dst, src);
        if(src.hw > dst.hw) {dst.hw = src.hw;}
        dst.refused += src.refused;
        dst.not_current += src.not_current;
    }
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const {sidx_box_empty(&v); v.hw = 0; v.refused = 0; v.not_current = 0;}
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return value;}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return result_view_type(&value);}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return true;}
};

/* Add one member's bounds to a tile summary: its box at its primary-box image, its velocity range and residual
 * speed, its drifted reach (overall and for its type) and its half-width. */
KOKKOS_INLINE_FUNCTION
void sidx_summary_add_member(struct SidxTileSummary &b, const struct SidxMember &m)
{
    for(int d = 0; d < 3; d++) {
        if(m.image[d] - m.box_hw < b.lo[d]) {b.lo[d] = m.image[d] - m.box_hw;}
        if(m.image[d] + m.box_hw > b.hi[d]) {b.hi[d] = m.image[d] + m.box_hw;}
        if(m.u_lo[d] < b.u_min[d]) {b.u_min[d] = m.u_lo[d];}
        if(m.u_hi[d] > b.u_max[d]) {b.u_max[d] = m.u_hi[d];}
    }
    if(m.rho > b.rho) {b.rho = m.rho;}
    if(m.r_drifted > b.hmax) {b.hmax = m.r_drifted;}
    if(m.type >= 0 && m.type < TILE_NUM_PTYPES && m.r_drifted > b.hmax_by_type[m.type]) {b.hmax_by_type[m.type] = m.r_drifted;}
    if(m.hw > b.hw) {b.hw = m.hw;}
}

/* What a build counts about its members, summed over the members of a pass. */
struct SidxBuildTally {
    int refused, not_current, outside, outside_owned;
    KOKKOS_INLINE_FUNCTION SidxBuildTally() : refused(0), not_current(0), outside(0), outside_owned(0) {}
    KOKKOS_INLINE_FUNCTION SidxBuildTally &operator+=(const SidxBuildTally &o)
    {refused += o.refused; not_current += o.not_current; outside += o.outside; outside_owned += o.outside_owned; return *this;}
};
namespace Kokkos {
template <> struct reduction_identity<SidxBuildTally> {
    KOKKOS_FORCEINLINE_FUNCTION static SidxBuildTally sum() {return SidxBuildTally();}
};
}

/* The class bit: members outside the key extent sort after every member inside it. */
static constexpr uint64_t SIDX_KEY_OUTSIDE = (uint64_t)1 << 63;

/* The extent keys are measured against: a cube from `corner` with side `len`. */
struct SidxKeyFrame {
    double corner[3];
    double len;
};

/* A member's key, from its primary-box image.  In a periodic box every image lies inside the box, so no
 * member is outside; otherwise outside means outside the extent the domain was built on, by the same
 * test the drift and the decomposition use (position_outside_domain_extent). */
KOKKOS_INLINE_FUNCTION
Morton128 sidx_member_key(const double image[3], const struct SidxKeyFrame &frame)
{
#if defined(BOX_PERIODIC)
    const int outside = 0;
#else
    const int outside = position_outside_domain_extent(image[0], image[1], image[2],
                                                       frame.corner[0], frame.corner[1], frame.corner[2], frame.len);
#endif
    uint64_t q[3];
    domain_key_integer_coordinates(image[0], image[1], image[2], frame.corner[0], frame.corner[1], frame.corner[2], frame.len, BITS_PER_DIMENSION, q);
    Morton128 key = gpu_morton_encode128(q[0], q[1], q[2]);
    if(outside) {key.hi |= SIDX_KEY_OUTSIDE;}
    return key;
}

/* The shape of the BVH over ntiles tiles: a midpoint split of the tile range, nodes numbered children
 * first so the root is last.  Depends only on ntiles, so it is set out on the host: the nodes with their
 * links and empty bounds, which tile each leaf holds, and the nodes level by level.  Its arrays live in one
 * block (SidxBuildMemoryPlan::bvh_shape) laid out by sidx_bvh_shape; its level offsets are held here, since
 * the build reads them after the block is given back. */
struct SidxBvhShape {
    tile_bvh_node_t *nodes;
    int *leaf_of_tile, *level_nodes, *height, *cursor;
    int level_offsets[SIDX_BVH_MAX_LEVELS + 1];
    int nnodes, nlevels;
};

static int sidx_bvh_shape_recursive(SidxBvhShape &s, int t0, int t1)
{
    if(t1 - t0 == 1) {
        const int nd = s.nnodes++;
        sidx_box_empty(&s.nodes[nd]);
        s.nodes[nd].left = -(t0 + 1); s.nodes[nd].right = -(t0 + 1); s.nodes[nd].parent = -1; s.height[nd] = 0;
        s.leaf_of_tile[t0] = nd;
        return nd;
    }
    const int mid = (t0 + t1) / 2;
    const int l = sidx_bvh_shape_recursive(s, t0, mid);
    const int r = sidx_bvh_shape_recursive(s, mid, t1);
    const int nd = s.nnodes++;
    sidx_box_empty(&s.nodes[nd]);
    s.nodes[nd].left = l; s.nodes[nd].right = r; s.nodes[nd].parent = -1;
    s.nodes[l].parent = nd; s.nodes[r].parent = nd;
    s.height[nd] = 1 + std::max(s.height[l], s.height[r]);
    return nd;
}

/* Set out the shape for plan.ntiles tiles in block, of plan.bvh_shape bytes. */
static_assert(sizeof(tile_bvh_node_t) % alignof(int) == 0, "the shape's int arrays follow its nodes in one block");
static void sidx_bvh_shape(SidxBvhShape &s, const struct SidxBuildMemoryPlan &plan, void *block)
{
    const int ntiles = plan.ntiles, nnodes = plan.nnodes;
    s.nodes = (tile_bvh_node_t *)block;
    s.leaf_of_tile = (int *)(s.nodes + nnodes);
    s.level_nodes = s.leaf_of_tile + ntiles;
    s.height = s.level_nodes + nnodes;
    s.cursor = s.height + nnodes;
    s.nnodes = 0;
    sidx_bvh_shape_recursive(s, 0, ntiles);
    s.nlevels = 0;
    for(int nd = 0; nd < s.nnodes; nd++) {if(s.height[nd] + 1 > s.nlevels) {s.nlevels = s.height[nd] + 1;}}
    if(s.nnodes != nnodes || s.nlevels != plan.nlevels) {throw std::runtime_error("index build: BVH shape differs from its memory plan");}
    for(int L = 0; L <= s.nlevels; L++) {s.level_offsets[L] = 0;}
    for(int nd = 0; nd < s.nnodes; nd++) {s.level_offsets[s.height[nd] + 1]++;}
    for(int L = 0; L < s.nlevels; L++) {s.level_offsets[L + 1] += s.level_offsets[L];}
    for(int L = 0; L < s.nlevels; L++) {s.cursor[L] = s.level_offsets[L];}
    for(int nd = 0; nd < s.nnodes; nd++) {s.level_nodes[s.cursor[s.height[nd]]++] = nd;}
}

/* Device memory the segment a build keeps takes, on either route (sidx_alloc_kept allocates exactly this). */
static size_t sidx_kept_device_bytes(const struct SidxBuildMemoryPlan &m, int maintained)
{
    return m.tiles + m.bvh + m.pool + m.rows + (maintained ? m.slot_of + m.level_nodes + m.shear_folds : 0);
}

/* Allocate the arrays the segment keeps, on the device: what every segment needs to be walked, and, for a
 * maintained segment, what keeps its bounds true while it is kept.  Returns 0; 1 when one could not be had
 * (the segment is then released and the report names the request). */
static int sidx_alloc_kept(gpu_index_segment_t *seg, int maintained, const struct SidxBuildMemoryPlan &m,
                           struct SidxBuildReport *report)
{
    if(!maintained && g_sidx_ghost_pool.acquire_kept(seg, m.tiles, m.bvh, m.pool, m.rows)) {return 0;}
    struct {void **dst; size_t bytes; const char *label; int maintenance;} kept[] = {
        {(void **)&seg->d_tiles, m.tiles, "ngl_sidx_dev_tiles", 0},
        {(void **)&seg->d_bvh, m.bvh, "ngl_sidx_dev_bvh", 0},
        {(void **)&seg->d_pool, m.pool, "ngl_sidx_dev_pool", 0},
        {(void **)&seg->d_compact_xyzh, m.rows, "ngl_sidx_dev_rows", 0},
        {(void **)&seg->d_slot_of, m.slot_of, "ngl_sidx_dev_slot_of", 1},
        {(void **)&seg->d_level_nodes, m.level_nodes, "ngl_sidx_dev_level_nodes", 1}};
    size_t device_bytes = 0;
    for(auto &k : kept) {
        if(k.maintenance && !maintained) {continue;}
        *k.dst = gizmo_gpu_alloc_device(k.bytes, k.label);
        if(!*k.dst) {report->bytes_failed = k.bytes; report->failed_memory = SIDX_MEM_DEVICE; report->failed_kept = 1; sidx_segment_free(seg); return 1;}
        device_bytes += k.bytes;
    }
    if(maintained && m.shear_folds > 0) {
        seg->d_shear_folds = (int *) gizmo_gpu_alloc_device(m.shear_folds, "ngl_sidx_dev_shear_folds");
        if(!seg->d_shear_folds) {report->bytes_failed = m.shear_folds; report->failed_memory = SIDX_MEM_DEVICE; report->failed_kept = 1; sidx_segment_free(seg); return 1;}
        device_bytes += m.shear_folds;
    }
    /* what the route selector projects for the kept segment is what is allocated here */
    if(device_bytes != sidx_kept_device_bytes(m, maintained)) {throw std::logic_error("index build: kept segment differs from its projection");}
    if(!maintained) {return 0;}
    seg->h_level_offsets = (int *) gizmo_gpu_alloc_host(m.level_offsets, "ngl_sidx_host_level_offsets");
    if(!seg->h_level_offsets) {report->bytes_failed = m.level_offsets; report->failed_memory = SIDX_MEM_HOST; report->failed_kept = 1; sidx_segment_free(seg); return 1;}
    seg->looseness = (double *) gizmo_gpu_alloc_shared(m.looseness, "ngl_sidx_looseness");
    if(!seg->looseness) {report->bytes_failed = m.looseness; report->failed_memory = SIDX_MEM_SHARED; report->failed_kept = 1; sidx_segment_free(seg); return 1;}
    return 0;
}

/* At most how many members a build of src has, read without touching a particle (defined with the route
 * selector, which compares count), and whether that count is close enough to size the build's arrays
 * without counting the members first: so for the gas index over the rank's own particles, not for a source
 * whose bound is only how many particles it holds (a sparse mask, imported particles, a caller's array). */
struct SidxMemberBound {int count, can_size_without_count;};
static struct SidxMemberBound sidx_member_bound(const struct SidxParticleSource &src);
static struct SidxMemberBound sidx_member_bound(const struct SidxRecordSource &src) {return {src.count, 0};}
static inline bool sidx_source_is_exact(const struct SidxParticleSource &src) {return src.exact != 0;}
static inline bool sidx_source_is_exact(const struct SidxRecordSource &) {return true;}

/* Build a segment over the members of src into seg.  kStageOnHost: run on the host with the working
 * space in the memory arena, then copy the segment to the device once; otherwise run on the device and
 * build it in place.  maintained: keep what raises need (the slot map, the level schedule, the shear folds,
 * the looseness); a segment that is never raised keeps only what a walk reads.  presorted: the source is
 * already in a spatially coherent order with every member current and inside the key extent
 * (sidx_particles_still_ordered), so the members are tiled in source order with no keys and no sort; the
 * fold still refuses a member no search can bound.  Returns a SidxBuildStatus (report->failure says how a
 * build failed); on anything but SIDX_BUILT the segment is left invalid and nothing the build took is held. */
template <class Exec, bool kStageOnHost, class Source>
static int sidx_build_segment(const Source &src, mode_b_radius_policy_t policy, integertime ti_ref,
                              const struct DriftKickTableView &tables, const struct SidxKeyFrame &frame,
                              int maintained, int presorted, gpu_index_segment_t *seg, struct SidxBuildReport *report)
{
    using Mem = typename std::conditional<kStageOnHost, Kokkos::HostSpace, GIZMO_KOKKOS_DEVICE_SPACE>::type;
    using UV = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    const double growth = kernel_radius_drift_max_growth_factor(), kernel_floor = All.MinKernelRadius;
    const int num_source = src.count;
    report->refused = 0; report->all_current = 1; report->n_outside = 0; report->n_outside_owned = 0;
    SidxScratch<kStageOnHost> scratch;
    const Exec ex;
    try {
        /* Sized from the most members the source can have, so that on the host the index can be staged at its
         * largest possible size BEFORE the build's transients: the arena is a stack, and the transients (above
         * the stage) are then released before the index is allocated on the device.  That bound is read without
         * touching a particle where it is close (sidx_member_bound), and counted exactly otherwise.  The tiles
         * are bounded the same way until the members are sorted into them, exact after. */
        const struct SidxMemberBound source_bound = sidx_member_bound(src);
        int members_bound = source_bound.count;
        /* For imported device ghost segments (!kStageOnHost && !maintained && src.exact),
         * num_source is already a tight upper bound; skip the blocking sidx_build_count
         * reduction whenever num_source fits the memory plan (falls back to exact count if not). */
        bool count_skipped = false;
        if(!source_bound.can_size_without_count) {
            if constexpr (!kStageOnHost) {
                if(!maintained && sidx_source_is_exact(src)) {
                    const struct SidxBuildMemoryPlan try_bound = sidx_build_memory_plan(
                        num_source, num_source, sidx_tiles_bound(num_source), maintained, presorted);
                    if(try_bound.fits) {
                        members_bound = num_source;
                        count_skipped = true;
                    }
                }
            }
            if(!count_skipped) {
                members_bound = 0;
                Kokkos::parallel_reduce("sidx_build_count", Kokkos::RangePolicy<Exec>(ex, 0, num_source),
                                        KOKKOS_LAMBDA(int o, int &c) {if(src.is_member(o)) {c++;}}, members_bound);
            }
        }
        const struct SidxBuildMemoryPlan bound = sidx_build_memory_plan(num_source, members_bound,
                                                                        sidx_tiles_bound(members_bound), maintained, presorted);
        if(!bound.fits) {throw std::runtime_error("index build: more members than one segment can index");}
        const size_t n_slot_of = bound.slot_of / sizeof(int);
        void *p_tiles = NULL, *p_bvh = NULL, *p_pool = NULL, *p_rows = NULL, *p_slot = NULL, *p_level = NULL, *p_folds = NULL;
        if(kStageOnHost) {
            p_tiles = scratch.take(bound.tiles, "ngl_sidx_stage_tiles");
            p_bvh = scratch.take(bound.bvh, "ngl_sidx_stage_bvh");
            p_pool = scratch.take(bound.pool, "ngl_sidx_stage_pool");
            p_rows = scratch.take(bound.rows, "ngl_sidx_stage_rows");
            if(bound.slot_of > 0) {p_slot = scratch.take(bound.slot_of, "ngl_sidx_stage_slot_of");}
            p_level = scratch.take(bound.level_nodes, "ngl_sidx_stage_level_nodes");
            if(bound.shear_folds > 0) {p_folds = scratch.take(bound.shear_folds, "ngl_sidx_stage_shear_folds");}
        }
        const int transients = scratch.mark();
        /* 1. members, compacted in source order, as ordinals: one scan writes each member's ordinal at its place
         * and returns how many there are. For non-maintained device ghost segments, borrow member/key scratch
         * from g_sidx_ghost_pool under a dedicated scratch_in_use lease (zero hipMalloc/hipFree). */
        struct SidxGhostScratchGuard {
            bool active = false;
            ~SidxGhostScratchGuard() {
                if(active) {
                    if(std::uncaught_exceptions()) {
                        try { Kokkos::fence("sidx_ghost_scratch_unwind"); } catch(...) {}
                    }
                    g_sidx_ghost_pool.scratch_in_use = false;
                    active = false;
                }
            }
        } ghost_scratch_guard;
        int *pooled_members = nullptr;
        Morton128 *pooled_keys = nullptr;
        if constexpr (!kStageOnHost) {
            if(!maintained) {
                const size_t need_keys = presorted ? 0u : bound.keys;
                if(g_sidx_ghost_pool.acquire_scratch(bound.members, need_keys, &pooled_members, &pooled_keys)) {
                    ghost_scratch_guard.active = true;
                }
            }
        }
        const size_t n_mem = bound.members / sizeof(int);
        Exec ex;
        Kokkos::View<int*, Mem, UV> member(
            pooled_members ? pooled_members : (int *)scratch.take(bound.members, "ngl_sidx_build_members"), n_mem);
        const int member_capacity = (int)n_mem;
        int num_members = 0;
        Kokkos::parallel_scan("sidx_build_members", Kokkos::RangePolicy<Exec>(ex, 0, num_source),
                              KOKKOS_LAMBDA(int o, int &acc, const bool final) {
            if(src.is_member(o)) {
                if(final && acc < member_capacity) {member(acc) = o;}
                acc++;
            }
        }, num_members);
        gizmo_gpu_check_last_error("sidx_build_members", num_source);
        if(num_members > members_bound) {throw std::runtime_error("index build: more members than it was sized for (the source's bound, or its count before the scan)");}
        const bool skip_sort = (!maintained && !presorted && num_members <= 4 * TILE_TARGET_SIZE);
        if(!presorted && !skip_sort) {
            Kokkos::View<Morton128*, Mem, UV> key(
                pooled_keys ? pooled_keys : (Morton128 *)scratch.take(bound.keys, "ngl_sidx_build_keys"), n_mem);
            /* 2. keys: only the position is needed here */
            SidxBuildTally keys_tally;
            Kokkos::parallel_reduce("sidx_build_keys", Kokkos::RangePolicy<Exec>(ex, 0, num_members),
                                    KOKKOS_LAMBDA(int s, SidxBuildTally &c) {
                const int o = member(s);
                double center[3], hw = 0.0, image[3], box_hw;
                int current = 0, folds_up = 0, folds_down = 0;
                if(src.position(o, ti_ref, tables, center, &hw, &current)) {
                    c.refused++; key(s).hi = 0; key(s).lo = 0; return;
                }
                sidx_member_image(center, hw, image, &box_hw, &folds_up, &folds_down);
                key(s) = sidx_member_key(image, frame);
                if(key(s).hi & SIDX_KEY_OUTSIDE) {c.outside++; if(src.is_owned(o)) {c.outside_owned++;}}
            }, Kokkos::Sum<SidxBuildTally>(keys_tally));
            gizmo_gpu_check_last_error("sidx_build_keys", num_members);
            report->n_outside = keys_tally.outside; report->n_outside_owned = keys_tally.outside_owned;
            if(keys_tally.refused > 0) {report->refused = 1; sidx_segment_free(seg); return SIDX_REFUSED_MEMBER;}
            /* 3. sort: only the key and the member ordinal move */
            if(num_members > 1) {
                /* Small non-maintained device ghost segments: single-team in-LDS bitonic sort
                 * avoids Kokkos::sort_by_key's temporary allocations and multi-fence BinSort storm. */
                if constexpr (!kStageOnHost) {
                    if(!maintained && num_members <= 1024) {
                        int pow2 = 1;
                        while(pow2 < num_members) {pow2 <<= 1;}
                        using ScratchKey = Kokkos::View<Morton128 *, typename Exec::scratch_memory_space, UV>;
                        using ScratchIdx = Kokkos::View<int *, typename Exec::scratch_memory_space, UV>;
                        using TeamMember = typename Kokkos::TeamPolicy<Exec>::member_type;
                        Kokkos::TeamPolicy<Exec> sp(ex, 1, Kokkos::AUTO);
                        sp.set_scratch_size(0, Kokkos::PerTeam(ScratchKey::shmem_size(pow2) + ScratchIdx::shmem_size(pow2)));
                        const int nm = num_members;
                        Kokkos::parallel_for("sidx_sort_keys_small", sp, KOKKOS_LAMBDA(const TeamMember &team) {
                            ScratchKey s_key(team.team_scratch(0), pow2);
                            ScratchIdx s_mem(team.team_scratch(0), pow2);
                            const int tid = team.team_rank();
                            const int tsize = team.team_size();
                            for(int idx = tid; idx < pow2; idx += tsize) {
                                if(idx < nm) {
                                    s_key(idx) = key(idx);
                                    s_mem(idx) = member(idx);
                                } else {
                                    s_key(idx) = {UINT64_MAX, UINT64_MAX};
                                    s_mem(idx) = -1;
                                }
                            }
                            team.team_barrier();
                            Morton128Less less{};
                            for(int k = 2; k <= pow2; k <<= 1) {
                                for(int j = k >> 1; j > 0; j >>= 1) {
                                    for(int i = tid; i < pow2; i += tsize) {
                                        const int ixj = i ^ j;
                                        if(ixj > i) {
                                            const bool asc = ((i & k) == 0);
                                            const int ma = s_mem(i), mb = s_mem(ixj);
                                            const bool a_lt_b = (ma >= 0 && mb < 0) ? true
                                                              : (ma < 0 && mb >= 0) ? false
                                                              : (ma < 0 && mb < 0) ? false
                                                              : less(s_key(i), s_key(ixj));
                                            const bool b_lt_a = (mb >= 0 && ma < 0) ? true
                                                              : (mb < 0 && ma >= 0) ? false
                                                              : (ma < 0 && mb < 0) ? false
                                                              : less(s_key(ixj), s_key(i));
                                            if(asc ? b_lt_a : a_lt_b) {
                                                const Morton128 tk = s_key(i); s_key(i) = s_key(ixj); s_key(ixj) = tk;
                                                s_mem(i) = mb; s_mem(ixj) = ma;
                                            }
                                        }
                                    }
                                    team.team_barrier();
                                }
                            }
                            for(int idx = tid; idx < nm; idx += tsize) {
                                key(idx) = s_key(idx);
                                member(idx) = s_mem(idx);
                            }
                        });
                    } else {
                        try {
                            Kokkos::Experimental::sort_by_key(ex, Kokkos::subview(key, std::make_pair(0, num_members)),
                                                              Kokkos::subview(member, std::make_pair(0, num_members)), Morton128Less{});
                        } catch(const std::bad_alloc &) {
                            throw SidxAllocationRefused((size_t)num_members * SIDX_SORT_BYTES_PER_MEMBER,
                                                        SIDX_MEM_DEVICE, 1);
                        }
                    }
                } else {
                    try {
                        Kokkos::Experimental::sort_by_key(ex, Kokkos::subview(key, std::make_pair(0, num_members)),
                                                          Kokkos::subview(member, std::make_pair(0, num_members)), Morton128Less{});
                    } catch(const std::bad_alloc &) {
                        throw SidxAllocationRefused((size_t)num_members * SIDX_SORT_BYTES_PER_MEMBER,
                                                    SIDX_MEM_HOST, 1);
                    }
                }
            }
        }
        /* 4. tiles: members inside the extent fill tiles from slot 0; the rest start at a fresh tile */
        const int n_inside = num_members - report->n_outside;
        const int tiles_inside = (n_inside + TILE_TARGET_SIZE - 1) / TILE_TARGET_SIZE;
        const int tiles_outside = (report->n_outside + TILE_TARGET_SIZE - 1) / TILE_TARGET_SIZE;
        const int ntiles = (tiles_inside + tiles_outside > 0) ? tiles_inside + tiles_outside : 1;
        const struct SidxBuildMemoryPlan plan = sidx_build_memory_plan(num_source, num_members, ntiles, maintained, presorted);
        if(!plan.fits) {throw std::runtime_error("index build: more members than one segment can index");}
        const int nslots = plan.nslots;
        const size_t n_folds = plan.shear_folds / sizeof(int);
        /* What the index keeps: on the device route allocated now and built in place; on the host route
         * already staged above, and copied once below. Acquire async_ghost_bvh AFTER sidx_alloc_kept
         * and hold a bvh_in_use lease across the build so allocator pressure retries can never trim
         * the pinned BVH upload buffers while this build still needs them. */
        struct SidxGhostBvhGuard {
            bool active = false;
            ~SidxGhostBvhGuard() {
                if(active) {
                    if(std::uncaught_exceptions()) {
                        try { Kokkos::fence("sidx_ghost_bvh_unwind"); } catch(...) {}
                    }
                    g_sidx_ghost_pool.bvh_in_use = false;
                    active = false;
                }
            }
        } ghost_bvh_guard;
        bool async_ghost_bvh = false;
        if(!kStageOnHost) {
            if(sidx_alloc_kept(seg, maintained, plan, report)) {return SIDX_ALLOCATION_REFUSED;}
            if constexpr (!kStageOnHost) {
                if(!maintained && !g_sidx_ghost_pool.bvh_in_use
                   && g_sidx_ghost_pool.ensure_bvh_upload((size_t)plan.nnodes, (size_t)ntiles)) {
                    g_sidx_ghost_pool.bvh_in_use = true;
                    ghost_bvh_guard.active = true;
                    async_ghost_bvh = true;
                }
            }
            p_tiles = seg->d_tiles; p_bvh = seg->d_bvh; p_pool = seg->d_pool; p_rows = seg->d_compact_xyzh;
            p_slot = seg->d_slot_of; p_folds = seg->d_shear_folds;
            /* the level schedule is kept by a maintained segment, borrowed from the ghost pool when
             * async_ghost_bvh is active, or taken as a working array otherwise */
            p_level = maintained ? (void *)seg->d_level_nodes
                    : (async_ghost_bvh ? (void *)g_sidx_ghost_pool.d_level_tmp
                                       : scratch.take(plan.level_nodes, "ngl_sidx_build_level_nodes"));
        }
        Kokkos::View<sfc_tile_t*, Mem, UV> tiles((sfc_tile_t *)p_tiles, (size_t)ntiles);
        Kokkos::View<tile_bvh_node_t*, Mem, UV> bvh((tile_bvh_node_t *)p_bvh, (size_t)plan.nnodes);
        Kokkos::View<int*, Mem, UV> pool((int *)p_pool, (size_t)nslots);
        Kokkos::View<double*, Mem, UV> rows((double *)p_rows, (size_t)nslots * SIDX_ROW_WIDTH);
        Kokkos::View<int*, Mem, UV> slot_of((int *)p_slot, n_slot_of);
        Kokkos::View<int*, Mem, UV> level_nodes((int *)p_level, (size_t)plan.nnodes);
        Kokkos::View<int*, Mem, UV> shear_folds((int *)p_folds, p_folds ? n_folds : 0);
        Kokkos::deep_copy(ex, pool, -1);
        if(n_slot_of) {Kokkos::deep_copy(ex, slot_of, -1);}
        /* One team per tile.  Each lane writes its member's row and pool slot and contributes its bounds; the
         * team joins them (SidxTileJoin) and one lane writes the tile, so the tile has a single writer.  The
         * counts the build reports are summed over the tiles the same way.  On the device at most one lane per
         * member (a team of TILE_TARGET_SIZE lanes); on the host one lane per team, since the tiles alone keep every thread busy there and a
         * team of host threads would only add a rendezvous per tile. */
        SidxBuildTally fold_tally;
        const auto fold = KOKKOS_LAMBDA(const typename Kokkos::TeamPolicy<Exec>::member_type &team, SidxBuildTally &c) {
            const int t = team.league_rank();
            const int k0 = (t < tiles_inside) ? t * TILE_TARGET_SIZE : n_inside + (t - tiles_inside) * TILE_TARGET_SIZE;
            const int k_end = (t < tiles_inside) ? n_inside : num_members;
            const int k1 = (k0 + TILE_TARGET_SIZE < k_end) ? k0 + TILE_TARGET_SIZE : k_end;
            struct SidxTileSummary sum;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, k0, (k1 > k0) ? k1 : k0), [&](int k, struct SidxTileSummary &b) {
                const int o = member(k), slot = t * TILE_TARGET_SIZE + (k - k0);
                struct SidxMember m;
                if(src.describe(o, policy, ti_ref, tables, growth, kernel_floor, m)) {
                    b.refused++;   /* its position or its motion cannot be bounded */
                    return;
                }
                if(!m.current) {b.not_current++;}
                double *row = &rows((size_t)slot * SIDX_ROW_WIDTH);
                row[0] = m.center[0]; row[1] = m.center[1]; row[2] = m.center[2]; row[3] = m.r; row[4] = m.r_drifted;
                pool(slot) = src.global(o);
                if(slot_of.extent(0) > 0) {slot_of(o) = slot;}
                if(shear_folds.extent(0) > 0) {
                    shear_folds(2 * (size_t)slot) = m.folds_up; shear_folds(2 * (size_t)slot + 1) = m.folds_down;
                }
                sidx_summary_add_member(b, m);
            }, SidxTileJoin(sum));
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                sfc_tile_t *tile = &tiles(t);
                tile->first = t * TILE_TARGET_SIZE; tile->count = (k1 > k0) ? k1 - k0 : 0; tile->bvh_leaf = -1;
                sidx_box_empty(tile);
                sidx_union_plain(tile, sum);
                tile->hw = sum.hw;
                c.refused += sum.refused; c.not_current += sum.not_current;
            });
        };
        const int fold_team = Kokkos::SpaceAccessibility<Exec, Kokkos::HostSpace>::accessible ? 1 : TILE_TARGET_SIZE;
        Kokkos::parallel_reduce("sidx_build_fold", Kokkos::TeamPolicy<Exec>(ex, ntiles, fold_team),
                                fold, Kokkos::Sum<SidxBuildTally>(fold_tally));
        gizmo_gpu_check_last_error("sidx_build_fold", ntiles);
        /* whether every member was already at ti_ref, and any member the fold could not bound */
        report->all_current = (fold_tally.not_current == 0);
        if(fold_tally.refused > 0) {report->refused = 1; sidx_segment_free(seg); return SIDX_REFUSED_MEMBER;}
        /* 5. Keep the host shape alive through the ordered level launches.
         * Acquire scratch leaf_of_tile BEFORE host_side.take() so kStageOnHost=true
         * maintains strict LIFO mymalloc ordering on both normal exit and unwind.
         * For non-maintained device ghost segments backed by the persistent pinned upload
         * pool, the copies and level kernels stay async on `ex` with zero trailing fence. */
        Kokkos::View<int*, Mem, UV> bvh_level_nodes = level_nodes;
        Kokkos::View<int*, Mem, UV> leaf_of_tile(
            async_ghost_bvh ? g_sidx_ghost_pool.d_leaf_tmp : (int *)scratch.take(plan.leaf_of_tile, "ngl_sidx_build_leaf_of_tile"),
            (size_t)ntiles);
        SidxBvhShape shape;
        SidxScratch<true> host_side;
        sidx_bvh_shape(shape, plan, host_side.take(plan.bvh_shape, "ngl_sidx_build_bvh_shape"));
        double looseness = 0;
        try {
            if constexpr (!kStageOnHost) {
                if(async_ghost_bvh) {
                    memcpy(g_sidx_ghost_pool.h_bvh_pin, shape.nodes, (size_t)shape.nnodes * sizeof(tile_bvh_node_t));
                    memcpy(g_sidx_ghost_pool.h_level_pin, shape.level_nodes, (size_t)shape.nnodes * sizeof(int));
                    memcpy(g_sidx_ghost_pool.h_leaf_pin, shape.leaf_of_tile, (size_t)ntiles * sizeof(int));
                    Kokkos::deep_copy(ex, bvh, Kokkos::View<const tile_bvh_node_t*, GIZMO_KOKKOS_PINNED_HOST_SPACE, UV>(g_sidx_ghost_pool.h_bvh_pin, (size_t)shape.nnodes));
                    Kokkos::deep_copy(ex, bvh_level_nodes, Kokkos::View<const int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, UV>(g_sidx_ghost_pool.h_level_pin, (size_t)shape.nnodes));
                    Kokkos::deep_copy(ex, leaf_of_tile, Kokkos::View<const int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, UV>(g_sidx_ghost_pool.h_leaf_pin, (size_t)ntiles));
                } else {
                    Kokkos::deep_copy(ex, bvh, Kokkos::View<const tile_bvh_node_t*, Kokkos::HostSpace, UV>(shape.nodes, (size_t)shape.nnodes));
                    Kokkos::deep_copy(ex, bvh_level_nodes, Kokkos::View<const int*, Kokkos::HostSpace, UV>(shape.level_nodes, (size_t)shape.nnodes));
                    Kokkos::deep_copy(ex, leaf_of_tile, Kokkos::View<const int*, Kokkos::HostSpace, UV>(shape.leaf_of_tile, (size_t)ntiles));
                }
            } else {
                Kokkos::deep_copy(ex, bvh, Kokkos::View<const tile_bvh_node_t*, Kokkos::HostSpace, UV>(shape.nodes, (size_t)shape.nnodes));
                Kokkos::deep_copy(ex, bvh_level_nodes, Kokkos::View<const int*, Kokkos::HostSpace, UV>(shape.level_nodes, (size_t)shape.nnodes));
                Kokkos::deep_copy(ex, leaf_of_tile, Kokkos::View<const int*, Kokkos::HostSpace, UV>(shape.leaf_of_tile, (size_t)ntiles));
            }
            Kokkos::parallel_for("sidx_build_tile_leaf", Kokkos::RangePolicy<Exec>(ex, 0, ntiles), KOKKOS_LAMBDA(int t) {
                tiles(t).bvh_leaf = leaf_of_tile(t);
            });
            for(int L = 0; L < shape.nlevels; L++) {
                Kokkos::parallel_for("sidx_build_bvh_level",
                    Kokkos::RangePolicy<Exec>(ex, shape.level_offsets[L], shape.level_offsets[L + 1]),
                    KOKKOS_LAMBDA(int q) {
                        tile_bvh_node_t *node = &bvh(bvh_level_nodes(q));
                        if(node->left < 0) {sidx_union_plain(node, tiles(-(node->left + 1)));}
                        else {sidx_union_plain(node, bvh(node->left)); sidx_union_plain(node, bvh(node->right));}
                    });
            }
            if(maintained) {
                Kokkos::parallel_reduce("sidx_build_looseness", Kokkos::RangePolicy<Exec>(ex, 0, ntiles),
                                        KOKKOS_LAMBDA(int t, double &w) {const double x = sidx_tile_looseness(tiles(t)); if(x > w) {w = x;}},
                                        Kokkos::Max<double>(looseness));
            } else if(!async_ghost_bvh) {
                ex.fence("sidx_build_bvh");
            }
            gizmo_gpu_check_last_error("sidx_build_bvh_level", shape.nlevels);
        } catch(...) {
            ex.fence("sidx_bvh_shape_recover");
            throw;
        }
        host_side.release_to(0);
        /* The build's transients go now; on the host route, before the index is allocated on the device and
         * the stage copied to it once (the stage goes when this returns). */
        scratch.release_to(transients, /*complete=*/true);
        if(kStageOnHost) {
            if(sidx_alloc_kept(seg, maintained, plan, report)) {return SIDX_ALLOCATION_REFUSED;}
            const Kokkos::DefaultExecutionSpace dev_ex;
            Kokkos::deep_copy(dev_ex, Kokkos::View<sfc_tile_t*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(seg->d_tiles, (size_t)ntiles), tiles);
            Kokkos::deep_copy(dev_ex, Kokkos::View<tile_bvh_node_t*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(seg->d_bvh, (size_t)shape.nnodes), bvh);
            Kokkos::deep_copy(dev_ex, Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(seg->d_pool, (size_t)nslots), pool);
            Kokkos::deep_copy(dev_ex, Kokkos::View<double*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(seg->d_compact_xyzh, (size_t)nslots * SIDX_ROW_WIDTH), rows);
            if(maintained) {
                Kokkos::deep_copy(dev_ex, Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(seg->d_slot_of, n_slot_of), slot_of);
                Kokkos::deep_copy(dev_ex, Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(seg->d_level_nodes, (size_t)shape.nnodes), level_nodes);
            }
            if(seg->d_shear_folds) {
                Kokkos::deep_copy(dev_ex, Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, UV>(seg->d_shear_folds, n_folds), shear_folds);
            }
            dev_ex.fence();
        }
        if(maintained) {
            memcpy(seg->h_level_offsets, shape.level_offsets, (size_t)(shape.nlevels + 1) * sizeof(int));
            *seg->looseness = looseness;
            seg->nlevels = shape.nlevels;
        }
        seg->ntiles = ntiles;
        seg->bvh_nnodes = shape.nnodes;
        seg->bvh_root = shape.nnodes - 1;
        seg->num_pool = nslots;
        seg->source_base = src.base;
        seg->source_count = num_source;
    } catch(const SidxAllocationRefused &e) {
        report->bytes_failed = e.bytes; report->failed_memory = e.memory; report->failed_estimated = e.estimated;
        sidx_segment_free(seg);
        return SIDX_ALLOCATION_REFUSED;
    } catch(const std::exception &e) {
        /* A failure inside the sort (whose own working space Kokkos allocates) or a copy: not known to be
         * memory, so not retried elsewhere.  Its own text says what. */
        snprintf(report->failure, sizeof(report->failure), "%s", e.what());
        sidx_segment_free(seg);
        return SIDX_FAILED;
    }
    return SIDX_BUILT;
}

/* Where a build runs: on the host, its working space in the memory arena, the segment then copied to the
 * device once; or on the device, built in place -- the rank's own particles read where they live (the
 * particle storage is shared with the device). Non-native imports can use compact records. */
enum SidxBuildRoute {SIDX_ROUTE_HOST = 0, SIDX_ROUTE_DEVICE = 1};

/* The shapes of build whose device cost differs: the rank's own members already in order (no keys, no sort),
 * the rank's own members sorted, and the imported members sorted. */
enum SidxBuildShape {SIDX_SHAPE_OWNED_PRESORTED = 0, SIDX_SHAPE_OWNED_SORTED = 1, SIDX_SHAPE_IMPORTED = 2};

/* The size from which a build of each shape takes the device route, in the units sidx_member_bound gives:
 * gas cells for the gas index over the rank's own particles, else the particles in the source (for an
 * imported segment, every particle in the ghost range).  Each is a spatial-index offload count, resolved from
 * the parameter file (gizmo_gpu_offload_min_count, core/begrun.cc, which also gives what they were measured at). */
static int sidx_device_route_takes(int shape, int members)
{
    switch(shape) {
        case SIDX_SHAPE_OWNED_PRESORTED: return gizmo_gpu_offload_takes(GPU_OFFLOAD_SIDX_OWNED_PRESORTED, members);
        case SIDX_SHAPE_OWNED_SORTED:    return gizmo_gpu_offload_takes(GPU_OFFLOAD_SIDX_OWNED_SORTED, members);
        default:
            if(gizmo_particle_storage_device_reads_in_place() && !gizmo_gpu_default_space_is_host()) {
                if(!gizmo_gpu_memory_is_host_coherent() && members > 0
                   && All.GPUParticleLoopOffloadMinCount != INT_MAX) {return 1;}
                if(members >= 512 && gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, members)) {return 1;}
            }
            return gizmo_gpu_offload_takes(GPU_OFFLOAD_SIDX_IMPORTED, members);
    }
}

/* The share of the device's free memory a build may plan on: ranks sharing a device allocate between the query
 * and the build.  The projection does not count the particle storage, which the device route reads where it lives
 * and whose placement is decided where it is allocated (gpu_particles_arena). */
static constexpr double SIDX_DEVICE_FREE_FRACTION = 0.8;

/* At most how many members a build of src has, without reading a particle: for the gas index over all of the
 * rank's own particles, its gas cells -- the gas block, and any grains promoted to gas since it was last
 * rearranged (an import never changes N_gas; split and spawned gas cells are folded in by the rearrangement
 * that follows them, before any build) -- which is close enough to size a build by; else the particles in the
 * source, which is not. */
static struct SidxMemberBound sidx_member_bound(const struct SidxParticleSource &src)
{
    if(src.P == P && src.type_bitmask == 1 && src.base == 0 && src.count == src.owned_end) {
        long long gas = N_gas;
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
        gas += Grains_promoted;
#endif
        return {(gas < src.count) ? (int)gas : src.count, 1};
    }
    return {src.count, 0};
}

/* The device route's peak in device memory: while sorting, the working space, the sort's own and the records;
 * after it, the working space, the records and the kept segment. */
static size_t sidx_device_route_peak(const struct SidxBuildMemoryPlan &m, int num_members, int maintained, int presorted,
                                     int imported)
{
    const size_t records = imported ? m.record_rows + m.record_types + m.record_states : 0;
    const size_t working = m.members + m.keys + records;
    const size_t sorting = working + (presorted ? 0 : (size_t)num_members * SIDX_SORT_BYTES_PER_MEMBER);
    const size_t building = working + m.leaf_of_tile + (maintained ? 0 : m.level_nodes) + sidx_kept_device_bytes(m, maintained);
    return (sorting > building) ? sorting : building;
}

/* The route a build takes: the device route when there is a device apart from the host, the source is the
 * particle storage the device shares (the device route reads members where they live, so never an array of a
 * caller's own), the build is of a size at which that route is the faster, its projected peak fits the device's
 * free memory, and the drift tables are on the device; otherwise the host route.  O(1); below the size, no query
 * of the device at all.  An unknown free memory does not refuse the route: a refused allocation then sends the
 * build to the host. */
static int sidx_build_route(const struct SidxParticleSource &src, int maintained, int presorted)
{
    if(std::is_same<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>::value) {return SIDX_ROUTE_HOST;}
    if(src.P != P || (!src.exact && !gizmo_particle_storage_device_reads_in_place())) {return SIDX_ROUTE_HOST;}
    const int shape = src.exact ? SIDX_SHAPE_IMPORTED : (presorted ? SIDX_SHAPE_OWNED_PRESORTED : SIDX_SHAPE_OWNED_SORTED);
    const int members = sidx_member_bound(src).count;
    if(!sidx_device_route_takes(shape, members)) {return SIDX_ROUTE_HOST;}
    const struct SidxBuildMemoryPlan m = sidx_build_memory_plan(src.count, members, sidx_tiles_bound(members), maintained, presorted);
    if(!m.fits) {return SIDX_ROUTE_HOST;}
    const bool stage_records = src.exact && !gizmo_particle_storage_device_reads_in_place();
    if(!gizmo_device_has_room(sidx_device_route_peak(m, members, maintained, presorted, stage_records), SIDX_DEVICE_FREE_FRACTION)) {
        return SIDX_ROUTE_HOST;
    }
    gx_walk_drift_tables_refresh();
    return g_walk_drift_tables_ok ? SIDX_ROUTE_DEVICE : SIDX_ROUTE_HOST;
}

/* Whether the host route has room for a build of src: its peak in the memory arena -- the staged segment, the
 * working space and the BVH shape, held together -- and, where the device's free memory is known, all of that
 * memory still covers the segment it keeps (which the host route places on the device too; no margin here,
 * since a no is final).  A projection only; every request the build makes is checked again when it is made. */
static int sidx_host_route_fits(const struct SidxParticleSource &src, int maintained, int presorted)
{
    const int members = sidx_member_bound(src).count;
    const struct SidxBuildMemoryPlan m = sidx_build_memory_plan(src.count, members, sidx_tiles_bound(members), maintained, presorted);
    if(!m.fits) {return 0;}
    if(!std::is_same<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>::value &&
       !gizmo_device_has_room(sidx_kept_device_bytes(m, maintained), 1.0)) {return 0;}
    const size_t always[] = {m.tiles, m.bvh, m.pool, m.rows, m.level_nodes, m.members, m.leaf_of_tile, m.bvh_shape};
    const size_t when_sized[] = {m.slot_of, m.shear_folds, m.keys};
    size_t bytes = 0; int blocks = 0;
    for(size_t b : always) {bytes += gizmo_mymalloc_rounded_size(b); blocks++;}
    for(size_t b : when_sized) {if(b > 0) {bytes += gizmo_mymalloc_rounded_size(b); blocks++;}}
    return gizmo_alloc_fits_this_rank(bytes, blocks);
}

/* One attempt to build seg over src on one route.  On return nothing it took is held but, on SIDX_BUILT,
 * the segment. */
static int sidx_build_attempt(int route, const struct SidxParticleSource &src, mode_b_radius_policy_t policy,
                              integertime ti_ref, const struct DriftKickTableView &host_tables,
                              const struct SidxKeyFrame &frame, int maintained, int presorted,
                              gpu_index_segment_t *seg, struct SidxBuildReport *report)
{
    *report = SidxBuildReport{};
    if(route == SIDX_ROUTE_HOST) {
        return sidx_build_segment<Kokkos::DefaultHostExecutionSpace, true>(src, policy, ti_ref, host_tables, frame,
                                                                           maintained, presorted, seg, report);
    }
    const struct DriftKickTableView device_tables = g_walk_drift_tables;   /* refreshed when the route was chosen */
    if(!src.exact || (gizmo_particle_storage_device_reads_in_place() && src.P == P)) {
        return sidx_build_segment<Kokkos::DefaultExecutionSpace, false>(src, policy, ti_ref, device_tables, frame,
                                                                        maintained, presorted, seg, report);
    }
    /* the imported particles (the exact source) */
    try {
        struct SidxGhostRecords records;
        if(records.pack(src, policy, ti_ref, host_tables, report)) {return SIDX_ALLOCATION_REFUSED;}
        return sidx_build_segment<Kokkos::DefaultExecutionSpace, false>(records.source(), policy, ti_ref, device_tables, frame,
                                                                        maintained, presorted, seg, report);
    } catch(const std::exception &e) {
        snprintf(report->failure, sizeof(report->failure), "%s", e.what());
        return SIDX_FAILED;
    }
}

/* Build seg over the members of src, described at the current time, on the route sidx_build_route chooses.
 * A device build refused for memory, and only that, is tried once on the host, when the host route has room
 * and this rank has not already asked to stop.  maintained: the segment will be kept and raised, so it keeps
 * what raises need and registers its source range with the dirty tracker.  Returns SIDX_BUILT; otherwise the
 * segment is left invalid and the controlled stop has been requested here, naming the cause. */
static int sidx_build_segment_now(const struct SidxParticleSource &src, int maintained, int presorted,
                                  mode_b_radius_policy_t radius_policy, const char *caller_label,
                                  gpu_index_segment_t *seg, struct SidxBuildReport *report)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();

#if defined(BOX_PERIODIC)
    /* Hard guard on the box lengths the wrap depends on.  The device predicates
     * image through the canonical macros, which read the boxSize_ and boxHalf_
     * lengths from
     * this TU's AllDeviceMirror; if that mirror is unsynced they read zero,
     * every wrapped separation collapses, the per-axis prunes go dead and the
     * BVH silently degenerates into an exhaustive scan.  Fail loud at the call
     * site so a regression in the mirror sync can never quietly cost the index.
     * (Previously this checked the per-axis flags/box_sizes copies; those are
     * gone with that API, but the failure mode belongs to the globals and is
     * unchanged, so the guard now reads them directly.) */
    {
        const double box_len[3] = { boxSize_X, boxSize_Y, boxSize_Z };
        const int    wraps[3]   = { TILE_PERIODIC_X, TILE_PERIODIC_Y, TILE_PERIODIC_Z };
        for(int k = 0; k < 3; k++) {
            if(wraps[k] && !(box_len[k] > 0.0)) {
                printf("spatial index build: axis %d is periodic but its box length is %g "
                       "(caller='%s'). Likely cause: this TU's AllDeviceMirror not synced from "
                       "host All. Confirm gizmo_gpu_sync_all() has run for this timestep.\n",
                       k, box_len[k], caller_label ? caller_label : "?");
                fflush(stdout);
                endrun(913004);
            }
        }
    }
#endif
    const integertime ti_ref = gizmo_host_ti_current();
    const struct DriftKickTableView host_tables = drift_kick_table_view_host();
    /* The extent keys are measured against: the box when periodic (every image lies inside it), else the
     * padded extent of the last domain decomposition. */
    struct SidxKeyFrame frame;
#if defined(BOX_PERIODIC)
    frame.corner[0] = frame.corner[1] = frame.corner[2] = 0.0;
    frame.len = DMAX(boxSize_X, DMAX(boxSize_Y, boxSize_Z));
#else
    for(int k = 0; k < 3; k++) {frame.corner[k] = DomainCorner[k];}
    frame.len = DomainLen;
#endif
    const int route = sidx_build_route(src, maintained, presorted);
    int rc = sidx_build_attempt(route, src, radius_policy, ti_ref, host_tables, frame, maintained, presorted, seg, report);
    /* A device build refused an allocation is tried on the host -- unless what was refused is the segment
     * itself, which every route needs, or the host route has no room, or a stop is already asked. */
    const struct SidxBuildReport first = *report;
    const char *no_retry = NULL;
    int retried = 0;
    if(rc == SIDX_ALLOCATION_REFUSED && route == SIDX_ROUTE_DEVICE) {
        if(first.failed_kept) {no_retry = "what was refused is the index itself, which the host route needs too";}
        else if(!sidx_host_route_fits(src, maintained, presorted)) {no_retry = "the host route has no room (the memory arena, or the device for the index it keeps)";}
        else if(gizmo_controlled_stop_local_reason()) {no_retry = "a stop is already requested";}
        else {
            retried = 1;
            rc = sidx_build_attempt(SIDX_ROUTE_HOST, src, radius_policy, ti_ref, host_tables, frame, maintained, presorted, seg, report);
        }
    }
    if(rc != SIDX_BUILT) {
        char msg[520], earlier[200] = "";
        const char *who = caller_label ? caller_label : "?";
        const char *where = retried ? "on the host route (after the device route)" : (route == SIDX_ROUTE_DEVICE ? "on the device route" : "on the host route");
        if(retried) {snprintf(earlier, sizeof(earlier), "; the device route had been refused %s%.1f MB of %s", first.failed_estimated ? "about " : "",
                              (double)first.bytes_failed / (1024.0 * 1024.0), sidx_memory_name(first.failed_memory));}
        else if(no_retry) {snprintf(earlier, sizeof(earlier), "; not tried on the host route: %s", no_retry);}
        if(rc == SIDX_REFUSED_MEMBER) {
            snprintf(msg, sizeof(msg), "spatial index build (caller '%s') %s: a member's clock is outside [0, now] or its "
                     "position or velocity is not finite, so no search can bound where it is%s; spatial index left unbuilt", who, where, earlier);
            gizmo_request_controlled_stop(7740, msg, __FILE__, __LINE__, __FUNCTION__);
        } else if(rc == SIDX_ALLOCATION_REFUSED) {
            snprintf(msg, sizeof(msg), "spatial index build (caller '%s'): %s was refused %s%.1f MB of %s for %d particles%s; "
                     "spatial index left unbuilt", who, where, report->failed_estimated ? "about " : "", (double)report->bytes_failed / (1024.0 * 1024.0),
                     sidx_memory_name(report->failed_memory), src.count, earlier);
            gizmo_request_controlled_stop(7712, msg, __FILE__, __LINE__, __FUNCTION__);
        } else {
            snprintf(msg, sizeof(msg), "spatial index build (caller '%s'): the build %s failed (%s) for %d particles%s; "
                     "spatial index left unbuilt", who, where, report->failure, src.count, earlier);
            gizmo_request_controlled_stop(7712, msg, __FILE__, __LINE__, __FUNCTION__);
        }
        return rc;
    }
    /* A member of the rank's own outside the extent the domain was built on: the next step decomposes
     * (the drift latch), and meanwhile its own tile bounds it exactly. */
    if(report->n_outside_owned > 0) {DomainExtentOutgrownLocal = 1;}

    seg->ti_ref = ti_ref;
    seg->rows_are_positions = report->all_current;
    seg->rebuild_needed = 0;
    seg->valid = 1;
    /* Register the source range with the dirty tracker. The rows were written from
     * the live P[] under this index's radius policy, and nothing between there and
     * here can mutate it, so the range starts clean: the first refresh would
     * recompute values it already holds. */
    if(maintained) {
        /* Rows are computed from positions and radii; a lost member arrives as an all-fields mark. */
        seg->dirty_handle = gpu_dirty_tracker_register(src.base, src.count, 1, GPU_DIRTY_FIELD_SPATIAL, 0);
        if(seg->dirty_handle < 0) {seg->rebuild_needed = 1;}   /* untracked, it cannot be kept: rebuilt on its next use */
    }
    return SIDX_BUILT;
}

/* Single-kernel fused device builder for small non-maintained exact ghost segments (num_source <= 1024).
 * Replaces 8-12 launches + 3 blocking fences with 1 TeamPolicy(1, nthr, 32) launch + 0 intermediate fences.
 * Leaves seg->valid = 0 until caller drains status_out_dev[0..3] ({refused, not_current, ntiles, nnodes})
 * at its end-of-build fence; caller walks seg via explicit root=0 call-local SidxSegmentView and owns an
 * unwind guard that fences before sidx_segment_free(seg) on any early exit. */
union alignas(alignof(Morton128)) SidxLdsKeyOrScan {
    Morton128 key;
    int scan;
};

static bool sidx_try_build_ghost_small_fused_async(const struct SidxParticleSource &src,
                                                   mode_b_radius_policy_t policy,
                                                   integertime ti_ref,
                                                   const char *caller_label,
                                                   gpu_index_segment_t *seg,
                                                   int *status_out_dev)
{
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    using Exec = Kokkos::DefaultExecutionSpace;
    if constexpr (Kokkos::SpaceAccessibility<Exec, Kokkos::HostSpace>::accessible) {
        (void)src; (void)policy; (void)ti_ref; (void)caller_label; (void)seg; (void)status_out_dev;
        return false;
    } else {
        if(!status_out_dev || !seg || !src.exact || src.count <= 0 || src.count > 2048
           || src.P != P || !gizmo_particle_storage_device_reads_in_place()
           || gizmo_gpu_default_space_is_host()) {
            return false;
        }
        if(!sidx_device_route_takes(SIDX_SHAPE_IMPORTED, src.count)) {return false;}
        gx_walk_drift_tables_refresh();
        if(!g_walk_drift_tables_ok) {return false;}
        GIZMO_GPU_ENSURE_ALL_FRESH();
#if defined(BOX_PERIODIC)
        {
            const double box_len[3] = { boxSize_X, boxSize_Y, boxSize_Z };
            const int    wraps[3]   = { TILE_PERIODIC_X, TILE_PERIODIC_Y, TILE_PERIODIC_Z };
            for(int k = 0; k < 3; k++) {
                if(wraps[k] && !(box_len[k] > 0.0)) {
                    printf("spatial index build: axis %d is periodic but its box length is %g "
                           "(caller='%s'). Likely cause: this TU's AllDeviceMirror not synced from "
                           "host All. Confirm gizmo_gpu_sync_all() has run for this timestep.\n",
                           k, box_len[k], caller_label ? caller_label : "?");
                    fflush(stdout);
                    endrun(913004);
                }
            }
        }
#else
        (void)caller_label;
#endif
        struct SidxKeyFrame frame;
#if defined(BOX_PERIODIC)
        frame.corner[0] = frame.corner[1] = frame.corner[2] = 0.0;
        frame.len = DMAX(boxSize_X, DMAX(boxSize_Y, boxSize_Z));
#else
        for(int k = 0; k < 3; k++) {frame.corner[k] = DomainCorner[k];}
        frame.len = DomainLen;
#endif
        const int num_source = src.count;
        int pow2 = 1;
        while(pow2 < num_source) {pow2 <<= 1;}
        const int max_ntiles = sidx_tiles_bound(num_source);
        const struct SidxBuildMemoryPlan plan = sidx_build_memory_plan(num_source, num_source, max_ntiles,
                                                                       /*maintained=*/0, /*presorted=*/0);
        if(!plan.fits || max_ntiles > 33) {return false;}

        using UV = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        using ScratchSlot = Kokkos::View<SidxLdsKeyOrScan *, typename Exec::scratch_memory_space, UV>;
        using ScratchInt = Kokkos::View<int *, typename Exec::scratch_memory_space, UV>;
        using TeamMember = typename Kokkos::TeamPolicy<Exec>::member_type;
        const size_t shmem_bytes =
            ScratchSlot::shmem_size(pow2)
            + ScratchInt::shmem_size(pow2)
            + ScratchInt::shmem_size(65)
            + ScratchInt::shmem_size(65)
            + ScratchInt::shmem_size(16)
            + ScratchInt::shmem_size(8);

        const Exec ex;
        const struct DriftKickTableView tables = g_walk_drift_tables;
        const double growth = kernel_radius_drift_max_growth_factor();
        const double kernel_floor = All.MinKernelRadius;
        struct SidxBuildReport report{};
        if(sidx_alloc_kept(seg, /*maintained=*/0, plan, &report) != 0) {
            return false;
        }
        struct FusedSegOwnerGuard {
            gpu_index_segment_t *s;
            bool committed = false;
            bool launched = false;
            ~FusedSegOwnerGuard() {
                if(!committed) {
                    if(launched) {
                        try { Kokkos::DefaultExecutionSpace().fence("sidx_ghost_small_unwind"); }
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "sidx_try_build_ghost_small_fused_async: unwind fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                    }
                    sidx_segment_free(s);
                }
            }
        } seg_owner{seg, false, false};
        sfc_tile_t *const d_tiles = seg->d_tiles;
        tile_bvh_node_t *const d_bvh = seg->d_bvh;
        int *const d_pool = seg->d_pool;
        double *const d_rows = seg->d_compact_xyzh;

        const auto fused_kernel = KOKKOS_LAMBDA(const TeamMember &team) {
            ScratchSlot s_slot(team.team_scratch(0), pow2);
            ScratchInt s_member(team.team_scratch(0), pow2);
            ScratchInt s_q_t0(team.team_scratch(0), 65);
            ScratchInt s_q_t1(team.team_scratch(0), 65);
            ScratchInt s_lvl_off(team.team_scratch(0), 16);
            ScratchInt s_meta(team.team_scratch(0), 8); /* [0]=nm,[1]=n_out,[2]=refused,[3]=not_cur,[4]=ntiles,[5]=nnodes,[6]=nlevels,[7]=unused */

            /* 1. Compact members in source order (zero all padded lanes [num_source..pow2)). */
            const int n_blks_p2 = (pow2 + TILE_TARGET_SIZE - 1) / TILE_TARGET_SIZE;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_blks_p2), [&](int blk) {
                Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, TILE_TARGET_SIZE), [&](int vl) {
                    const int i = blk * TILE_TARGET_SIZE + vl;
                    if(i < pow2) {
                        s_slot(i) = SidxLdsKeyOrScan{};
                        s_slot(i).scan = (i < num_source && src.is_member(i)) ? 1 : 0;
                    }
                });
            });
            team.team_barrier();
            for(int stride = 1; stride < pow2; stride <<= 1) {
                const int pairs = pow2 / (2 * stride);
                const int p_blks = (pairs + TILE_TARGET_SIZE - 1) / TILE_TARGET_SIZE;
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, p_blks), [&](int blk) {
                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, TILE_TARGET_SIZE), [&](int vl) {
                        const int j = blk * TILE_TARGET_SIZE + vl;
                        if(j < pairs) {
                            const int idx = (j + 1) * 2 * stride - 1;
                            s_slot(idx).scan += s_slot(idx - stride).scan;
                        }
                    });
                });
                team.team_barrier();
            }
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                s_meta(0) = s_slot(pow2 - 1).scan;
                s_slot(pow2 - 1).scan = 0;
                s_meta(1) = 0;
                s_meta(2) = 0;
                s_meta(3) = 0;
                s_meta(6) = 0;
            });
            team.team_barrier();
            for(int stride = pow2 >> 1; stride >= 1; stride >>= 1) {
                const int pairs = pow2 / (2 * stride);
                const int p_blks = (pairs + TILE_TARGET_SIZE - 1) / TILE_TARGET_SIZE;
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, p_blks), [&](int blk) {
                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, TILE_TARGET_SIZE), [&](int vl) {
                        const int j = blk * TILE_TARGET_SIZE + vl;
                        if(j < pairs) {
                            const int idx = (j + 1) * 2 * stride - 1;
                            const int t = s_slot(idx - stride).scan;
                            s_slot(idx - stride).scan = s_slot(idx).scan;
                            s_slot(idx).scan += t;
                        }
                    });
                });
                team.team_barrier();
            }
            const int n_blks_src = (num_source + TILE_TARGET_SIZE - 1) / TILE_TARGET_SIZE;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_blks_src), [&](int blk) {
                Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, TILE_TARGET_SIZE), [&](int vl) {
                    const int i = blk * TILE_TARGET_SIZE + vl;
                    if(i < num_source && src.is_member(i)) {
                        s_member(s_slot(i).scan) = i;
                    }
                });
            });
            team.team_barrier();

            /* 2. Keys + bitonic sort (exact skip_sort threshold nm <= 4*TILE_TARGET_SIZE). */
            const int nm = s_meta(0);
            const bool do_sort = (nm > 4 * TILE_TARGET_SIZE);
            if(do_sort) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_blks_p2), [&](int blk) {
                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, TILE_TARGET_SIZE), [&](int vl) {
                        const int i = blk * TILE_TARGET_SIZE + vl;
                        if(i < nm) {
                            const int o = s_member(i);
                            double center[3], hw = 0.0, image[3], box_hw;
                            int current = 0, folds_up = 0, folds_down = 0;
                            if(src.position(o, ti_ref, tables, center, &hw, &current)) {
                                Kokkos::atomic_inc(&s_meta(2));
                                s_slot(i).key = {0ULL, 0ULL};
                            } else {
                                sidx_member_image(center, hw, image, &box_hw, &folds_up, &folds_down);
                                const Morton128 key = sidx_member_key(image, frame);
                                s_slot(i).key = key;
                                if(key.hi & SIDX_KEY_OUTSIDE) {Kokkos::atomic_inc(&s_meta(1));}
                            }
                        } else if(i < pow2) {
                            s_slot(i).key = {UINT64_MAX, UINT64_MAX};
                            s_member(i) = -1;
                        }
                    });
                });
                team.team_barrier();
                if(s_meta(2) == 0 && pow2 > 1) {
                    Morton128Less less{};
                    for(int k = 2; k <= pow2; k <<= 1) {
                        for(int j = k >> 1; j > 0; j >>= 1) {
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_blks_p2), [&](int blk) {
                                Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, TILE_TARGET_SIZE), [&](int vl) {
                                    const int i = blk * TILE_TARGET_SIZE + vl;
                                    if(i < pow2) {
                                        const int ixj = i ^ j;
                                        if(ixj > i) {
                                            const bool asc = ((i & k) == 0);
                                            const int ma = s_member(i), mb = s_member(ixj);
                                            const bool a_lt_b = (ma >= 0 && mb < 0) ? true
                                                              : (ma < 0 && mb >= 0) ? false
                                                              : (ma < 0 && mb < 0) ? false
                                                              : less(s_slot(i).key, s_slot(ixj).key);
                                            const bool b_lt_a = (mb >= 0 && ma < 0) ? true
                                                              : (mb < 0 && ma >= 0) ? false
                                                              : (ma < 0 && mb < 0) ? false
                                                              : less(s_slot(ixj).key, s_slot(i).key);
                                            if(asc ? b_lt_a : a_lt_b) {
                                                const Morton128 tk = s_slot(i).key; s_slot(i).key = s_slot(ixj).key; s_slot(ixj).key = tk;
                                                s_member(i) = mb; s_member(ixj) = ma;
                                            }
                                        }
                                    }
                                });
                            });
                            team.team_barrier();
                        }
                    }
                }
            }

            /* 3. Tile layout (exact inside/outside split) & ThreadVectorRange fold with SidxTileJoin. */
            const int n_outside = do_sort ? s_meta(1) : 0;
            const int n_inside = nm - n_outside;
            const int tiles_inside = (n_inside + TILE_TARGET_SIZE - 1) / TILE_TARGET_SIZE;
            const int tiles_outside = (n_outside + TILE_TARGET_SIZE - 1) / TILE_TARGET_SIZE;
            const int ntiles = (tiles_inside + tiles_outside > 0) ? (tiles_inside + tiles_outside) : 1;
            const int nnodes = 2 * ntiles - 1;

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ntiles), [&](int t) {
                Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, TILE_TARGET_SIZE), [&](int d) {
                    d_pool[t * TILE_TARGET_SIZE + d] = -1;
                });
            });
            team.team_barrier();

            if(s_meta(2) == 0) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ntiles), [&](int t) {
                    const int k0 = (t < tiles_inside) ? t * TILE_TARGET_SIZE : n_inside + (t - tiles_inside) * TILE_TARGET_SIZE;
                    const int k_end = (t < tiles_inside) ? n_inside : nm;
                    const int k1 = (k0 + TILE_TARGET_SIZE < k_end) ? k0 + TILE_TARGET_SIZE : k_end;
                    const int cnt = (k1 > k0) ? (k1 - k0) : 0;
                    struct SidxTileSummary sum;
                    Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(team, cnt), [&](int d, struct SidxTileSummary &b) {
                        const int k = k0 + d;
                        const int o = s_member(k);
                        const int slot = t * TILE_TARGET_SIZE + d;
                        struct SidxMember m;
                        if(src.describe(o, policy, ti_ref, tables, growth, kernel_floor, m)) {
                            b.refused++;
                            return;
                        }
                        if(!m.current) {b.not_current++;}
                        double *row = &d_rows[(size_t)slot * SIDX_ROW_WIDTH];
                        row[0] = m.center[0]; row[1] = m.center[1]; row[2] = m.center[2];
                        row[3] = m.r; row[4] = m.r_drifted;
                        d_pool[slot] = src.global(o);
                        sidx_summary_add_member(b, m);
                    }, SidxTileJoin(sum));
                    Kokkos::single(Kokkos::PerThread(team), [&]() {
                        sfc_tile_t *tile = &d_tiles[t];
                        tile->first = t * TILE_TARGET_SIZE;
                        tile->count = cnt;
                        tile->bvh_leaf = -1;
                        sidx_box_empty(tile);
                        sidx_union_plain(tile, sum);
                        tile->hw = sum.hw;
                        if(sum.refused > 0) {Kokkos::atomic_add(&s_meta(2), sum.refused);}
                        if(sum.not_current > 0) {Kokkos::atomic_add(&s_meta(3), sum.not_current);}
                    });
                });
            }
            team.team_barrier();

            /* 4. Root-at-0 midpoint-split BVH (exact same tree topology & traversal order as sidx_bvh_shape_recursive). */
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                if(s_meta(2) > 0 || s_meta(3) > 0) {
                    sidx_box_empty(&d_bvh[0]);
                    d_bvh[0].left = -1;
                    d_bvh[0].right = -1;
                    d_bvh[0].parent = -1;
                    sidx_box_empty(&d_tiles[0]);
                    d_tiles[0].first = 0;
                    d_tiles[0].count = 0;
                    d_tiles[0].bvh_leaf = 0;
                    d_tiles[0].hw = 0;
                    s_meta(6) = 0;
                } else {
                    s_q_t0(0) = 0;
                    s_q_t1(0) = ntiles;
                    d_bvh[0].parent = -1;
                    int lvl = 0, cur = 0, next_id = 1;
                    s_lvl_off(0) = 0;
                    while(cur < next_id) {
                        const int lvl_end = next_id;
                        for(int nd = cur; nd < lvl_end; ++nd) {
                            sidx_box_empty(&d_bvh[nd]);
                            const int t0 = s_q_t0(nd), t1 = s_q_t1(nd);
                            if(t1 - t0 == 1) {
                                d_bvh[nd].left = -(t0 + 1);
                                d_bvh[nd].right = -(t0 + 1);
                                d_tiles[t0].bvh_leaf = nd;
                            } else {
                                const int mid = (t0 + t1) / 2;
                                const int l = next_id++;
                                const int r = next_id++;
                                s_q_t0(l) = t0; s_q_t1(l) = mid;
                                s_q_t0(r) = mid; s_q_t1(r) = t1;
                                d_bvh[nd].left = l;
                                d_bvh[nd].right = r;
                                d_bvh[l].parent = nd;
                                d_bvh[r].parent = nd;
                            }
                        }
                        cur = lvl_end;
                        s_lvl_off(++lvl) = lvl_end;
                    }
                    s_meta(6) = lvl;
                }
            });
            team.team_barrier();

            const int nlevels = s_meta(6);
            for(int L = nlevels - 1; L >= 0; --L) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, s_lvl_off(L), s_lvl_off(L + 1)), [&](int nd) {
                    Kokkos::single(Kokkos::PerThread(team), [&]() {
                        tile_bvh_node_t *node = &d_bvh[nd];
                        if(node->left < 0) {
                            sidx_union_plain(node, d_tiles[-(node->left + 1)]);
                        } else {
                            sidx_union_plain(node, d_bvh[node->left]);
                            sidx_union_plain(node, d_bvh[node->right]);
                        }
                    });
                });
                team.team_barrier();
            }

            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                status_out_dev[0] = s_meta(2);
                status_out_dev[1] = s_meta(3);
                status_out_dev[2] = ntiles;
                status_out_dev[3] = nnodes;
            });
        };

        /* Explicit vector_length <= 32 for HIP+CUDA portability (CUDA max vector_length is 32;
         * TILE_TARGET_SIZE is 64 and ThreadVectorRange strides cleanly over 64 with 32 lanes). */
        try {
            const int vmax = Kokkos::TeamPolicy<Exec>::vector_length_max();
            const int vlen = (vmax < 32) ? vmax : 32;
            if(vlen < 1) {return false;}
            Kokkos::TeamPolicy<Exec> probe_pol(ex, 1, 8, vlen);
            probe_pol.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));
            const size_t max_sh = (size_t)probe_pol.scratch_size_max(0);
            const int max_t = probe_pol.team_size_max(fused_kernel, Kokkos::ParallelForTag());
            if(max_sh < shmem_bytes || max_t < 1) {
                return false;
            }
            const int use_t = (max_t < 8) ? max_t : 8;
            Kokkos::TeamPolicy<Exec> pol(ex, 1, use_t, vlen);
            pol.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));
            seg_owner.launched = true;
            Kokkos::parallel_for("sidx_build_ghost_small_fused", pol, fused_kernel);
            if(gizmo_gpu_check_launch_error("sidx_build_ghost_small_fused", num_source) != 0) {
                return false;
            }
        } catch(...) {
            return false;
        }
        seg_owner.committed = true;
        seg->ntiles = max_ntiles;
        seg->bvh_nnodes = plan.nnodes;
        seg->bvh_root = 0;
        seg->num_pool = plan.nslots;
        seg->source_base = src.base;
        seg->source_count = num_source;
        seg->ti_ref = ti_ref;
        seg->rows_are_positions = 0; /* verified and published ONLY after end-of-build fence */
        seg->valid = 0;
        return true;
    }
#else
    (void)src; (void)policy; (void)ti_ref; (void)caller_label; (void)seg; (void)status_out_dev;
    return false;
#endif
}


enum { SIDX_RAISE_MOTION = 1, SIDX_RAISE_REACH = 2, SIDX_REFIT_REACH = 4 };
/* A raise record's type for a particle that left the pool in place: its slot is retired. */
static constexpr int SIDX_RAISE_LEFT_POOL = -2;
/* Raise records staged per round: a bounded buffer beside the segment, whatever the member count. */
static constexpr int SIDX_RAISE_CHUNK = 1 << 18; /* 262144 records (~20 MiB device + ~20 MiB pinned host max; grown geometrically from 4096) */
static_assert(SIDX_PENDING_MOTION_CAP <= (size_t) SIDX_RAISE_CHUNK,
              "SIDX_PENDING_MOTION_CAP must not exceed SIDX_RAISE_CHUNK");

/* The ratio of the two ways to widen the nodes above n touched members: walking each member's path, or
 * one sweep of the index.  The walk is taken while it costs at most this times the sweep. */
static constexpr double SIDX_PATH_WALK_FACTOR = 1.0;

/* What one particle contributes to the index.  Computed on the host, which reads P[] and CellP[] where
 * their pages live -- a device kernel reading them faults the pages across -- and applied on the device,
 * which owns the bounds.  j < 0 marks a particle that contributes nothing; type < 0, no reach. */
struct SidxRaiseRecord {
    int j, type;
    double r, r_drifted;
    double u_min[3], u_max[3], rho;
};

/* Persistent grow-only staging buffers for sidx_raise_members (capped at SIDX_RAISE_CHUNK).
 * Eliminates ~10,000+ per-call hipMalloc/hipFree pairs and pageable bounce copies across
 * tiny-N kicks, mechanical feedback, radiation-pressure winds, and density radius updates.
 * Released before Kokkos::finalize() via sidx_raise_workspace_release(). */
struct SidxRaiseWorkspace {
    SidxRaiseRecord *d_rec = nullptr;
    SidxRaiseRecord *h_rec = nullptr;
    int              h_pinned = 0;
    int              cap = 0;
    int             *d_idx = nullptr;
    int             *h_idx_pin = nullptr;
    int              idx_cap = 0;
    int              idx_in_use = 0;
};
static SidxRaiseWorkspace g_sidx_raise_ws;

static void sidx_raise_ws_free(int already_fenced = 0)
{
    if(g_sidx_raise_ws.d_rec) {
        if(already_fenced) {gizmo_gpu_free_device_unfenced(g_sidx_raise_ws.d_rec);}
        else               {gizmo_gpu_free_device(g_sidx_raise_ws.d_rec);}
        g_sidx_raise_ws.d_rec = nullptr;
    }
    if(g_sidx_raise_ws.d_idx) {
        if(already_fenced) {gizmo_gpu_free_device_unfenced(g_sidx_raise_ws.d_idx);}
        else               {gizmo_gpu_free_device(g_sidx_raise_ws.d_idx);}
        g_sidx_raise_ws.d_idx = nullptr;
    }
    if(g_sidx_raise_ws.h_idx_pin) {
        gizmo_gpu_free_pinned_host(g_sidx_raise_ws.h_idx_pin);
        g_sidx_raise_ws.h_idx_pin = nullptr;
    }
    if(g_sidx_raise_ws.h_rec) {
        if(g_sidx_raise_ws.h_pinned) {gizmo_gpu_free_pinned_host(g_sidx_raise_ws.h_rec);}
        else                         {delete[] g_sidx_raise_ws.h_rec;}
        g_sidx_raise_ws.h_rec = nullptr;
    }
    g_sidx_raise_ws.h_pinned = 0;
    g_sidx_raise_ws.cap = 0;
    g_sidx_raise_ws.idx_cap = 0;
}

void sidx_raise_workspace_release(void)
{
    if(g_sidx_raise_ws.d_rec || g_sidx_raise_ws.d_idx) {Kokkos::fence();}
    sidx_raise_ws_free(/*already_fenced=*/1);
    delete g_step_sidx_pending_motion;
    g_step_sidx_pending_motion = nullptr;
}

static int sidx_raise_ws_ensure_idx(int want)
{
    if(want <= 0) {return 1;}
    if(g_sidx_raise_ws.idx_in_use) {return 0;}
    if(want > SIDX_RAISE_CHUNK) {want = SIDX_RAISE_CHUNK;}
    if(g_sidx_raise_ws.idx_cap >= want && g_sidx_raise_ws.d_idx) {return 1;}
    try {
        int new_cap = (g_sidx_raise_ws.idx_cap > 0) ? g_sidx_raise_ws.idx_cap : 4096;
        while(new_cap < want && new_cap < SIDX_RAISE_CHUNK) {new_cap *= 2;}
        if(new_cap > SIDX_RAISE_CHUNK) {new_cap = SIDX_RAISE_CHUNK;}
        NglScopedDevFree ni_g;
        ni_g.ptr = ngl_alloc_device((size_t)new_cap * sizeof(int), "sidx_raise_idx");
        if(!ni_g.ptr && new_cap > want) {
            new_cap = want;
            ni_g.ptr = ngl_alloc_device((size_t)new_cap * sizeof(int), "sidx_raise_idx");
        }
        if(!ni_g.ptr) {return 0;}
        struct ScopedPinInt {
            int *ptr = nullptr;
            ~ScopedPinInt() {if(ptr) {gizmo_gpu_free_pinned_host(ptr);}}
            int *release() {int *p = ptr; ptr = nullptr; return p;}
        } pin_g;
        pin_g.ptr = (int *)gizmo_gpu_alloc_pinned_host((size_t)new_cap * sizeof(int), "sidx_raise_idx_pin");
        if(g_sidx_raise_ws.d_idx || g_sidx_raise_ws.h_idx_pin) {
            Kokkos::DefaultExecutionSpace().fence("sidx_raise_ws_idx_grow");
            if(g_sidx_raise_ws.d_idx) {gizmo_gpu_free_device_unfenced(g_sidx_raise_ws.d_idx);}
            if(g_sidx_raise_ws.h_idx_pin) {gizmo_gpu_free_pinned_host(g_sidx_raise_ws.h_idx_pin);}
        }
        g_sidx_raise_ws.d_idx = (int *) ni_g.release();
        g_sidx_raise_ws.h_idx_pin = pin_g.release();
        g_sidx_raise_ws.idx_cap = new_cap;
        return 1;
    } catch(...) {
        return 0;
    }
}

static int sidx_raise_ws_ensure(int want)
{
    if(want <= 0) {return 1;}
    if(want > SIDX_RAISE_CHUNK) {want = SIDX_RAISE_CHUNK;}
    if(g_sidx_raise_ws.cap >= want && g_sidx_raise_ws.d_rec && g_sidx_raise_ws.h_rec) {return 1;}
    int new_cap = (g_sidx_raise_ws.cap > 0) ? g_sidx_raise_ws.cap : 4096;
    while(new_cap < want && new_cap < SIDX_RAISE_CHUNK) {new_cap *= 2;}
    if(new_cap > SIDX_RAISE_CHUNK) {new_cap = SIDX_RAISE_CHUNK;}
    if(g_sidx_raise_ws.d_rec) {
        /* Fence any prior in-flight use with pre-allocated labels before releasing old workspace. */
        std::string ws_lbl, ws_rec_lbl;
        try {
            ws_lbl.assign("sidx_raise_ws_grow");
            ws_rec_lbl.assign("sidx_raise_ws_grow_recover");
        } catch(...) {
            return 0; /* host OOM preparing fence label: leave old workspace intact and fall back */
        }
        try {
            Kokkos::fence(ws_lbl);
        } catch(...) {
            try { Kokkos::fence(ws_rec_lbl); }
            catch(...) {
                gizmo_fatal_fast_exit(7711, "sidx_raise_ws_ensure: recovery fence failed before workspace release");
            }
            gizmo_request_controlled_stop(7711, "GPU neighbor-index motion workspace fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return 0;
        }
        sidx_raise_ws_free(/*already_fenced=*/1);
    } else {
        sidx_raise_ws_free(/*already_fenced=*/1);
    }
    for(int attempt = 0; attempt < 2; attempt++) {
        const int try_cap = (attempt == 0) ? new_cap : want;
        if(attempt == 1 && try_cap >= new_cap) {break;}
        SidxRaiseRecord *d_rec = (SidxRaiseRecord *) ngl_alloc_device((size_t) try_cap * sizeof(SidxRaiseRecord), "sidx_raise_records");
        if(!d_rec) {continue;}
        int pinned = 1;
        SidxRaiseRecord *h_rec = (SidxRaiseRecord *) gizmo_gpu_alloc_pinned_host((size_t) try_cap * sizeof(SidxRaiseRecord), "sidx_raise_records_h");
        if(!h_rec) {
            pinned = 0;
            try {h_rec = new SidxRaiseRecord[(size_t) try_cap];}
            catch(const std::bad_alloc &) {h_rec = nullptr;}
        }
        if(!h_rec) {
            /* Never used on any stream: unfenced release avoids allocating a fence label under host OOM. */
            gizmo_gpu_free_device_unfenced(d_rec);
            continue;
        }
        g_sidx_raise_ws.d_rec    = d_rec;
        g_sidx_raise_ws.h_rec    = h_rec;
        g_sidx_raise_ws.h_pinned = pinned;
        g_sidx_raise_ws.cap      = try_cap;
        return 1;
    }
    return 0;
}

/* Raise the kept owned segment of idx over particles list[0..n) (host indices; the first n particles of its
 * source range when list is null).  Only an owned segment is raised: an imported particle's motion and
 * radius do not change while it is imported.
 * MOTION re-reads each member's velocity range, after its velocity changed; REACH rewrites its row's reaches
 * from its current radius and raises the reach bands, after its radius changed.  REFIT (with REACH, over the
 * whole source range: list null) recomputes the reach bands of every tile and node from its members instead
 * of raising them, after every radius changed; the boxes, motion ranges and membership stay as they are.  A
 * particle that left the pool in place (another type now; gpu_sidx_notify_member_lost) has its slot retired,
 * so no walk returns it; one with no mass (no pair kernel takes it) is skipped.
 * Returns 0; 1 when a member's motion is not finite, so nothing can bound it (the run is stopped); 2 when
 * the raise could not be staged.  Either way the segment no longer bounds its members and is marked to be
 * rebuilt by the next list build, which releases it. */
static int sidx_raise_members(gpu_spatial_index_t *idx, const int *list, int n, int what, int defer_bvh_sweep = 0,
                              int *async_fault_dev = nullptr, bool *async_launched_out = nullptr)
{
    if(async_launched_out) {*async_launched_out = false;}
    gpu_index_segment_t *seg = &idx->owned;
    if(n <= 0 || !seg->valid) {return 0;}
    if((what & SIDX_REFIT_REACH) && (list || n != seg->source_count)) {seg->rebuild_needed = 1; return 2;}   /* a refit takes every member */
    const int source_base = seg->source_base, source_end = seg->source_base + seg->source_count;
    const int type_bitmask = idx->cache_tbm;
    const mode_b_radius_policy_t policy = idx->cache_radius_policy;
    const int refit = (what & SIDX_REFIT_REACH) != 0;
    const double touched_tiles = (n < seg->ntiles) ? (double) n : (double) seg->ntiles;
    const int walk_paths = !refit && !defer_bvh_sweep && (touched_tiles * seg->nlevels <= SIDX_PATH_WALK_FACTOR * (double)(seg->ntiles + seg->bvh_nnodes));
    /* The records are staged in chunks through one persistent host and one device buffer, so a raise or refit
     * over every member costs a bounded amount of memory beside the segment without per-call hipMalloc/hipFree. */
    const int chunk = (n < SIDX_RAISE_CHUNK) ? n : SIDX_RAISE_CHUNK;
    sfc_tile_t *tiles = seg->d_tiles;
    tile_bvh_node_t *bvh = seg->d_bvh;
    const int *slot_of = seg->d_slot_of;
    double *rows = seg->d_compact_xyzh;
    double *looseness = seg->looseness;
    const int *shear_folds = seg->d_shear_folds;
    int *pool = seg->d_pool;
    if(refit) {
        /* every member is about to contribute its reach again, so the bands start from nothing */
        Kokkos::parallel_for("sidx_refit_tiles", seg->ntiles, KOKKOS_LAMBDA(int t) {
            tiles[t].hmax = 0;
            for(int y = 0; y < TILE_NUM_PTYPES; y++) {tiles[t].hmax_by_type[y] = 0;}
        });
        Kokkos::parallel_for("sidx_refit_nodes", seg->bvh_nnodes, KOKKOS_LAMBDA(int q) {
            bvh[q].hmax = 0;
            for(int y = 0; y < TILE_NUM_PTYPES; y++) {bvh[q].hmax_by_type[y] = 0;}
        });
        Kokkos::fence();
    }
    /* When P/CellP live in device HBM, evaluate motion/reach directly on device
     * (n >= 1 on discrete HBM to avoid CPU XNACK/C2C faults; n >= 256 on coherent GPUs). */
    const int gpu_raise_min = !gizmo_gpu_memory_is_host_coherent() ? 1 : 256;
    const bool use_gpu_raise = (!gizmo_gpu_default_space_is_host() &&
                                gizmo_particle_storage_is_device_resident() &&
                                n >= gpu_raise_min);
    if(use_gpu_raise) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        if(!gpu_particles_arena_valid()) {gpu_particles_arena_acquire(NumPart, P, CellP);}
        struct particle_data *P_dev = gpu_particles_arena_P();
        const struct gas_cell_data *CellP_dev = gpu_particles_arena_CellP();
        if(P_dev && (All.TotN_gas == 0 || CellP_dev) && (!list || sidx_raise_ws_ensure_idx(chunk))) {
            const double growth = kernel_radius_drift_max_growth_factor();
            const double kernel_floor = All.MinKernelRadius;
            const int *d_idx = g_sidx_raise_ws.d_idx;
            const Kokkos::DefaultExecutionSpace raise_ex;
            const int do_motion = (what & SIDX_RAISE_MOTION) ? 1 : 0;
            const int do_reach  = (what & SIDX_RAISE_REACH)  ? 1 : 0;
            struct RaiseIdxLease {
                bool held = false;
                void acquire() {g_sidx_raise_ws.idx_in_use = 1; held = true;}
                void transfer() {held = false;}
                ~RaiseIdxLease() {if(held) {g_sidx_raise_ws.idx_in_use = 0; held = false;}}
            } raise_idx_lease;
            try {
                for(long long k0 = 0; k0 < (long long)n; k0 += (long long)chunk) {
                    const int nk = ((long long)n - k0 < (long long)chunk) ? (int)((long long)n - k0) : chunk;
                    const int k0_i = (int)k0;
                    const int use_list = (list != nullptr) ? 1 : 0;
                    const bool can_async_raise = (async_fault_dev != nullptr && !refit && walk_paths
                        && n <= SIDX_RAISE_CHUNK && (!use_list || g_sidx_raise_ws.h_idx_pin != nullptr)
                        && !g_sidx_raise_ws.idx_in_use);
                    if(can_async_raise && use_list) {raise_idx_lease.acquire();}
                    if(use_list) {
                        Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(g_sidx_raise_ws.d_idx, (size_t)nk);
                        if(g_sidx_raise_ws.h_idx_pin) {
                            memcpy(g_sidx_raise_ws.h_idx_pin, list + k0, (size_t)nk * sizeof(int));
                            Kokkos::View<const int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(g_sidx_raise_ws.h_idx_pin, (size_t)nk);
                            Kokkos::deep_copy(raise_ex, dv, hv);
                        } else {
                            Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(list + k0, (size_t)nk);
                            Kokkos::deep_copy(raise_ex, dv, hv);
                        }
                    }
                    if(can_async_raise) {
                        int *const fault_dev = async_fault_dev;
                        Kokkos::parallel_for("sidx_raise_members_gpu_async", Kokkos::RangePolicy<>(raise_ex, 0, nk),
                            KOKKOS_LAMBDA(int k) {
                                const int j = use_list ? d_idx[k] : (source_base + k0_i + k);
                                if(j < source_base || j >= source_end) {return;}
                                const int slot = slot_of[j - source_base];
                                if(slot < 0) {return;}
                                const int type = (int)P_dev[j].Type;
                                if(type < 0 || type >= TILE_NUM_PTYPES || !((1 << type) & type_bitmask)) {pool[slot] = -1; return;}
                                if(!sfc_pool_member(&P_dev[j], type_bitmask)) {return;}
                                struct SidxRaise m;
                                for(int d = 0; d < 3; d++) {m.u_min[d] = MAX_REAL_NUMBER; m.u_max[d] = -MAX_REAL_NUMBER;}
                                m.rho = 0; m.hmax = 0;
                                for(int t = 0; t < TILE_NUM_PTYPES; t++) {m.hmax_by_type[t] = 0;}
                                if(do_motion && sfc_member_motion_range(j, P_dev, CellP_dev, m.u_min, m.u_max, &m.rho)) {
                                    Kokkos::atomic_or(fault_dev, 1);
                                    return;
                                }
                                if(do_reach) {
                                    double r_val = 0.0, r_drifted = 0.0;
                                    sidx_member_reaches(j, P_dev, policy, growth, kernel_floor, &r_val, &r_drifted);
                                    rows[(size_t)slot * SIDX_ROW_WIDTH + 3] = r_val;
                                    rows[(size_t)slot * SIDX_ROW_WIDTH + 4] = r_drifted;
                                    m.hmax = r_drifted;
                                    m.hmax_by_type[type] = r_drifted;
                                }
                                if(shear_folds && m.u_min[0] <= m.u_max[0]) {
                                    sidx_image_velocity_union(m.u_min, m.u_max, shear_folds[2 * (size_t)slot], shear_folds[2 * (size_t)slot + 1]);
                                }
                                sfc_tile_t *tile = &tiles[slot / TILE_TARGET_SIZE];
                                if(!sidx_widen(tile, m)) {return;}
                                Kokkos::atomic_max(looseness, sidx_tile_looseness_atomic(tile));
                                for(int node = tile->bvh_leaf; node >= 0 && sidx_widen(&bvh[node], m); node = bvh[node].parent) {}
                            });
                        if(gizmo_gpu_check_launch_error("sidx_raise_members_gpu_async", nk)) {
                            raise_ex.fence("sidx_raise_members_gpu_async_err");
                            seg->rebuild_needed = 1;
                            return 1;
                        }
                        raise_idx_lease.transfer();
                        if(async_launched_out) {*async_launched_out = true;}
                        return 0;
                    }
                    int fault = 0;
                    Kokkos::parallel_reduce("sidx_raise_members_gpu", Kokkos::RangePolicy<>(raise_ex, 0, nk),
                        KOKKOS_LAMBDA(int k, int &l_fault) {
                            const int j = use_list ? d_idx[k] : (source_base + k0_i + k);
                            if(j < source_base || j >= source_end) {return;}
                            const int slot = slot_of[j - source_base];
                            if(slot < 0) {return;}
                            const int type = (int)P_dev[j].Type;
                            if(type < 0 || type >= TILE_NUM_PTYPES || !((1 << type) & type_bitmask)) {pool[slot] = -1; return;}
                            if(!sfc_pool_member(&P_dev[j], type_bitmask)) {return;}
                            struct SidxRaise m;
                            for(int d = 0; d < 3; d++) {m.u_min[d] = MAX_REAL_NUMBER; m.u_max[d] = -MAX_REAL_NUMBER;}
                            m.rho = 0; m.hmax = 0;
                            for(int t = 0; t < TILE_NUM_PTYPES; t++) {m.hmax_by_type[t] = 0;}
                            if(do_motion && sfc_member_motion_range(j, P_dev, CellP_dev, m.u_min, m.u_max, &m.rho)) {
                                l_fault |= 1;
                                return;
                            }
                            if(do_reach) {
                                double r_val = 0.0, r_drifted = 0.0;
                                sidx_member_reaches(j, P_dev, policy, growth, kernel_floor, &r_val, &r_drifted);
                                rows[(size_t)slot * SIDX_ROW_WIDTH + 3] = r_val;
                                rows[(size_t)slot * SIDX_ROW_WIDTH + 4] = r_drifted;
                                m.hmax = r_drifted;
                                m.hmax_by_type[type] = r_drifted;
                            }
                            if(shear_folds && m.u_min[0] <= m.u_max[0]) {
                                sidx_image_velocity_union(m.u_min, m.u_max, shear_folds[2 * (size_t)slot], shear_folds[2 * (size_t)slot + 1]);
                            }
                            sfc_tile_t *tile = &tiles[slot / TILE_TARGET_SIZE];
                            if(!sidx_widen(tile, m)) {return;}
                            if(refit) {return;}
                            Kokkos::atomic_max(looseness, sidx_tile_looseness_atomic(tile));
                            if(!walk_paths) {return;}
                            for(int node = tile->bvh_leaf; node >= 0 && sidx_widen(&bvh[node], m); node = bvh[node].parent) {}
                        }, Kokkos::BOr<int>(fault));
                    if(gizmo_gpu_check_last_error("sidx_raise_members_gpu", nk)) {
                        seg->rebuild_needed = 1;
                        return 1;
                    }
                    if(fault) {
                        seg->rebuild_needed = 1;
                        gizmo_request_controlled_stop(7740, "a particle kept in the neighbour index has a velocity that is not finite, "
                                                      "so no search can bound where it is", __FILE__, __LINE__, __FUNCTION__);
                        return 1;
                    }
                }
                if(!walk_paths && !defer_bvh_sweep) {if(sidx_widen_all_levels(seg)) {return 1;}}
                if(refit) {
                    double w = 0;
                    Kokkos::parallel_reduce("sidx_refit_looseness", seg->ntiles,
                                            KOKKOS_LAMBDA(int t, double &x) {const double y = sidx_tile_looseness(tiles[t]); if(y > x) {x = y;}},
                                            Kokkos::Max<double>(w));
                    if(gizmo_gpu_check_last_error("sidx_refit_looseness", seg->ntiles)) {
                        seg->rebuild_needed = 1;
                        return 1;
                    }
                    *looseness = w;
                }
                return 0;
            } catch(...) {
                try { Kokkos::fence("sidx_raise_members_gpu_recover"); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "sidx_raise_members_gpu: recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                seg->rebuild_needed = 1;
                if(gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(90009001, "sidx_raise_members_gpu: device raise failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                return 1;
            }
        }
    }
    if(!sidx_raise_ws_ensure(chunk)) {seg->rebuild_needed = 1; return 2;}
    SidxRaiseRecord *rec = g_sidx_raise_ws.h_rec;
    SidxRaiseRecord *d_rec = g_sidx_raise_ws.d_rec;
    const int rec_pinned = g_sidx_raise_ws.h_pinned;
    for(long long k0 = 0; k0 < (long long)n; k0 += (long long)chunk) {
        const int nk = ((long long)n - k0 < (long long)chunk) ? (int)((long long)n - k0) : chunk;
        const int k0_i = (int)k0;
        int fault = 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(|:fault)
#endif
        for(int k = 0; k < nk; k++) {
            SidxRaiseRecord &r = rec[(size_t)k];
            const int j = list ? list[k0_i + k] : source_base + k0_i + k;
            r.j = -1; r.type = -1; r.r = 0; r.r_drifted = 0; r.rho = 0;
            for(int d = 0; d < 3; d++) {r.u_min[d] = MAX_REAL_NUMBER; r.u_max[d] = -MAX_REAL_NUMBER;}
            if(j < source_base || j >= source_end) {continue;}
            const int type = (int)P[j].Type;
            if(type < 0 || type >= TILE_NUM_PTYPES || !((1 << type) & type_bitmask)) {r.j = j; r.type = SIDX_RAISE_LEFT_POOL; continue;}
            if(!sfc_pool_member(&P[j], type_bitmask)) {continue;}
            if((what & SIDX_RAISE_MOTION) && sfc_member_motion_range(j, P, CellP, r.u_min, r.u_max, &r.rho)) {fault |= 1; continue;}
            if(what & SIDX_RAISE_REACH) {
                r.r = nlr_particle_symmetric_radius(P[j], policy);
                r.r_drifted = nlr_particle_symmetric_radius_after_drift(j, P, policy);
                if(r.r_drifted < r.r) {r.r_drifted = r.r;}
                r.type = type;
            }
            r.j = j;
        }
        if(fault) {
            seg->rebuild_needed = 1;
            gizmo_request_controlled_stop(7740, "a particle kept in the neighbour index has a velocity that is not finite, "
                                          "so no search can bound where it is", __FILE__, __LINE__, __FUNCTION__);
            return 1;
        }
        const Kokkos::DefaultExecutionSpace raise_ex;
        {
            Kokkos::View<SidxRaiseRecord*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(d_rec, (size_t) nk);
            if(rec_pinned) {
                Kokkos::View<const SidxRaiseRecord*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(rec, (size_t) nk);
                Kokkos::deep_copy(raise_ex, dv, hv);
            } else {
                Kokkos::View<const SidxRaiseRecord*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(rec, (size_t) nk);
                Kokkos::deep_copy(raise_ex, dv, hv);
            }
        }
        Kokkos::parallel_for("sidx_raise_members", Kokkos::RangePolicy<>(raise_ex, 0, nk), KOKKOS_LAMBDA(int k) {
            const SidxRaiseRecord &r = d_rec[k];
            if(r.j < 0) {return;}
            const int slot = slot_of[r.j - source_base];
            if(slot < 0) {return;}
            if(r.type == SIDX_RAISE_LEFT_POOL) {pool[slot] = -1; return;}
            struct SidxRaise m;
            for(int d = 0; d < 3; d++) {m.u_min[d] = r.u_min[d]; m.u_max[d] = r.u_max[d];}
            /* the range must hold the member's motion in its tile's image frame as well (sidx_image_velocity_union) */
            if(shear_folds && m.u_min[0] <= m.u_max[0]) {sidx_image_velocity_union(m.u_min, m.u_max, shear_folds[2 * (size_t)slot], shear_folds[2 * (size_t)slot + 1]);}
            m.rho = r.rho; m.hmax = 0;
            for(int t = 0; t < TILE_NUM_PTYPES; t++) {m.hmax_by_type[t] = 0;}
            if(r.type >= 0) {
                /* the row holds the reaches themselves, which may fall; the bands only rise */
                rows[(size_t)slot * SIDX_ROW_WIDTH + 3] = r.r;
                rows[(size_t)slot * SIDX_ROW_WIDTH + 4] = r.r_drifted;
                m.hmax = r.r_drifted; m.hmax_by_type[r.type] = r.r_drifted;
            }
            sfc_tile_t *tile = &tiles[slot / TILE_TARGET_SIZE];
            /* A tile that already covers the member needs nothing above it either: whoever raised it is
             * raising its ancestors too, or they were covering it already. */
            if(!sidx_widen(tile, m)) {return;}
            if(refit) {return;}
            Kokkos::atomic_max(looseness, sidx_tile_looseness_atomic(tile));
            if(!walk_paths) {return;}
            for(int node = tile->bvh_leaf; node >= 0 && sidx_widen(&bvh[node], m); node = bvh[node].parent) {}
        });
        raise_ex.fence();
        if(gizmo_gpu_check_last_error("sidx_raise_members", nk)) {
            seg->rebuild_needed = 1;
            return 1;
        }
    }
    if(!walk_paths && !defer_bvh_sweep) {if(sidx_widen_all_levels(seg)) {return 1;}}
    if(refit) {
        /* a band that fell makes a tile's size floor smaller, so its looseness is taken again */
        double w = 0;
        try {
            Kokkos::parallel_reduce("sidx_refit_looseness", seg->ntiles,
                                    KOKKOS_LAMBDA(int t, double &x) {const double y = sidx_tile_looseness(tiles[t]); if(y > x) {x = y;}},
                                    Kokkos::Max<double>(w));
            if(gizmo_gpu_check_last_error("sidx_refit_looseness", seg->ntiles)) {
                seg->rebuild_needed = 1;
                return 1;
            }
        } catch(...) {
            try { Kokkos::fence("sidx_refit_looseness_recover"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "sidx_raise_members: sidx_refit_looseness recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            seg->rebuild_needed = 1;
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009001, "sidx_raise_members: sidx_refit_looseness failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            return 1;
        }
        *looseness = w;
    }
    return 0;
}

static void sidx_clear_pending_motion(void)
{
    if(g_step_sidx_pending_motion) {g_step_sidx_pending_motion->clear();}
}

/* Upload and apply already-computed SidxRaiseRecord[0..n) onto seg in bounded chunks.
 * When defer_bvh_sweep != 0, tile bounds are updated without ancestor path walks or a full
 * BVH sweep so a multi-chunk caller can issue one sidx_widen_all_levels(seg) at the end.
 * Returns 0 on success, 2 if device staging or kernel execution failed. */
static int sidx_apply_records(gpu_index_segment_t *seg, const SidxRaiseRecord *records, int n, int defer_bvh_sweep = 0, int src_is_pinned = 0)
{
    if(n <= 0 || !seg->valid) {return 0;}
    const int source_base = seg->source_base;
    const double touched_tiles = (n < seg->ntiles) ? (double) n : (double) seg->ntiles;
    const int walk_paths = !defer_bvh_sweep
                        && (touched_tiles * seg->nlevels <= SIDX_PATH_WALK_FACTOR * (double)(seg->ntiles + seg->bvh_nnodes));
    const int max_chunk = SIDX_RAISE_CHUNK;
    const int chunk = (n < max_chunk) ? n : max_chunk;
    if(!sidx_raise_ws_ensure(chunk)) {seg->rebuild_needed = 1; return 2;}
    SidxRaiseRecord *d_rec = g_sidx_raise_ws.d_rec;
    sfc_tile_t *tiles = seg->d_tiles;
    tile_bvh_node_t *bvh = seg->d_bvh;
    const int *slot_of = seg->d_slot_of;
    double *rows = seg->d_compact_xyzh;
    double *looseness = seg->looseness;
    const int *shear_folds = seg->d_shear_folds;
    int *pool = seg->d_pool;
    std::string fence_label, recover_label;
    try {
        fence_label.assign("sidx_raise_members");
        recover_label.assign("sidx_raise_members_recover");
    } catch(...) {
        seg->rebuild_needed = 1;
        sidx_clear_pending_motion();
        gizmo_request_controlled_stop(7711, "GPU neighbor-index motion staging could not allocate fence labels",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 2;
    }
    Kokkos::DefaultExecutionSpace exec;
    for(int k0 = 0; k0 < n; k0 += chunk) {
        const int nk = (n - k0 < chunk) ? n - k0 : chunk;
        try {
            if(k0 == 0) {GIZMO_GPU_ENSURE_ALL_FRESH();}
            if(src_is_pinned) {
                Kokkos::View<const SidxRaiseRecord*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(records + k0, (size_t) nk);
                Kokkos::View<SidxRaiseRecord*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(d_rec, (size_t) nk);
                Kokkos::deep_copy(exec, dv, hv);
            } else if(!gizmo_gpu_copy_to_device_staged(d_rec, records + k0, (size_t) nk * sizeof(SidxRaiseRecord))) {
                seg->rebuild_needed = 1;
                return 2;
            }
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> pol(exec, 0, nk);
            Kokkos::parallel_for("sidx_raise_members", pol, KOKKOS_LAMBDA(int k) {
                const SidxRaiseRecord &r = d_rec[k];
                if(r.j < 0) {return;}
                const int slot = slot_of[r.j - source_base];
                if(slot < 0) {return;}
                if(r.type == SIDX_RAISE_LEFT_POOL) {Kokkos::atomic_store(&pool[slot], -1); return;}
                struct SidxRaise m;
                for(int d = 0; d < 3; d++) {m.u_min[d] = r.u_min[d]; m.u_max[d] = r.u_max[d];}
                if(shear_folds && m.u_min[0] <= m.u_max[0]) {sidx_image_velocity_union(m.u_min, m.u_max, shear_folds[2 * (size_t)slot], shear_folds[2 * (size_t)slot + 1]);}
                m.rho = r.rho; m.hmax = 0;
                for(int t = 0; t < TILE_NUM_PTYPES; t++) {m.hmax_by_type[t] = 0;}
                if(r.type >= 0) {
                    rows[(size_t)slot * SIDX_ROW_WIDTH + 3] = r.r;
                    rows[(size_t)slot * SIDX_ROW_WIDTH + 4] = r.r_drifted;
                    m.hmax = r.r_drifted; m.hmax_by_type[r.type] = r.r_drifted;
                }
                sfc_tile_t *tile = &tiles[slot / TILE_TARGET_SIZE];
                if(!sidx_widen(tile, m)) {return;}
                Kokkos::atomic_max(looseness, sidx_tile_looseness_atomic(tile));
                if(!walk_paths) {return;}
                for(int node = tile->bvh_leaf; node >= 0 && sidx_widen(&bvh[node], m); node = bvh[node].parent) {}
            });
            /* Only fence between chunks when reusing the single d_rec buffer for a subsequent chunk, or at the end when not deferring. */
            if(k0 + chunk < n || !defer_bvh_sweep) {
                exec.fence(fence_label);
                if(gizmo_gpu_check_last_error("sidx_raise_members", nk) != 0) {
                    seg->rebuild_needed = 1;
                    return 2;
                }
            }
        } catch(...) {
            try { exec.fence(recover_label); }
            catch(...) {
                gizmo_fatal_fast_exit(7711, "sidx_apply_records: recovery fence failed after Kokkos exception");
            }
            seg->rebuild_needed = 1;
            sidx_clear_pending_motion();
            gizmo_request_controlled_stop(7711, "GPU neighbor-index motion staging raised a device exception",
                                          __FILE__, __LINE__, __FUNCTION__);
            return 2;
        }
    }
    if(!walk_paths && !defer_bvh_sweep && sidx_widen_all_levels(seg) != 0) {
        seg->rebuild_needed = 1;
        return 2;
    }
    return 0;
}

static int sidx_flush_pending_motion(gpu_spatial_index_t *idx, int defer_bvh_sweep = 0)
{
    if(idx != &g_step_sidx || !g_step_sidx_pending_motion || g_step_sidx_pending_motion->empty()) {return 0;}
    gpu_index_segment_t *seg = &idx->owned;
    if(!seg->valid || seg->rebuild_needed) {g_step_sidx_pending_motion->clear(); return 0;}
    const int rc = sidx_apply_records(seg, g_step_sidx_pending_motion->data(), (int) g_step_sidx_pending_motion->size(), defer_bvh_sweep);
    g_step_sidx_pending_motion->clear();
    return rc;
}

/* Shared motion-record preparation (SSOT for both bulk and queued motion raises).
 * Only current pool members are staged here; particles that actually leave the pool
 * are retired through gpu_sidx_notify_member_lost -> GPU_DIRTY_FIELD_ALL -> sidx_raise_members,
 * so non-gas (star/DM) kick batches never stage dummy retirement records or trigger BVH sweeps.
 * Returns 1 if the particle's velocity is non-finite (caller stops), 0 otherwise. */
static inline int sidx_motion_index_valid(int j, int source_base, int source_end, int type_bitmask)
{
    if(j < source_base || j >= source_end) {return 0;}
    const int type = (int) P[j].Type;
    if(type < 0 || type >= TILE_NUM_PTYPES || !((1 << type) & type_bitmask)) {return 0;}
    return sfc_pool_member(&P[j], type_bitmask) ? 1 : 0;
}

static inline int sidx_prepare_motion_record(SidxRaiseRecord &r, int j,
                                             int source_base, int source_end, int type_bitmask)
{
    r.j = -1; r.type = -1; r.r = 0; r.r_drifted = 0; r.rho = 0;
    for(int d = 0; d < 3; d++) {r.u_min[d] = MAX_REAL_NUMBER; r.u_max[d] = -MAX_REAL_NUMBER;}
    if(!sidx_motion_index_valid(j, source_base, source_end, type_bitmask)) {return 0;}
    if(sfc_member_motion_range(j, P, CellP, r.u_min, r.u_max, &r.rho)) {return 1;}
    r.j = j;
    return 0;
}

/* The kept gas index follows the velocities of its members: particles idx_host[0..n) (host indices)
 * just had their velocity changed.  Called after the kick of the active set, and by every other writer
 * of a particle's velocity through gizmo_motion_bound_raise.  Motion bounds are captured immediately on
 * the host (preserving peak velocities and non-finite checks) and uploaded in one batch only if the gas
 * index is later queried by a GPU neighbour-list build. */
void gpu_step_sidx_raise_motion_device(const int *ids, int n)
{
    auto *idx = &g_step_sidx;
    auto *seg = &idx->owned;
    if(!ids || n <= 0 || !seg->valid || seg->rebuild_needed || seg->owned_epoch_when_built != g_sidx_owned_epoch) {return;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const int base = seg->source_base, end = base + seg->source_count, type_mask = idx->cache_tbm;
    const auto *slot_of = seg->d_slot_of;
    const auto *folds = seg->d_shear_folds;
    auto *tiles = seg->d_tiles;
    auto *bvh = seg->d_bvh;
    auto *looseness = seg->looseness;
    auto *p = P;
    auto *cell = CellP;
    const double touched_tiles = double(IMIN(n, seg->ntiles));
    const bool walk = touched_tiles * seg->nlevels <= SIDX_PATH_WALK_FACTOR * double(seg->ntiles + seg->bvh_nnodes);
    const long long faults = [&] {
        long long bad = 0;
        Kokkos::parallel_reduce("sidx_raise_resident_motion", n, KOKKOS_LAMBDA(int k, long long &status) {
            const int i = ids[k];
            if(i < base || i >= end) {return;}
            const int type = p[i].Type;
            if(type < 0 || type >= TILE_NUM_PTYPES || !sfc_pool_member(p + i, type_mask)) {return;}
            SidxRaise m{};
            if(sfc_member_motion_range(i, p, cell, m.u_min, m.u_max, &m.rho)) {++status; return;}
            const int slot = slot_of[i - base];
            if(slot < 0) {return;}
            if(folds && m.u_min[0] <= m.u_max[0]) {
                sidx_image_velocity_union(m.u_min, m.u_max, folds[2 * size_t(slot)], folds[2 * size_t(slot) + 1]);
            }
            auto *tile = &tiles[slot / TILE_TARGET_SIZE];
            if(!sidx_widen(tile, m)) {return;}
            constexpr long long changed = 1LL << 32;
            status += changed;
            Kokkos::atomic_max(looseness, sidx_tile_looseness_atomic(tile));
            if(walk) {
                for(int node = tile->bvh_leaf; node >= 0 && sidx_widen(&bvh[node], m); node = bvh[node].parent) {}
            }
        }, bad);
        return bad;
    }();
    if(gizmo_gpu_check_last_error("sidx_raise_resident_motion", n)) {seg->rebuild_needed = 1; return;}
    if(faults & 0xffffffffLL) {
        seg->rebuild_needed = 1;
        gizmo_request_controlled_stop(7740, "non-finite particle motion in the kept neighbour index", __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    if(!walk && (faults >> 32)) {sidx_widen_all_levels(seg);}
}

void gpu_step_sidx_raise_motion(const int *idx_host, int n)
{
    gpu_spatial_index_t *idx = &g_step_sidx;
    gpu_index_segment_t *seg = &idx->owned;
    if(!seg->valid || seg->rebuild_needed || seg->owned_epoch_when_built != g_sidx_owned_epoch || n <= 0 || !idx_host) {return;}
    const int source_base = seg->source_base, source_end = seg->source_base + seg->source_count;
    const int type_bitmask = idx->cache_tbm;

    /* Count actual kept-index members before sizing bulk upload or BVH-sweep cost so large
     * star/DM-only kick batches do zero GPU staging and zero sweeps. Mixed batches compact
     * valid indices in bounded chunks (<= SIDX_RAISE_CHUNK) without allocating O(n_valid) scratch. */
    int n_valid = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(+:n_valid) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n))
#endif
    for(int k = 0; k < n; k++) {
        n_valid += sidx_motion_index_valid(idx_host[k], source_base, source_end, type_bitmask);
    }
    if(n_valid <= 0) {return;}

    auto validate_and_rebuild = [&]() {
        int fault = 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(|:fault) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n))
#endif
        for(int k = 0; k < n; k++) {
            SidxRaiseRecord r_chk;
            fault |= sidx_prepare_motion_record(r_chk, idx_host[k], source_base, source_end, type_bitmask);
        }
        seg->rebuild_needed = 1;
        sidx_clear_pending_motion();
        if(fault) {
            gizmo_request_controlled_stop(7740, "a particle kept in the neighbour index has a velocity that is not finite, "
                                          "so no search can bound where it is", __FILE__, __LINE__, __FUNCTION__);
        }
    };

    /* When a large fraction of the kept segment moves in a single kick batch, rebuilding
     * the index on the next query is cheaper than staging and raising per-member motion
     * bounds; still validate finiteness so controlled stop 7740 is never skipped.
     * On coherent/in-place particle storage (e.g. GB200 NVLink-C2C), >=25% wins cleanly;
     * on discrete-HBM host-preferred storage, a full rebuild streams all N positions over
     * host interconnect, so require >=75% moved before discarding the kept index. */
    const long long rebuild_num = gizmo_particle_storage_device_reads_in_place() ? 1LL : 3LL;
    if(seg->source_count >= 16384 && (long long) n_valid * 4LL >= (long long) seg->source_count * rebuild_num) {
        validate_and_rebuild();
        return;
    }

    if(!g_step_sidx_pending_motion) {
        g_step_sidx_pending_motion = new (std::nothrow) std::vector<SidxRaiseRecord>();
        if(!g_step_sidx_pending_motion) {validate_and_rebuild(); return;}
    }
    const int chunk_max = (n_valid < SIDX_RAISE_CHUNK) ? n_valid : SIDX_RAISE_CHUNK;
    const size_t total_expected = g_step_sidx_pending_motion->size() + (size_t) n_valid;
    /* Bulk fast path (total_expected >= SIDX_PENDING_MOTION_CAP): flush any queued pending
     * records first (which may grow g_sidx_raise_ws), then size g_sidx_raise_ws (~20 MiB max
     * device + ~20 MiB pinned host) and stream valid records in bounded chunks. Use the
     * touched-tiles vs BVH-size cost model to choose between per-chunk ancestor walks and a
     * deferred full-BVH sweep so a small spill over the pending cap never sweeps the whole BVH. */
    if(total_expected >= SIDX_PENDING_MOTION_CAP) {
        std::string bulk_pre_label, bulk_reuse_label, bulk_done_label, bulk_recover_label;
        try {
            bulk_pre_label.assign("sidx_raise_bulk_pre");
            bulk_reuse_label.assign("sidx_raise_bulk_reuse");
            bulk_done_label.assign("sidx_raise_bulk_done");
            bulk_recover_label.assign("sidx_raise_bulk_recover");
        } catch(...) {
            seg->rebuild_needed = 1;
            sidx_clear_pending_motion();
            gizmo_request_controlled_stop(7711, "GPU neighbor-index bulk motion could not allocate fence labels",
                                          __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
        } catch(...) {
            try { Kokkos::fence(bulk_recover_label); }
            catch(...) {
                gizmo_fatal_fast_exit(7711, "gpu_step_sidx_raise_motion: recovery fence failed after All sync exception");
            }
            seg->rebuild_needed = 1;
            sidx_clear_pending_motion();
            gizmo_request_controlled_stop(7711, "GPU neighbor-index bulk motion raised an All-mirror sync exception",
                                          __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        const double touched_tiles = (total_expected < (size_t) seg->ntiles) ? (double) total_expected : (double) seg->ntiles;
        const int use_bvh_sweep = (touched_tiles * seg->nlevels > SIDX_PATH_WALK_FACTOR * (double)(seg->ntiles + seg->bvh_nnodes)) ? 1 : 0;
        auto checked_bulk_fence = [&](const std::string &label, int count) -> int {
            try {
                Kokkos::fence(label);
            } catch(...) {
                try { Kokkos::fence(bulk_recover_label); }
                catch(...) {
                    gizmo_fatal_fast_exit(7711, "gpu_step_sidx_raise_motion: recovery fence failed after Kokkos exception");
                }
                seg->rebuild_needed = 1;
                sidx_clear_pending_motion();
                gizmo_request_controlled_stop(7711, "GPU neighbor-index bulk motion fence raised a device exception",
                                              __FILE__, __LINE__, __FUNCTION__);
                return 1;
            }
            if(gizmo_gpu_check_last_error("sidx_raise_members", count) != 0) {seg->rebuild_needed = 1; return 1;}
            return 0;
        };
        if(!g_step_sidx_pending_motion->empty()) {
            if(sidx_flush_pending_motion(idx, /*defer_bvh_sweep=*/use_bvh_sweep) != 0) {
                if(!gizmo_controlled_stop_local_reason()) {validate_and_rebuild();}
                return;
            }
            if(use_bvh_sweep && checked_bulk_fence(bulk_pre_label, chunk_max) != 0) {
                if(!gizmo_controlled_stop_local_reason()) {validate_and_rebuild();}
                return;
            }
        }
        if(!sidx_raise_ws_ensure(chunk_max)) {
            validate_and_rebuild();
            return;
        }
        SidxRaiseRecord *h_rec = g_sidx_raise_ws.h_rec;
        const int h_pinned = g_sidx_raise_ws.h_pinned;
        std::vector<int> chunk_idx;
        if(n_valid < n) {
            try { chunk_idx.resize((size_t) chunk_max); }
            catch(const std::bad_alloc &) { std::vector<int>().swap(chunk_idx); }
        }
        int any_applied = 0;
        int pos = 0;
        while(pos < n) {
            if(any_applied && use_bvh_sweep && checked_bulk_fence(bulk_reuse_label, chunk_max) != 0) {
                if(!gizmo_controlled_stop_local_reason()) {validate_and_rebuild();}
                return;
            }
            int nc = 0;
            int fault = 0;
            if(n_valid == n) {
                nc = (n - pos < chunk_max) ? (n - pos) : chunk_max;
                const int base = pos;
                pos += nc;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) reduction(|:fault) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) nc))
#endif
                for(int k = 0; k < nc; k++) {
                    fault |= sidx_prepare_motion_record(h_rec[k], idx_host[base + k], source_base, source_end, type_bitmask);
                }
            } else if(!chunk_idx.empty()) {
                int *cptr = chunk_idx.data();
                while(pos < n && nc < chunk_max) {
                    const int j = idx_host[pos++];
                    if(sidx_motion_index_valid(j, source_base, source_end, type_bitmask)) {
                        cptr[nc++] = j;
                    }
                }
                if(nc <= 0) {break;}
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) reduction(|:fault) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) nc))
#endif
                for(int k = 0; k < nc; k++) {
                    fault |= sidx_prepare_motion_record(h_rec[k], cptr[k], source_base, source_end, type_bitmask);
                }
            } else {
                while(pos < n && nc < chunk_max) {
                    const int j = idx_host[pos++];
                    if(sidx_motion_index_valid(j, source_base, source_end, type_bitmask)) {
                        fault |= sidx_prepare_motion_record(h_rec[nc++], j, source_base, source_end, type_bitmask);
                    }
                }
                if(nc <= 0) {break;}
            }
            if(fault) {
                seg->rebuild_needed = 1;
                sidx_clear_pending_motion();
                gizmo_request_controlled_stop(7740, "a particle kept in the neighbour index has a velocity that is not finite, "
                                              "so no search can bound where it is", __FILE__, __LINE__, __FUNCTION__);
                return;
            }
            if(sidx_apply_records(seg, h_rec, nc, /*defer_bvh_sweep=*/use_bvh_sweep, h_pinned) != 0) {
                if(!gizmo_controlled_stop_local_reason()) {validate_and_rebuild();}
                return;
            }
            any_applied = 1;
        }
        if(any_applied && use_bvh_sweep && checked_bulk_fence(bulk_done_label, n_valid) != 0) {return;}
        if(any_applied && use_bvh_sweep && sidx_widen_all_levels(seg) != 0) {seg->rebuild_needed = 1;}
        return;
    }

    std::vector<SidxRaiseRecord> tmp;
    try {tmp.resize((size_t) chunk_max);} catch(const std::bad_alloc &) {validate_and_rebuild(); return;}
    int fault = 0;
    int nc = 0;
    if(n_valid == n) {
        nc = n_valid;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(|:fault) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) nc))
#endif
        for(int k = 0; k < nc; k++) {
            fault |= sidx_prepare_motion_record(tmp[(size_t) k], idx_host[k], source_base, source_end, type_bitmask);
        }
    } else {
        std::vector<int> chunk_idx;
        try { chunk_idx.reserve((size_t) chunk_max); }
        catch(const std::bad_alloc &) { std::vector<int>().swap(chunk_idx); }
        if(chunk_idx.capacity() >= (size_t) chunk_max) {
            for(int k = 0; k < n && nc < chunk_max; k++) {
                const int j = idx_host[k];
                if(sidx_motion_index_valid(j, source_base, source_end, type_bitmask)) {
                    chunk_idx.push_back(j);
                    nc++;
                }
            }
            const int *cptr = chunk_idx.data();
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) reduction(|:fault) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) nc))
#endif
            for(int k = 0; k < nc; k++) {
                fault |= sidx_prepare_motion_record(tmp[(size_t) k], cptr[k], source_base, source_end, type_bitmask);
            }
        } else {
            for(int k = 0; k < n && nc < chunk_max; k++) {
                const int j = idx_host[k];
                if(sidx_motion_index_valid(j, source_base, source_end, type_bitmask)) {
                    fault |= sidx_prepare_motion_record(tmp[(size_t) nc++], j, source_base, source_end, type_bitmask);
                }
            }
        }
    }
    if(fault) {
        seg->rebuild_needed = 1;
        sidx_clear_pending_motion();
        gizmo_request_controlled_stop(7740, "a particle kept in the neighbour index has a velocity that is not finite, "
                                      "so no search can bound where it is", __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    try {
        for(int k = 0; k < nc; k++) {
            if(tmp[(size_t) k].j >= 0) {g_step_sidx_pending_motion->push_back(tmp[(size_t) k]);}
        }
    } catch(const std::bad_alloc &) {
        seg->rebuild_needed = 1;
        sidx_clear_pending_motion();
        return;
    }
}

/* Per-call state for streamed chunked motion updates (e.g. mechfb fallback): stays on
 * direct ancestor walks while cumulative kicked count fits the path-walk cost model, and
 * switches to deferred single-sweep BVH propagation once the cumulative count exceeds it. */
static long long s_motion_chunk_total = 0;
static int       s_motion_chunk_needs_sweep = 0;

void gpu_step_sidx_raise_motion_chunk(const int *idx_host, int n)
{
    gpu_spatial_index_t *idx = &g_step_sidx;
    if(!idx->owned.valid || idx->owned.rebuild_needed || n <= 0 || !idx_host) {return;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const gpu_index_segment_t *seg = &idx->owned;
    s_motion_chunk_total += (long long) n;
    const double touched_tiles = (s_motion_chunk_total < (long long) seg->ntiles)
                                     ? (double) s_motion_chunk_total : (double) seg->ntiles;
    const int use_walk = !s_motion_chunk_needs_sweep
                      && (touched_tiles * (double) seg->nlevels <= SIDX_PATH_WALK_FACTOR * (double)(seg->ntiles + seg->bvh_nnodes));
    if(!use_walk) {s_motion_chunk_needs_sweep = 1;}
    sidx_raise_members(idx, idx_host, n, SIDX_RAISE_MOTION, /*defer_bvh_sweep=*/use_walk ? 0 : 1);
}

void gpu_step_sidx_finish_motion_raise(void)
{
    gpu_spatial_index_t *idx = &g_step_sidx;
    const int do_sweep = s_motion_chunk_needs_sweep;
    s_motion_chunk_total = 0;
    s_motion_chunk_needs_sweep = 0;
    if(!do_sweep || !idx->owned.valid || idx->owned.rebuild_needed) {return;}
    (void) sidx_widen_all_levels(&idx->owned);
}

/* Hand back a list with no pairs, after a stop has already been requested.  It
 * requests nothing itself, so the first error stays the one reported.  d_active
 * may be left null: the runner reads that as "a stop is pending, return". */
static void ngl_leave_csr_empty(gpu_neighbor_list_t *gnl, int num_active)
{
    /* The row offsets are what makes the empty list readable: every consumer walks
     * offsets[aa]..offsets[aa+1] unconditionally, and only reaches the neighbour
     * array when total_pairs > 0. So when the build fails before the offsets exist,
     * this allocates them here rather than handing back a null row index. The
     * request is (num_active+1) 8-byte slots -- orders of magnitude below the walk
     * scratchpad and the pair list whose failure brings us here -- so it is served
     * from what those releases just returned. Should even that fail, the consumer
     * reads a null row index and dies where it would have died anyway; there is no
     * smaller allocation left to fall back to. */
    if(!gnl->offsets) {
        gnl->offsets = (int64_t *) ngl_alloc_shared((size_t)(num_active + 1) * sizeof(int64_t),
                                                    "ngl_pairs_offsets");
    }
    if(gnl->offsets) {for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}}
    gnl->total_pairs = 0;
}

/* Hand back the empty list under a controlled stop this call requests itself, its message formatted
 * from fmt.  The first stop requested stays the one reported. */
static void ngl_stop_empty(gpu_neighbor_list_t *gnl, int num_active, int code, int line, const char *fmt, ...)
{
    char msg[400];
    va_list args;
    va_start(args, fmt);
    vsnprintf(msg, sizeof(msg), fmt, args);
    va_end(args);
    gizmo_request_controlled_stop(code, msg, __FILE__, line, "gpu_ngb_list_build");
    ngl_leave_csr_empty(gnl, num_active);
}

/* The per-active and per-pair arrays are the largest transients this loop asks for --
 * the walk scratchpad alone is 512 int slots per active particle. When one cannot be
 * had, the node is out of memory at the size this loop needs. Release the transients,
 * leave a VALID EMPTY list (every active with zero neighbours) so that whatever runs
 * between here and the stop draining walks nothing rather than reading a half-built
 * list, and name the buffer that could not be had. */
static void ngl_build_leave_empty(gpu_neighbor_list_t *gnl, int num_active,
                                  double *d_radii, double *d_source_pos,
                                  int *d_scratch, int *d_counts,
                                  const char *what, size_t bytes)
{
    if(d_counts || d_scratch) {Kokkos::fence("ngl_build_leave_empty");}
    if(d_counts)     {gizmo_gpu_free_device_unfenced(d_counts);}
    if(d_scratch)    {gizmo_gpu_free_device_unfenced(d_scratch);}
    if(d_source_pos) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_source_pos);}
    if(d_radii)      {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_radii);}
    ngl_leave_csr_empty(gnl, num_active);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "gpu_ngb_list_build: could not allocate %s (%.1f MB) for %d active particles; "
             "neighbour list left empty",
             what, (double) bytes / (1024.0 * 1024.0), num_active);
    gizmo_request_controlled_stop(7711, msg, __FILE__, __LINE__, __FUNCTION__);
}

/* Keep, in each row, exactly the candidates the loop's pair test accepts: a member of the list's types
 * within R_i of query aa for ONEWAY, within max(R_i, j_radius_scale * r_j) for
 * SYMMETRIC, r_j being the member's reach under the loop's radius policy.  Every candidate must already
 * be current.  Candidates from first_exact on (the imported particles) were found by an exact search, so
 * they are kept as they are.  Rows keep their order and their members' order.  The compaction runs in
 * place in the host copy `ngb`: each row is trimmed on its own, then the kept prefixes move down in row
 * order, which never overwrites a row that has not moved yet; the result replaces the front of the device
 * list. */
static void ngl_trim_rows_to_exact(gpu_neighbor_list_t *gnl, std::vector<int> &ngb, int num_active,
                                   const double *q_pos, const double *q_radius, double radius_factor,
                                   int search_mode, int type_bitmask, mode_b_radius_policy_t radius_policy,
                                   double j_radius_scale, const struct particle_data *Pp, int first_exact)
{
    int64_t *off = gnl->offsets;
    std::vector<int64_t> kept((size_t)num_active);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64)
#endif
    for(int aa = 0; aa < num_active; aa++) {
        const double R = q_radius[aa] * radius_factor;
        int64_t w = off[aa];
        for(int64_t n = off[aa]; n < off[aa + 1]; n++) {
            const int j = ngb[(size_t)n];
            if(j >= first_exact) {ngb[(size_t)w++] = j; continue;}
            const struct particle_data &pj = Pp[j];
            if(!((1 << pj.Type) & type_bitmask)) {continue;}
            const double h_j = (search_mode == NGB_SEARCH_ONEWAY) ? 0.0
                             : nlr_particle_symmetric_radius(pj, radius_policy) * j_radius_scale;
            if(!gx_pair_accept_wrap_and_test(q_pos[aa*3+0] - (double)pj.Pos[0], q_pos[aa*3+1] - (double)pj.Pos[1],
                                             q_pos[aa*3+2] - (double)pj.Pos[2], R, h_j, search_mode)) {continue;}
            ngb[(size_t)w++] = j;
        }
        kept[aa] = w - off[aa];
    }
    int64_t total = 0;
    for(int aa = 0; aa < num_active; aa++) {
        const int64_t start = off[aa];
        off[aa] = total;
        if(total != start && kept[aa] > 0) {memmove(&ngb[(size_t)total], &ngb[(size_t)start], (size_t)kept[aa] * sizeof(int));}
        total += kept[aa];
    }
    off[num_active] = total;
    gnl->total_pairs = total;
    if(total > 0) {
        Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h(ngb.data(), (size_t)total);
        Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d(gnl->neighbors, (size_t)total);
        Kokkos::deep_copy(d, h);
    }
}

/* What a walk reads of one segment, and the frame it reads it in.  root < 0: the walk skips it. */
struct SidxSegmentView {
    const double *rows;
    const sfc_tile_t *tiles;
    int ntiles;
    const int *pool;
    const tile_bvh_node_t *bvh;
    int root;
    struct sfc_walk_frame frame;
};

static struct SidxSegmentView sidx_segment_view(const gpu_index_segment_t &seg, const struct sfc_walk_frame &frame, int walk)
{
    struct SidxSegmentView v;
    v.rows = seg.d_compact_xyzh; v.tiles = seg.d_tiles; v.ntiles = seg.ntiles; v.pool = seg.d_pool; v.bvh = seg.d_bvh;
    v.root = (walk && seg.valid) ? seg.bvh_root : -1;
    v.frame = frame;
    return v;
}

/* The one search of an index: the owned segment, then the ghost segment, each in its own frame, into one
 * output.  Returns the TRUE number of neighbours; stores at most `capacity` of them, the owned ones first
 * (the ghost search stores after them, into what capacity they left), so a list whose true count exceeds
 * the capacity is re-searched in the same order into a larger output. */
KOKKOS_INLINE_FUNCTION
int sidx_search_segments(const struct SidxSegmentView &own, const struct SidxSegmentView &ghost,
                         const double pos[3], double h, double j_radius_scale, int search_mode,
                         int *store, int capacity, size_t out_stride = 1)
{
    const int n_own = (own.root < 0) ? 0
                    : search_neighbors_sfc_gpu(own.rows, pos, h, j_radius_scale, own.tiles, own.ntiles, own.pool,
                                               search_mode, own.bvh, own.root, own.frame, store, capacity,
                                               nullptr, nullptr, nullptr, nullptr, nullptr, ((1u << 6) - 1u), out_stride);
    const int stored = (n_own < capacity) ? n_own : capacity;
    int *ghost_store = (store && stored < capacity) ? (store + (size_t)stored * out_stride) : nullptr;
    const int rem_cap = (store && stored < capacity) ? (capacity - stored) : 0;
    const int n_ghost = (ghost.root < 0) ? 0
                      : search_neighbors_sfc_gpu(ghost.rows, pos, h, j_radius_scale, ghost.tiles, ghost.ntiles, ghost.pool,
                                                 search_mode, ghost.bvh, ghost.root, ghost.frame,
                                                 ghost_store, rem_cap,
                                                 nullptr, nullptr, nullptr, nullptr, nullptr, ((1u << 6) - 1u), out_stride);
    return n_own + n_ghost;
}

#if defined(__CUDA_ARCH__)
KOKKOS_INLINE_FUNCTION
void ngl_cuda_row_lanes(int vlen, int &v_lane, unsigned int &row_mask, unsigned int &below_mask)
{
    const int hw_lane = (int)(threadIdx.x + threadIdx.y * blockDim.x) & 31;
    const int row_base = hw_lane & ~(vlen - 1);
    v_lane = hw_lane & (vlen - 1);
    row_mask = (vlen >= 32) ? 0xffffffffu : (((1u << vlen) - 1u) << row_base);
    below_mask = (v_lane > 0) ? (((1u << v_lane) - 1u) << row_base) : 0u;
}
#endif

/* Row-scoped wavefront/warp synchronization for multi-row teams (never uses team_barrier(),
 * which would deadlock when sibling rows in the same team branch or return early). */
KOKKOS_INLINE_FUNCTION
void ngl_row_vector_sync(int vlen)
{
    (void)vlen;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#elif defined(__CUDA_ARCH__)
    int v_lane = 0;
    unsigned int row_mask = 0u, below_mask = 0u;
    ngl_cuda_row_lanes(vlen, v_lane, row_mask, below_mask);
    (void)v_lane;
    (void)below_mask;
    __syncwarp(row_mask);
#endif
}

/* Exact pair-acceptance predicate shared by inline exact trim (slice_single_exact_fn and
 * ngb_fused*_exact) and standalone/chained GPU trim kernels. Returns j if accepted, -1 else. */
KOKKOS_INLINE_FUNCTION
int ngl_exact_keep(int j, int first_ex, const struct particle_data *P_exact,
                   int type_bitmask, const double pos_i[3], double h_i,
                   double j_rad_scale, int smode, mode_b_radius_policy_t pol)
{
    if(j >= first_ex) {return j;}
    const struct particle_data &pj = P_exact[j];
    if(!((1 << pj.Type) & type_bitmask)) {return -1;}
    const double h_j = (smode == NGB_SEARCH_ONEWAY) ? 0.0
                     : nlr_particle_symmetric_radius(pj, pol) * j_rad_scale;
    return gx_pair_accept_wrap_and_test(pos_i[0] - (double)pj.Pos[0],
                                        pos_i[1] - (double)pj.Pos[1],
                                        pos_i[2] - (double)pj.Pos[2],
                                        h_i, h_j, smode) ? j : -1;
}

/* Optional fused behind-particle collector passed into ngl_compact_rows (eliminates separate
 * ngb_collect_behind_rows HBM CSR pass on N > 256 used_chain builds). */
struct NglBehindCollectArgs {
    bool active = false;
    unsigned int *d_seen = nullptr;
    int *d_behind = nullptr;
    int *d_cnt = nullptr;
    unsigned int gen = 0;
    const struct particle_data *P_dev = nullptr;
    int ghosts_current = 0;
    int ghost_base = 0;
    int num_total = 0;
    integertime t_now = 0;
    const int *status_chk = nullptr;
    const int *gmeta_chk = nullptr;
    int64_t cap = 0;

    KOKKOS_INLINE_FUNCTION
    bool allowed(int64_t total_pairs) const
    {
        return active
            && (cap <= 0 || (total_pairs >= 0 && total_pairs <= cap))
            && !(status_chk && (status_chk[0] || status_chk[1]))
            && !(gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]));
    }

    KOKKOS_INLINE_FUNCTION
    void record(int j) const
    {
        if(j < 0 || j >= num_total) {return;}
        if(ghosts_current && j >= ghost_base) {return;}
        if(P_dev[j].Ti_current == t_now) {return;}
        if(Kokkos::atomic_exchange(&d_seen[j], gen) != gen) {
            const int pos = Kokkos::atomic_fetch_add(d_cnt, 1);
            if(pos >= 0 && pos < num_total) {d_behind[pos] = j;}
        }
    }
};

/* Single-evaluation hardware-ballot vector compaction for Kokkos TeamPolicy(league, rows, vlen).
 * Kokkos maps vector lanes to threadIdx.x and team threads (rows) to threadIdx.y on HIP/CUDA;
 * with power-of-2 vlen dividing the wave/warp width, each row owns contiguous vlen-aligned bits.
 * Caller invariant: all vlen lanes of a row enter with identical row-uniform count (no per-lane
 * divergence before entry). Evaluates eval_item(s) ONCE per item s in [0, count) (avoiding
 * Kokkos::parallel_scan's 2-pass re-evaluation and multi-stage shuffles), preserves exact
 * ascending s order, and calls emit_item(val, base_in + offset) for every accepted item (val >= 0). */
template <class Member, class EvalFn, class EmitFn>
KOKKOS_INLINE_FUNCTION
int ngl_vector_ballot_compact(const Member &team, int count, int vlen, int base_in,
                              EvalFn &&eval_item, EmitFn &&emit_item)
{
    int base = base_in;
#if defined(__HIP_DEVICE_COMPILE__)
    (void)team;
    const int hw_lane = (int)__lane_id();
    const int row_base = hw_lane & ~(vlen - 1);
    const int v_lane = hw_lane & (vlen - 1);
    const uint64_t row_mask = (vlen >= 64) ? ~0ULL : (((1ULL << vlen) - 1ULL) << row_base);
    const uint64_t below_mask = (v_lane > 0) ? (((1ULL << v_lane) - 1ULL) << row_base) : 0ULL;
    for(int chunk = 0; chunk < count; chunk += vlen) {
        const int s = chunk + v_lane;
        const int val = (s < count) ? eval_item(s) : -1;
        const uint64_t hits = __ballot(val >= 0) & row_mask;
        const int before = (int)__popcll(hits & below_mask);
        const int step_added = (int)__popcll(hits);
        if(val >= 0) {emit_item(val, base + before);}
        base += step_added;
    }
    return base - base_in;
#elif defined(__CUDA_ARCH__)
    (void)team;
    int v_lane = 0;
    unsigned int row_mask = 0u, below_mask = 0u;
    ngl_cuda_row_lanes(vlen, v_lane, row_mask, below_mask);
    for(int chunk = 0; chunk < count; chunk += vlen) {
        const int s = chunk + v_lane;
        const int val = (s < count) ? eval_item(s) : -1;
        const unsigned int hits = __ballot_sync(row_mask, val >= 0) & row_mask;
        const int before = (int)__popc(hits & below_mask);
        const int step_added = (int)__popc(hits);
        if(val >= 0) {emit_item(val, base + before);}
        base += step_added;
    }
    return base - base_in;
#else
    (void)vlen;
    int added = 0;
    Kokkos::parallel_scan(Kokkos::ThreadVectorRange(team, count),
        [&](const int s, int &before, const bool final) {
            const int val = eval_item(s);
            if(val >= 0) {
                if(final) {emit_item(val, base + before);}
                before++;
            }
        }, added);
    return added;
#endif
}

/* The same search with several lanes per query.  Each query is one row of a team (a team holds several queries, so
 * a block stays full whatever the lanes per query); the row's lanes all walk the tile index the same way (the walk is
 * deterministic, so they visit the same tiles in the same order), divide each tile's members, and a prefix sum over
 * the row places the accepted ones at the positions the one-lane walk would give them, so the list is identical, order
 * included.  This is the second level of parallelism for a call with fewer queries than lanes: one lane per query
 * leaves most of the device idle on mid-size steps.  Nothing passes between the row's lanes but the prefix sum, so the
 * form needs no synchronisation beyond what Kokkos guarantees for a vector-level scan on every backend. */
template <class Member>
struct TileCandidateStoreTeam {
    const Member &team;
    const double *rows;
    const double *pos_i;
    double h_i, h2_i, j_radius_scale;
    const sfc_tile_t *tiles;
    const int *pool;
    int search_mode;
    struct sfc_walk_frame frame;
    int *store_neighbors;
    int max_store;
    int count;
    size_t out_stride;
    int vlen;

    KOKKOS_INLINE_FUNCTION
    void operator()(int tile_idx)
    {
        const sfc_tile_t *tile = &tiles[tile_idx];
        const int base = count;
        const int added = ngl_vector_ballot_compact(team, tile->count, vlen, base,
            [&](const int s) {
                return tile_member_accepted(rows, pos_i, h_i, h2_i, j_radius_scale, tile, pool, s, search_mode, frame,
                                            nullptr, (1u << 6) - 1u);
            },
            [&](const int j, const int pos) {
                if(store_neighbors && pos < max_store) {
                    store_neighbors[(size_t)pos * out_stride] = j;
                }
            });
        count = base + added;
    }
};

template <class Member>
KOKKOS_INLINE_FUNCTION
int sidx_search_segment_team(const Member &team, const struct SidxSegmentView &seg, const double pos[3], double h,
                             double j_radius_scale, int search_mode, int *store, int capacity, int vlen, size_t out_stride = 1)
{
    if(seg.root < 0) return 0;
    TileCandidateStoreTeam<Member> visit{team, seg.rows, pos, h, h * h, j_radius_scale, seg.tiles, seg.pool, search_mode,
                                         seg.frame, store, capacity, 0, out_stride, vlen};
    bvh_walk_tiles(pos, h, j_radius_scale, search_mode, seg.bvh, seg.root, nullptr, (1u << 6) - 1u, nullptr, nullptr,
                   visit, seg.frame);
    return visit.count;
}

template <class Member>
KOKKOS_INLINE_FUNCTION
int sidx_search_segment_root_team_lds(const Member &team, const struct SidxSegmentView &seg, int root,
                                      const double pos[3], double h,
                                      double j_radius_scale, int search_mode, int *store, int capacity,
                                      int *row_stack, int vlen, size_t out_stride = 1)
{
    if(root < 0) return 0;
    TileCandidateStoreTeam<Member> visit{team, seg.rows, pos, h, h * h, j_radius_scale, seg.tiles, seg.pool, search_mode,
                                         seg.frame, store, capacity, 0, out_stride, vlen};
    bvh_walk_tiles_team_lds(pos, h, j_radius_scale, search_mode, seg.bvh, root, nullptr, (1u << 6) - 1u,
                            visit, seg.frame, row_stack, vlen);
    return visit.count;
}

template <class Member>
KOKKOS_INLINE_FUNCTION
int sidx_search_segment_team_lds(const Member &team, const struct SidxSegmentView &seg, const double pos[3], double h,
                                 double j_radius_scale, int search_mode, int *store, int capacity,
                                 int *row_stack, int vlen, size_t out_stride = 1)
{
    return sidx_search_segment_root_team_lds(team, seg, seg.root, pos, h, j_radius_scale, search_mode,
                                             store, capacity, row_stack, vlen, out_stride);
}

/* sidx_search_segments with a row of lanes per query: the owned segment, then the ghost segment, as the one-lane form. */
template <class Member>
KOKKOS_INLINE_FUNCTION
int sidx_search_segments_team(const Member &team, const struct SidxSegmentView &own, const struct SidxSegmentView &ghost,
                              const double pos[3], double h, double j_radius_scale, int search_mode, int *store, int capacity,
                              int vlen, size_t out_stride = 1)
{
    const int n_own = sidx_search_segment_team(team, own, pos, h, j_radius_scale, search_mode, store, capacity, vlen, out_stride);
    const int stored = (n_own < capacity) ? n_own : capacity;
    int *ghost_store = (store && stored < capacity) ? (store + (size_t)stored * out_stride) : nullptr;
    const int rem_cap = (store && stored < capacity) ? (capacity - stored) : 0;
    const int n_ghost = sidx_search_segment_team(team, ghost, pos, h, j_radius_scale, search_mode, ghost_store, rem_cap, vlen, out_stride);
    return n_own + n_ghost;
}

template <class Member>
KOKKOS_INLINE_FUNCTION
int sidx_search_segments_team_lds(const Member &team, const struct SidxSegmentView &own, const struct SidxSegmentView &ghost,
                                  const double pos[3], double h, double j_radius_scale, int search_mode, int *store, int capacity,
                                  int *row_stack, int vlen, size_t out_stride = 1)
{
    const int n_own = sidx_search_segment_team_lds(team, own, pos, h, j_radius_scale, search_mode, store, capacity,
                                                   row_stack, vlen, out_stride);
    const int stored = (n_own < capacity) ? n_own : capacity;
    int *ghost_store = (store && stored < capacity) ? (store + (size_t)stored * out_stride) : nullptr;
    const int rem_cap = (store && stored < capacity) ? (capacity - stored) : 0;
    const int n_ghost = sidx_search_segment_team_lds(team, ghost, pos, h, j_radius_scale, search_mode, ghost_store, rem_cap,
                                                     row_stack, vlen, out_stride);
    return n_own + n_ghost;
}

/* Named file-scope functor template for ngb_fused_rows* (NVCC/CUDA forbids defining
 * __host__ __device__ lambdas inside generic lambdas; a named template functor compiles
 * cleanly across HIP, CUDA nvcc, and CPU OpenMP with identical register layout). */
template <bool kUseLds, bool kExact>
struct NglFusedRowsFn {
    int n_active_q;
    int scratch_stride;
    size_t scratch_stride_q;
    int lanes_per_query;
    int smode;
    double sr_fac;
    double j_rad_scale;
    const double *radii;
    const double *src_pos;
    struct SidxSegmentView own_walk;
    struct SidxSegmentView ghost_walk;
    int *scratch;
    int *counts;
    const int *status_chk;
    const int *gmeta_chk;
    const struct particle_data *P_exact;
    int tbm_exact;
    mode_b_radius_policy_t pol_exact;
    int first_ex_exact;

    KOKKOS_INLINE_FUNCTION
    void operator()(const Kokkos::TeamPolicy<>::member_type &team) const
    {
        using NglScratchI = Kokkos::View<int *, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        const int aa = team.league_rank() * team.team_size() + team.team_rank();
        if(aa >= n_active_q) {return;} /* the last team's spare rows (every lane of a row leaves together) */
        if constexpr (kExact) {
            if((status_chk && (status_chk[0] || status_chk[1]))
               || (gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))) {
                Kokkos::single(Kokkos::PerThread(team), [&]() {counts[aa] = 0;});
                return;
            }
        }
        const double h_i = radii[aa] * sr_fac;
        const double pos_i[3] = {src_pos[aa*3+0], src_pos[aa*3+1], src_pos[aa*3+2]};
        int cnt = 0;
        if constexpr (kUseLds) {
            NglScratchI row_stack(team.thread_scratch(0), TILE_BVH_STACK_SIZE);
            cnt = sidx_search_segments_team_lds(team, own_walk, ghost_walk, pos_i, h_i, j_rad_scale, smode,
                                                &scratch[aa], scratch_stride, row_stack.data(),
                                                lanes_per_query, scratch_stride_q);
        } else {
            cnt = sidx_search_segments_team(team, own_walk, ghost_walk, pos_i, h_i, j_rad_scale, smode,
                                            &scratch[aa], scratch_stride, lanes_per_query, scratch_stride_q);
        }
        if constexpr (kExact) {
            if(cnt > 0 && cnt <= scratch_stride) {
                /* Row-scoped sync makes all lanes' stores to scratch[aa + k*scratch_stride_q]
                 * visible before ballot compaction overwrites in-place (pos <= k). Overflow rows
                 * (cnt > scratch_stride) keep raw counts for unfiltered replay consistency. */
                ngl_row_vector_sync(lanes_per_query);
                cnt = ngl_vector_ballot_compact(team, cnt, lanes_per_query, 0,
                    [&](const int k) {
                        const int j = scratch[(size_t)k * scratch_stride_q + (size_t)aa];
                        return ngl_exact_keep(j, first_ex_exact, P_exact, tbm_exact,
                                              pos_i, h_i, j_rad_scale, smode, pol_exact);
                    },
                    [&](const int j, const int pos) {
                        scratch[(size_t)pos * scratch_stride_q + (size_t)aa] = j;
                    });
            }
        }
        Kokkos::single(Kokkos::PerThread(team), [&]() {counts[aa] = cnt;});
    }
};

/* Lanes per query for the fused neighbour-list walk: as many as the device has lanes to spare for this many
 * queries (a power of two), up to min(TILE_TARGET_SIZE, vector_length_max()) (64 on HIP, 32 on CUDA);
 * 1 -- the one-lane walk -- on a host backend or when the queries alone fill the device. */
static int ngl_walk_lanes_per_query(int num_active)
{
    if(gizmo_gpu_default_space_is_host() || num_active <= 0) {return 1;}
    const int vmax = Kokkos::TeamPolicy<>::vector_length_max();
    const int cap = (vmax < TILE_TARGET_SIZE) ? vmax : TILE_TARGET_SIZE;
    const long long spare = (long long) gizmo_gpu_lane_count() / (long long) num_active;
    int w = 1;
    while(2 * w <= cap && 2 * w <= spare) {w *= 2;}
    return w;
}

/* Internal list-builder implementation; max_pairs/fit_sources bound is used by batched group search. */
static void ngl_build_impl(struct particle_data *P_shared, int num_total, int *active_indices_host, int num_active,
                           int search_mode, int type_bitmask, gpu_neighbor_list_t *gnl, gpu_spatial_index_t *cached_idx,
                           double search_radius_factor, const double *search_radii_host, const double *source_positions_host,
                           const char *caller_label, double j_kernel_radius_scale, mode_b_radius_policy_t radius_policy,
                           int64_t max_pairs, int *fit_sources, bool recycle_csr = false, bool canonical_query_rows = false,
                           const int *device_ids = nullptr, const double *device_radii = nullptr,
                           bool raw_query_kernel_radius = false, bool host_only_empty_offsets = false);
/* =========================================================================
 * Persistent device scratch/query pool for ngl_build_impl() (GPU NGL builds).
 *
 * Eliminates per-call cudaMalloc/cudaFree (>32 MiB device_cache ceiling) for
 * d_scratch, d_counts, d_radii, and d_source_pos across repeated sub-step NGL
 * builds (turb256, FIF, STARFORGE, m13). Strictly capped at <= 262,144 active
 * rows (~521 MiB/rank max) and guarded by gizmo_device_has_room(..., 0.35) +
 * an in_use borrow guard so OOM trim never reclaims live buffers. Larger full-
 * step spikes fall back transparently to transient device allocation.
 * ========================================================================= */
namespace {

static constexpr size_t NGL_SCRATCH_POOL_MAX_ACTIVE = 1048576ULL;
static inline size_t ngl_scratch_pool_max_active(void) { return NGL_SCRATCH_POOL_MAX_ACTIVE; }
static constexpr int NGL_SCRATCH_STRIDE_WIDE = 512;
static constexpr int NGL_SCRATCH_STRIDE_NARROW = 128;
static constexpr size_t NGL_SCRATCH_POOL_MAX_ELEMS = NGL_SCRATCH_POOL_MAX_ACTIVE * (size_t)NGL_SCRATCH_STRIDE_NARROW; /* 512 MiB cap */
static inline int ngl_scratch_stride_for(size_t na) {
    return (na <= 262144ULL) ? NGL_SCRATCH_STRIDE_WIDE : NGL_SCRATCH_STRIDE_NARROW;
}
static const std::string g_ngl_pool_fence_lbl("ngl_scratch_pool_trim");

struct NglBuildScratchPool {
    int    *scratch     = nullptr;
    size_t  scratch_cap = 0;   /* ints */
    int    *counts      = nullptr;
    size_t  counts_cap  = 0;   /* ints */
    double *radii       = nullptr;
    size_t  radii_cap   = 0;   /* doubles */
    double *src_pos     = nullptr;
    size_t  src_pos_cap = 0;   /* doubles */
    /* GPU-native lazy-drift + exact-trim scratch buffers (eliminates host D2H/H2D CSR bounces). */
    unsigned int *drift_seen     = nullptr;
    size_t        drift_seen_cap = 0;
    unsigned int  drift_seen_gen = 0;
    int          *drift_behind     = nullptr;
    size_t        drift_behind_cap = 0;
    int          *drift_cnt        = nullptr;
    int          *drift_cnt_pin    = nullptr;
    int64_t      *trim_kept        = nullptr;
    size_t        trim_kept_cap    = 0;
    int64_t      *trim_off_pin     = nullptr;
    size_t        trim_off_pin_cap = 0;
    unsigned char *trim_keep       = nullptr;
    size_t         trim_keep_cap   = 0;
    int           *trim_spare      = nullptr;
    int64_t        trim_spare_cap  = 0;
    int           *ngl_status_d    = nullptr; /* [0]=raise_fault, [1]=query_not_current, [2..3]=reserved */
    int           *ngl_status_pin  = nullptr;
    int           *ovf_rows        = nullptr; /* overflow row IDs for team-parallel BVH replay in ngl_compact_rows */
    size_t         ovf_rows_cap    = 0;
    int           *ovf_cnt         = nullptr; /* 4 ints; [0..1] ping-pong overflow counters (default stream only) */
    int           *ovf_cnt_pin     = nullptr; /* 1-int pinned staging for inline_exact_trim_rows overflow check */
    int            ovf_slot        = 0;
    void          *slice_buf       = nullptr; /* single <=64 KiB alloc: int64_t offsets[4097] + int counts[4096] */
    int           *slice_cand      = nullptr; /* 4 MiB adaptive single-pass slice candidate store (NGL_SLICE_CAND_INTS) */
    int           *slice_meta_d    = nullptr; /* [0]=fast_ok, [1]=ovf */
    int           *slice_meta_pin  = nullptr;
    std::vector<int> drift_behind_host;
    int    *active_gas        = nullptr;
    size_t  active_gas_cap    = 0;
    int     active_gas_in_use = 0;
    int     query_in_use      = 0;
    int     scratch_in_use    = 0;
    int     drift_in_use      = 0;
    int     drift_host_in_use = 0;
    int     trim_in_use       = 0;
    int     status_in_use     = 0;
    int     slice_in_use      = 0;
    int     acquiring         = 0;
    int     closed            = 0;
};

static NglBuildScratchPool g_ngl_scratch_pool;

static void ngl_scratch_pool_free_scratch_unfenced(void)
{
    if(g_ngl_scratch_pool.scratch) {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.scratch); g_ngl_scratch_pool.scratch = nullptr; g_ngl_scratch_pool.scratch_cap = 0;}
    if(g_ngl_scratch_pool.counts)  {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.counts);  g_ngl_scratch_pool.counts  = nullptr; g_ngl_scratch_pool.counts_cap  = 0;}
}

static void ngl_scratch_pool_free_query_unfenced(void)
{
    if(g_ngl_scratch_pool.src_pos) {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.src_pos); g_ngl_scratch_pool.src_pos = nullptr; g_ngl_scratch_pool.src_pos_cap = 0;}
    if(g_ngl_scratch_pool.radii)   {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.radii);   g_ngl_scratch_pool.radii   = nullptr; g_ngl_scratch_pool.radii_cap   = 0;}
}

static void ngl_scratch_pool_free_drift_unfenced(void)
{
    if(g_ngl_scratch_pool.drift_seen)    {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.drift_seen);    g_ngl_scratch_pool.drift_seen    = nullptr; g_ngl_scratch_pool.drift_seen_cap    = 0; g_ngl_scratch_pool.drift_seen_gen = 0;}
    if(g_ngl_scratch_pool.drift_behind)  {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.drift_behind);  g_ngl_scratch_pool.drift_behind  = nullptr; g_ngl_scratch_pool.drift_behind_cap  = 0;}
    if(g_ngl_scratch_pool.drift_cnt)     {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.drift_cnt);     g_ngl_scratch_pool.drift_cnt     = nullptr;}
    if(g_ngl_scratch_pool.drift_cnt_pin) {gizmo_gpu_free_pinned_host(g_ngl_scratch_pool.drift_cnt_pin);     g_ngl_scratch_pool.drift_cnt_pin = nullptr;}
}

static void ngl_scratch_pool_free_trim_unfenced(void)
{
    auto &pool = g_ngl_scratch_pool;
    if(pool.trim_spare) {
        gizmo_gpu_free_device_unfenced(pool.trim_spare);
        pool.trim_spare = nullptr;
        pool.trim_spare_cap = 0;
    }
    if(g_ngl_scratch_pool.trim_kept)    {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.trim_kept);    g_ngl_scratch_pool.trim_kept    = nullptr; g_ngl_scratch_pool.trim_kept_cap    = 0;}
    if(g_ngl_scratch_pool.trim_off_pin) {gizmo_gpu_free_pinned_host(g_ngl_scratch_pool.trim_off_pin);     g_ngl_scratch_pool.trim_off_pin = nullptr; g_ngl_scratch_pool.trim_off_pin_cap = 0;}
    if(g_ngl_scratch_pool.trim_keep)    {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.trim_keep);    g_ngl_scratch_pool.trim_keep    = nullptr; g_ngl_scratch_pool.trim_keep_cap    = 0;}
}

static void ngl_scratch_pool_free_active_gas_unfenced(void)
{
    auto &pool = g_ngl_scratch_pool;
    if(pool.active_gas) {
        gizmo_gpu_free_device_unfenced(pool.active_gas);
        pool.active_gas = nullptr;
        pool.active_gas_cap = 0;
    }
}

static void ngl_scratch_pool_free_status_unfenced(void)
{
    if(g_ngl_scratch_pool.ngl_status_d)   {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.ngl_status_d);   g_ngl_scratch_pool.ngl_status_d   = nullptr;}
    if(g_ngl_scratch_pool.ngl_status_pin) {gizmo_gpu_free_pinned_host(g_ngl_scratch_pool.ngl_status_pin);     g_ngl_scratch_pool.ngl_status_pin = nullptr;}
}

static constexpr size_t NGL_OVF_POOL_MAX_ACTIVE = 4194304ULL; /* 16 MiB cap */
static constexpr int    NGL_SLICE_MAX_TOTAL     = 4096;
static constexpr size_t NGL_SLICE_CAND_INTS     = 1048576ULL; /* 4 MiB adaptive single-pass candidate store (>=256/slice at 4096 slices) */
static_assert(NGL_SLICE_CAND_INTS / NGL_SLICE_MAX_TOTAL >= 16u, "NGL_SLICE_CAND_INTS must provide >=16 slots per slice");
static bool g_ngl_drift_async_primed = false;

static void ngl_scratch_pool_free_slice_unfenced(void)
{
    if(g_ngl_scratch_pool.slice_buf)      {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.slice_buf);      g_ngl_scratch_pool.slice_buf      = nullptr;}
    if(g_ngl_scratch_pool.slice_cand)     {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.slice_cand);     g_ngl_scratch_pool.slice_cand     = nullptr;}
    if(g_ngl_scratch_pool.slice_meta_d)   {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.slice_meta_d);   g_ngl_scratch_pool.slice_meta_d   = nullptr;}
    if(g_ngl_scratch_pool.slice_meta_pin) {gizmo_gpu_free_pinned_host(g_ngl_scratch_pool.slice_meta_pin);     g_ngl_scratch_pool.slice_meta_pin = nullptr;}
}

static bool ngl_scratch_pool_ensure_slice_single(int **cand_out, int **meta_d_out, int **meta_pin_out)
{
    if(g_ngl_scratch_pool.closed || g_ngl_scratch_pool.slice_in_use || gizmo_gpu_default_space_is_host()) {return false;}
    if(!g_ngl_scratch_pool.slice_cand || !g_ngl_scratch_pool.slice_meta_d || !g_ngl_scratch_pool.slice_meta_pin) {
        struct AcqGuard {
            int &f;
            explicit AcqGuard(int &flag) : f(flag) {f = 1;}
            ~AcqGuard() {f = 0;}
        } acq(g_ngl_scratch_pool.acquiring);
        size_t need = 0;
        constexpr size_t kCandBytes = NGL_SLICE_CAND_INTS * sizeof(int);
        constexpr size_t kMetaBytes = 2u * sizeof(int);
        if(!g_ngl_scratch_pool.slice_cand)   {need += kCandBytes;}
        if(!g_ngl_scratch_pool.slice_meta_d) {need += 65536u;}
        if(need > 0 && !gizmo_device_has_room(need, 0.25)) {return false;}
        bool alloc_cand = false, alloc_meta_d = false;
        if(!g_ngl_scratch_pool.slice_cand) {
            g_ngl_scratch_pool.slice_cand = (int *)gizmo_gpu_alloc_device(kCandBytes, "ngl_slice_cand");
            if(!g_ngl_scratch_pool.slice_cand) {return false;}
            alloc_cand = true;
        }
        if(!g_ngl_scratch_pool.slice_meta_d) {
            g_ngl_scratch_pool.slice_meta_d = (int *)gizmo_gpu_alloc_device(kMetaBytes, "ngl_slice_meta_d");
            if(!g_ngl_scratch_pool.slice_meta_d) {
                if(alloc_cand) {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.slice_cand); g_ngl_scratch_pool.slice_cand = nullptr;}
                return false;
            }
            alloc_meta_d = true;
        }
        if(!g_ngl_scratch_pool.slice_meta_pin) {
            g_ngl_scratch_pool.slice_meta_pin = (int *)gizmo_gpu_alloc_pinned_host(kMetaBytes, "ngl_slice_meta_pin");
            if(!g_ngl_scratch_pool.slice_meta_pin) {
                if(alloc_meta_d) {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.slice_meta_d); g_ngl_scratch_pool.slice_meta_d = nullptr;}
                if(alloc_cand)   {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.slice_cand);   g_ngl_scratch_pool.slice_cand   = nullptr;}
                return false;
            }
        }
    }
    *cand_out     = g_ngl_scratch_pool.slice_cand;
    *meta_d_out   = g_ngl_scratch_pool.slice_meta_d;
    *meta_pin_out = g_ngl_scratch_pool.slice_meta_pin;
    return true;
}

static bool ngl_scratch_pool_ensure_slice(int **counts_out, int64_t **offsets_out)
{
    if(g_ngl_scratch_pool.closed || g_ngl_scratch_pool.slice_in_use || gizmo_gpu_default_space_is_host()) {return false;}
    constexpr size_t kOffsetsBytes = (size_t)(NGL_SLICE_MAX_TOTAL + 1) * sizeof(int64_t);
    constexpr size_t kCountsBytes  = (size_t)NGL_SLICE_MAX_TOTAL * sizeof(int);
    constexpr size_t kTotalBytes   = kOffsetsBytes + kCountsBytes; /* 49,160 B <= single 64 KiB pool class */
    constexpr size_t kBudgetBytes  = (kTotalBytes + 65535ULL) & ~65535ULL;
    if(!g_ngl_scratch_pool.slice_buf) {
        struct AcqGuard {
            int &f;
            explicit AcqGuard(int &flag) : f(flag) {f = 1;}
            ~AcqGuard() {f = 0;}
        } acq(g_ngl_scratch_pool.acquiring);
        if(!gizmo_device_has_room(kBudgetBytes, 0.25)) {return false;}
        g_ngl_scratch_pool.slice_buf = gizmo_gpu_alloc_device(kTotalBytes, "ngl_slice_buf");
        if(!g_ngl_scratch_pool.slice_buf) {return false;}
    }
    int64_t *off_ptr = static_cast<int64_t *>(g_ngl_scratch_pool.slice_buf);
    *offsets_out = off_ptr;
    *counts_out  = reinterpret_cast<int *>(off_ptr + (NGL_SLICE_MAX_TOTAL + 1));
    return true;
}

static void ngl_scratch_pool_free_ovf_unfenced(bool free_pin = false)
{
    if(g_ngl_scratch_pool.ovf_rows)    {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.ovf_rows); g_ngl_scratch_pool.ovf_rows = nullptr; g_ngl_scratch_pool.ovf_rows_cap = 0;}
    if(g_ngl_scratch_pool.ovf_cnt)     {gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.ovf_cnt);  g_ngl_scratch_pool.ovf_cnt  = nullptr;}
    if(free_pin && g_ngl_scratch_pool.ovf_cnt_pin) {
        gizmo_gpu_free_pinned_host(g_ngl_scratch_pool.ovf_cnt_pin);
        g_ngl_scratch_pool.ovf_cnt_pin = nullptr;
    }
    g_ngl_scratch_pool.ovf_slot = 0;
}

/* Default-stream only: relies on in-order execution on Kokkos::DefaultExecutionSpace()
 * (matching gpu_ngb_build_scratch_trim_if_idle()'s default-stream fence). When allow_alloc
 * is false (mid-chain speculative callers), succeeds only if pre-warmed buffers already fit. */
static bool ngl_scratch_pool_ensure_ovf(const Kokkos::DefaultExecutionSpace &exec, size_t na,
                                        int **ovf_rows_out, int **ovf_cnt_out, bool allow_alloc = true)
{
    if(g_ngl_scratch_pool.closed || na == 0 || na > NGL_OVF_POOL_MAX_ACTIVE) {return false;}
    if(g_ngl_scratch_pool.ovf_cnt && g_ngl_scratch_pool.ovf_rows && na <= g_ngl_scratch_pool.ovf_rows_cap) {
        if(ovf_rows_out) {*ovf_rows_out = g_ngl_scratch_pool.ovf_rows;}
        if(ovf_cnt_out)  {*ovf_cnt_out  = g_ngl_scratch_pool.ovf_cnt;}
        return true;
    }
    if(!allow_alloc) {return false;}
    struct AcqGuard {
        int &f;
        explicit AcqGuard(int &flag) : f(flag) {f = 1;}
        ~AcqGuard() {f = 0;}
    } acq(g_ngl_scratch_pool.acquiring);

    size_t add_bytes = 0;
    size_t grow_r = g_ngl_scratch_pool.ovf_rows_cap;
    if(na > grow_r || !g_ngl_scratch_pool.ovf_rows) {
        grow_r = (grow_r > 0 && na < grow_r * 2) ? (grow_r * 2) : na;
        if(grow_r > NGL_OVF_POOL_MAX_ACTIVE) {grow_r = NGL_OVF_POOL_MAX_ACTIVE;}
        add_bytes += grow_r * sizeof(int);
    }
    if(!g_ngl_scratch_pool.ovf_cnt) {add_bytes += 4u * sizeof(int);}
    if(add_bytes > 0 && !gizmo_device_has_room(add_bytes, 0.25)) {return false;}

    struct OvfDevGuard {
        void *ptr = nullptr;
        ~OvfDevGuard() {if(ptr) {gizmo_gpu_free_device_unfenced(ptr);}}
        void *release() {void *p = ptr; ptr = nullptr; return p;}
    };

    if(!g_ngl_scratch_pool.ovf_cnt) {
        OvfDevGuard nc_g;
        nc_g.ptr = gizmo_gpu_alloc_device(4u * sizeof(int), "ngl_pool_ovf_cnt");
        if(!nc_g.ptr) {return false;}
        Kokkos::deep_copy(exec,
            Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((int *)nc_g.ptr, 4), 0);
        g_ngl_scratch_pool.ovf_cnt = (int *)nc_g.release();
        g_ngl_scratch_pool.ovf_slot = 0;
    }
    if(na > g_ngl_scratch_pool.ovf_rows_cap || !g_ngl_scratch_pool.ovf_rows) {
        OvfDevGuard nr_g;
        nr_g.ptr = gizmo_gpu_alloc_device(grow_r * sizeof(int), "ngl_pool_ovf_rows");
        if(!nr_g.ptr && grow_r > na) {
            grow_r = na;
            nr_g.ptr = gizmo_gpu_alloc_device(grow_r * sizeof(int), "ngl_pool_ovf_rows");
        }
        if(!nr_g.ptr) {return false;}
        if(g_ngl_scratch_pool.ovf_rows) {
            exec.fence("ngl_ovf_rows_grow");
            gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.ovf_rows);
        }
        g_ngl_scratch_pool.ovf_rows = (int *)nr_g.release();
        g_ngl_scratch_pool.ovf_rows_cap = grow_r;
    }
    if(ovf_rows_out) {*ovf_rows_out = g_ngl_scratch_pool.ovf_rows;}
    if(ovf_cnt_out)  {*ovf_cnt_out  = g_ngl_scratch_pool.ovf_cnt;}
    return true;
}

static bool ngl_scratch_pool_ensure_status(void)
{
    if(g_ngl_scratch_pool.closed || g_ngl_scratch_pool.status_in_use || gizmo_gpu_default_space_is_host()) {return false;}
    if(g_ngl_scratch_pool.ngl_status_d && g_ngl_scratch_pool.ngl_status_pin) {return true;}
    struct AcqGuard {
        int &f;
        explicit AcqGuard(int &flag) : f(flag) {f = 1;}
        ~AcqGuard() {f = 0;}
    } acq(g_ngl_scratch_pool.acquiring);
    if(!g_ngl_scratch_pool.ngl_status_d) {
        g_ngl_scratch_pool.ngl_status_d = (int *)gizmo_gpu_alloc_device(4u * sizeof(int), "ngl_status_d");
        if(!g_ngl_scratch_pool.ngl_status_d) {return false;}
    }
    if(!g_ngl_scratch_pool.ngl_status_pin) {
        g_ngl_scratch_pool.ngl_status_pin = (int *)gizmo_gpu_alloc_pinned_host(4u * sizeof(int), "ngl_status_pin");
        if(!g_ngl_scratch_pool.ngl_status_pin) {return false;}
    }
    return true;
}

static void ngl_scratch_pool_free_unfenced(void)
{
    if(!g_ngl_scratch_pool.active_gas_in_use) {ngl_scratch_pool_free_active_gas_unfenced();}
    ngl_scratch_pool_free_scratch_unfenced();
    ngl_scratch_pool_free_query_unfenced();
    ngl_scratch_pool_free_drift_unfenced();
    std::vector<int>().swap(g_ngl_scratch_pool.drift_behind_host);
    ngl_scratch_pool_free_trim_unfenced();
    ngl_scratch_pool_free_status_unfenced();
    ngl_scratch_pool_free_ovf_unfenced(/*free_pin=*/true);
    ngl_scratch_pool_free_slice_unfenced();
}

static bool ngl_scratch_pool_ensure_query(size_t na, double **radii_out, double **src_pos_out)
{
    const size_t max_active = ngl_scratch_pool_max_active();
    if(g_ngl_scratch_pool.closed || g_ngl_scratch_pool.query_in_use || na == 0 || na > max_active) {return false;}
    struct AcqGuard {
        int &f;
        explicit AcqGuard(int &flag) : f(flag) {f = 1;}
        ~AcqGuard() {f = 0;}
    } acq(g_ngl_scratch_pool.acquiring);

    const size_t want_r = na;
    const size_t want_p = na * 3ULL;
    size_t add_bytes = 0;
    size_t grow_r = g_ngl_scratch_pool.radii_cap;
    size_t grow_p = g_ngl_scratch_pool.src_pos_cap;
    if(want_r > grow_r || !g_ngl_scratch_pool.radii) {
        grow_r = (grow_r > 0 && want_r < grow_r * 2) ? (grow_r * 2) : want_r;
        if(grow_r > max_active) {grow_r = max_active;}
        add_bytes += grow_r * sizeof(double);
    }
    if(want_p > grow_p || !g_ngl_scratch_pool.src_pos) {
        grow_p = (grow_p > 0 && want_p < grow_p * 2) ? (grow_p * 2) : want_p;
        if(grow_p > max_active * 3ULL) {grow_p = max_active * 3ULL;}
        add_bytes += grow_p * sizeof(double);
    }
    if(add_bytes > 0 && !gizmo_device_has_room(add_bytes, 0.35)) {return false;}

    if(want_r > g_ngl_scratch_pool.radii_cap || !g_ngl_scratch_pool.radii) {
        double *nr = (double *) gizmo_gpu_alloc_device(grow_r * sizeof(double), "ngl_pool_radii");
        if(!nr && grow_r > want_r) {
            grow_r = want_r;
            nr = (double *) gizmo_gpu_alloc_device(grow_r * sizeof(double), "ngl_pool_radii");
        }
        if(!nr) {return false;}
        if(g_ngl_scratch_pool.radii) {gizmo_gpu_free_device(g_ngl_scratch_pool.radii);}
        g_ngl_scratch_pool.radii = nr;
        g_ngl_scratch_pool.radii_cap = grow_r;
    }
    if(want_p > g_ngl_scratch_pool.src_pos_cap || !g_ngl_scratch_pool.src_pos) {
        double *np = (double *) gizmo_gpu_alloc_device(grow_p * sizeof(double), "ngl_pool_src_pos");
        if(!np && grow_p > want_p) {
            grow_p = want_p;
            np = (double *) gizmo_gpu_alloc_device(grow_p * sizeof(double), "ngl_pool_src_pos");
        }
        if(!np) {return false;}
        if(g_ngl_scratch_pool.src_pos) {gizmo_gpu_free_device(g_ngl_scratch_pool.src_pos);}
        g_ngl_scratch_pool.src_pos = np;
        g_ngl_scratch_pool.src_pos_cap = grow_p;
    }
    *radii_out   = g_ngl_scratch_pool.radii;
    *src_pos_out = g_ngl_scratch_pool.src_pos;
    return true;
}

static bool ngl_scratch_pool_ensure_scratch(size_t na, int scratch_stride, int **scratch_out, int **counts_out)
{
    const size_t max_active = ngl_scratch_pool_max_active();
    if(g_ngl_scratch_pool.closed || g_ngl_scratch_pool.scratch_in_use || na == 0 || na > max_active) {return false;}
    struct AcqGuard {
        int &f;
        explicit AcqGuard(int &flag) : f(flag) {f = 1;}
        ~AcqGuard() {f = 0;}
    } acq(g_ngl_scratch_pool.acquiring);

    const size_t want_s = na * (size_t) scratch_stride;
    const size_t want_c = na;
    size_t add_bytes = 0;
    size_t grow_s = g_ngl_scratch_pool.scratch_cap;
    size_t grow_c = g_ngl_scratch_pool.counts_cap;
    if(want_s > grow_s || !g_ngl_scratch_pool.scratch) {
        grow_s = (grow_s > 0 && want_s < grow_s * 2) ? (grow_s * 2) : want_s;
        if(grow_s > NGL_SCRATCH_POOL_MAX_ELEMS) {
            grow_s = NGL_SCRATCH_POOL_MAX_ELEMS;
        }
        add_bytes += grow_s * sizeof(int);
    }
    if(want_c > grow_c || !g_ngl_scratch_pool.counts) {
        grow_c = (grow_c > 0 && want_c < grow_c * 2) ? (grow_c * 2) : want_c;
        if(grow_c > max_active) {grow_c = max_active;}
        add_bytes += grow_c * sizeof(int);
    }
    if(g_ngl_scratch_pool.scratch && g_ngl_scratch_pool.scratch_cap > want_s) {
        /* If an oversized retained scratchpad sits in tight HBM, release it before borrowing so
         * the smaller build uses exact-size scratch and leaves headroom for the CSR allocation. */
        const size_t excess_bytes = (g_ngl_scratch_pool.scratch_cap - want_s) * sizeof(int);
        if(!gizmo_device_has_room(excess_bytes, 0.35)) {
            try { Kokkos::DefaultExecutionSpace().fence(g_ngl_pool_fence_lbl); } catch(...) { return false; }
            ngl_scratch_pool_free_scratch_unfenced();
            return false;
        }
    }
    if(add_bytes > 0 && !gizmo_device_has_room(add_bytes, 0.35)) {
        /* Free idle undersized scratch/counts before re-checking headroom so a retained
         * smaller scratchpad never blocks a larger build that fits once reclaimed. */
        if(g_ngl_scratch_pool.scratch || g_ngl_scratch_pool.counts) {
            try { Kokkos::DefaultExecutionSpace().fence(g_ngl_pool_fence_lbl); } catch(...) { return false; }
            ngl_scratch_pool_free_scratch_unfenced();
            if(!gizmo_device_has_room(add_bytes, 0.35)) {return false;}
        } else {
            return false;
        }
    }

    if(want_s > g_ngl_scratch_pool.scratch_cap || !g_ngl_scratch_pool.scratch) {
        int *ns = (int *) gizmo_gpu_alloc_device(grow_s * sizeof(int), "ngl_pool_scratch");
        if(!ns && grow_s > want_s) {
            grow_s = want_s;
            ns = (int *) gizmo_gpu_alloc_device(grow_s * sizeof(int), "ngl_pool_scratch");
        }
        if(!ns) {return false;}
        if(g_ngl_scratch_pool.scratch) {gizmo_gpu_free_device(g_ngl_scratch_pool.scratch);}
        g_ngl_scratch_pool.scratch = ns;
        g_ngl_scratch_pool.scratch_cap = grow_s;
    }
    if(want_c > g_ngl_scratch_pool.counts_cap || !g_ngl_scratch_pool.counts) {
        int *nc = (int *) gizmo_gpu_alloc_device(grow_c * sizeof(int), "ngl_pool_counts");
        if(!nc && grow_c > want_c) {
            grow_c = want_c;
            nc = (int *) gizmo_gpu_alloc_device(grow_c * sizeof(int), "ngl_pool_counts");
        }
        if(!nc) {
            ngl_scratch_pool_free_scratch_unfenced();
            return false;
        }
        if(g_ngl_scratch_pool.counts) {gizmo_gpu_free_device(g_ngl_scratch_pool.counts);}
        g_ngl_scratch_pool.counts = nc;
        g_ngl_scratch_pool.counts_cap = grow_c;
    }
    *scratch_out = g_ngl_scratch_pool.scratch;
    *counts_out  = g_ngl_scratch_pool.counts;
    return true;
}

} /* anonymous namespace */

/* Compact the original walk order into CSR neighbors[].
 * Assumes default in-order execution space (Kokkos::DefaultExecutionSpace()).
 * On GPU backends:
 *  - When scratch != nullptr: Phase 1 copies rows fitting within stride with coalesced
 *    reads, resets the ping-pong counter for the next call (zero extra memset launch),
 *    and appends overflow row IDs (n > stride) to a pooled device list; Phase 2 replays
 *    ONLY those overflow rows with full-wavefront/warp team-parallel BVH walks (64 lanes
 *    on HIP / 32 on CUDA, zero host sync, bit-for-bit identical CSR order).
 *  - When scratch == nullptr (OOM recovery): Phase 2 directly replays all non-empty rows
 *    with team-parallel BVH walks without needing the overflow list or Phase 1.
 * Falls back cleanly to scalar RangePolicy on host backends, OOM, or team-probe refusal. */
static void ngl_compact_rows(const Kokkos::DefaultExecutionSpace &exec, int n_rows, int stride,
                             const int *scratch, const int *counts, const int64_t *offsets,
                             int *neighbors, int64_t capacity, int smode,
                             double sr_fac, double j_rad_scale, const double *radii, const double *src_pos,
                             const SidxSegmentView &own_walk, const SidxSegmentView &ghost_walk,
                             const int *active = nullptr, const particle_data *particles = nullptr,
                             mode_b_radius_policy_t radius_policy = MODE_B_RADIUS_DEFAULT,
                             bool raw_query_kernel_radius = false,
                             bool allow_ovf_alloc = true,
                             int **ovf_count_dev_out = nullptr,
                             NglBehindCollectArgs behind = {})
{
    if(ovf_count_dev_out) {*ovf_count_dev_out = nullptr;}
    if(n_rows <= 0) {return;}
    const SidxSegmentView own = own_walk, ghost = ghost_walk;
    const bool direct_all = (scratch == nullptr);

    int *ovf_rows = nullptr;
    int *ovf_cnt  = nullptr;
    if(!gizmo_gpu_default_space_is_host()
       && (direct_all || ngl_scratch_pool_ensure_ovf(exec, (size_t)n_rows, &ovf_rows, &ovf_cnt, allow_ovf_alloc))) {
        const int vmax = Kokkos::TeamPolicy<>::vector_length_max();
        int vlen = 1;
        while(2 * vlen <= TILE_TARGET_SIZE && 2 * vlen <= vmax) {vlen *= 2;}

        if(vlen >= 2) {
            using NglScratchI = Kokkos::View<int *, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            const size_t per_row_sh = NglScratchI::shmem_size(TILE_BVH_STACK_SIZE);
            const int cur_slot = g_ngl_scratch_pool.ovf_slot;
            const int next_slot = cur_slot ^ 1;
            const auto replay_team = KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                const int64_t total_pairs = offsets[n_rows];
                int n_ovf = n_rows;
                if(direct_all) {
                    if(total_pairs < 0 || total_pairs > capacity) {return;}
                } else {
                    const int raw_ovf = ovf_cnt[cur_slot];
                    n_ovf = (raw_ovf < n_rows) ? raw_ovf : n_rows;
                    if(n_ovf <= 0) {return;}
                }
                const bool collect_behind = behind.allowed(total_pairs);
                NglScratchI row_stack(team.thread_scratch(0), TILE_BVH_STACK_SIZE);
                const int row_id = team.league_rank() * team.team_size() + team.team_rank();
                const int row_stride = team.league_size() * team.team_size();
                for(int idx = row_id; idx < n_ovf; idx += row_stride) {
                    const int aa = direct_all ? idx : ovf_rows[idx];
                    const int n = counts ? counts[aa] : (int)(offsets[aa + 1] - offsets[aa]);
                    if(n <= 0) {continue;}
                    const int64_t dst = offsets[aa];
                    double h_i, pos_i[3];
                    if(src_pos) {
                        h_i = radii[aa] * sr_fac;
                        for(int k = 0; k < 3; ++k) {pos_i[k] = src_pos[(size_t)aa * 3 + k];}
                    } else {
                        const auto &p = particles[active[aa]];
                        h_i = (radii ? radii[aa] : (raw_query_kernel_radius ? (double)p.KernelRadius : nlr_particle_symmetric_radius(p, radius_policy))) * sr_fac;
                        for(int k = 0; k < 3; ++k) {pos_i[k] = p.Pos[k];}
                    }
                    sidx_search_segments_team_lds(team, own, ghost, pos_i, h_i, j_rad_scale, smode, &neighbors[dst], n,
                                                  row_stack.data(), vlen, 1);
                    if(collect_behind) {
                        /* Row-level sync (never team_barrier inside divergent row loop!) ensures
                         * cross-lane writes to neighbors[dst..dst+n-1] are visible before scanning. */
                        ngl_row_vector_sync(vlen);
                        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, n), [&](const int s) {
                            behind.record(neighbors[dst + (int64_t)s]);
                        });
                    }
                }
            };

            static int s_ngb_compact_ovf_rows_max = -1;
            static int s_ngb_compact_ovf_vlen = -1;
            int rows_max = (s_ngb_compact_ovf_vlen == vlen) ? s_ngb_compact_ovf_rows_max : -1;
            if(rows_max < 0) {
                rows_max = gizmo_gpu_team_size_max_rows(replay_team, vlen, per_row_sh);
                s_ngb_compact_ovf_vlen = vlen;
                s_ngb_compact_ovf_rows_max = (rows_max > 0) ? rows_max : 0;
            }
            int rows = (128 / vlen > 1) ? (128 / vlen) : 1;
            if(rows_max > 0 && rows > rows_max) {rows = rows_max;}

            if(rows_max >= 1 && rows >= 1) {
                if(!direct_all) {
                    Kokkos::parallel_for("ngb_compact_copy", Kokkos::RangePolicy<>(exec, 0, n_rows), KOKKOS_LAMBDA(int aa) {
                        if(aa == 0) {ovf_cnt[next_slot] = 0;}
                        const int64_t total_pairs = offsets[n_rows];
                        if(total_pairs < 0 || total_pairs > capacity) {return;}
                        const int n = counts ? counts[aa] : (int)(offsets[aa + 1] - offsets[aa]);
                        if(n <= 0) {return;}
                        const int64_t dst = offsets[aa];
                        if(n <= stride) {
                            const bool collect_behind = behind.allowed(total_pairs);
                            for(int k = 0; k < n; k++) {
                                const int j = scratch[(size_t)k * n_rows + aa];
                                neighbors[dst + k] = j;
                                if(collect_behind) {behind.record(j);}
                            }
                        } else {
                            const int pos = Kokkos::atomic_fetch_add(&ovf_cnt[cur_slot], 1);
                            if(pos >= 0 && pos < n_rows) {ovf_rows[pos] = aa;}
                        }
                    });
                    if(ovf_count_dev_out) {*ovf_count_dev_out = &ovf_cnt[cur_slot];}
                    g_ngl_scratch_pool.ovf_slot = next_slot;
                }

                const int max_useful_league = (n_rows + rows - 1) / rows;
                const int lane_cap_league = std::max(1, gizmo_gpu_lane_count() / (rows * vlen));
                const int league = std::min(max_useful_league, lane_cap_league);
                Kokkos::TeamPolicy<> ovf_pol(exec, league, rows, vlen);
                ovf_pol.set_scratch_size(0, Kokkos::PerThread(per_row_sh));
                Kokkos::parallel_for("ngb_compact_ovf_team", ovf_pol, replay_team);
                return;
            }
        }
    }

    /* Host backend, OOM, or probe refusal fallback: original scalar RangePolicy compaction. */
    Kokkos::parallel_for("ngb_compact", Kokkos::RangePolicy<>(exec, 0, n_rows), KOKKOS_LAMBDA(int aa) {
        const int64_t total_pairs = offsets[n_rows];
        if(total_pairs < 0 || total_pairs > capacity) {return;}
        const int n = counts ? counts[aa] : (int)(offsets[aa + 1] - offsets[aa]);
        if(n <= 0) {return;}
        int64_t dst = offsets[aa];
        const bool collect_behind = behind.allowed(total_pairs);
        if(scratch && n <= stride) {
            for(int k = 0; k < n; k++) {
                const int j = scratch[(size_t)k * n_rows + aa];
                neighbors[dst + k] = j;
                if(collect_behind) {behind.record(j);}
            }
        } else {
            /* Overflow path: re-walk BVH writing directly into neighbors[] */
            double h_i, pos_i[3];
            if(src_pos) {
                h_i = radii[aa] * sr_fac;
                for(int k = 0; k < 3; ++k) {pos_i[k] = src_pos[(size_t)aa * 3 + k];}
            } else {
                const auto &p = particles[active[aa]];
                h_i = (radii ? radii[aa] : (raw_query_kernel_radius ? (double)p.KernelRadius : nlr_particle_symmetric_radius(p, radius_policy))) * sr_fac;
                for(int k = 0; k < 3; ++k) {pos_i[k] = p.Pos[k];}
            }
            sidx_search_segments(own, ghost, pos_i, h_i, j_rad_scale, smode, &neighbors[dst], n);
            if(collect_behind) {
                for(int k = 0; k < n; k++) {behind.record(neighbors[dst + k]);}
            }
        }
    });
}

/* Bounded 2-slot pointer-keyed pool for gnl->neighbors device buffers.
 * Eliminates per-call gizmo_gpu_alloc_device + fencing gizmo_gpu_free_device across
 * thousands of sub-step NGL builds while staying safe under pointer transfer (*keep_device),
 * shallow copies, and ngb_trim replacement. Capped at 512 MiB total; trimmed when idle. */
static constexpr int    NGL_NGB_POOL_SLOTS = 2;
static constexpr size_t NGL_NGB_POOL_MAX_BYTES = 512ULL * 1024ULL * 1024ULL;
struct NglNeighborsPoolSlot {
    void  *ptr    = nullptr;
    size_t cap    = 0;
    int    in_use = 0;
};
static NglNeighborsPoolSlot g_ngl_ngb_pool[NGL_NGB_POOL_SLOTS];

/* Bounded 4-slot pointer-keyed SharedSpace pool for gnl->d_active and gnl->offsets.
 * Eliminates thousands of raw cudaMallocManaged + fencing cudaFree calls per run. */
static constexpr int    NGL_SHARED_POOL_SLOTS = 4;
static constexpr size_t NGL_SHARED_POOL_MAX_BYTES = 96ULL * 1024ULL * 1024ULL;
static NglNeighborsPoolSlot g_ngl_shared_pool[NGL_SHARED_POOL_SLOTS];

static size_t ngl_shared_pool_total_bytes(void)
{
    size_t tot = 0;
    for(int s = 0; s < NGL_SHARED_POOL_SLOTS; s++) {tot += g_ngl_shared_pool[s].cap;}
    return tot;
}

static void *ngl_shared_pool_acquire(size_t bytes, const char *label)
{
    if(bytes == 0) {bytes = sizeof(int64_t);}
    if(!g_ngl_scratch_pool.closed && !gizmo_gpu_default_space_is_host() && bytes <= NGL_SHARED_POOL_MAX_BYTES) {
        int best = -1;
        for(int s = 0; s < NGL_SHARED_POOL_SLOTS; s++) {
            if(!g_ngl_shared_pool[s].in_use && g_ngl_shared_pool[s].ptr && g_ngl_shared_pool[s].cap >= bytes) {
                if(best < 0 || g_ngl_shared_pool[s].cap < g_ngl_shared_pool[best].cap) {best = s;}
            }
        }
        if(best >= 0) {
            g_ngl_shared_pool[best].in_use = 1;
            return g_ngl_shared_pool[best].ptr;
        }
        int idle = -1;
        for(int s = 0; s < NGL_SHARED_POOL_SLOTS; s++) {
            if(!g_ngl_shared_pool[s].in_use) {
                if(idle < 0 || g_ngl_shared_pool[s].cap < g_ngl_shared_pool[idle].cap) {idle = s;}
            }
        }
        if(idle >= 0) {
            size_t grow = bytes + (bytes >> 2);
            if(grow < 4096ULL) {grow = 4096ULL;}
            const size_t other_bytes = ngl_shared_pool_total_bytes() - g_ngl_shared_pool[idle].cap;
            if(other_bytes + grow > NGL_SHARED_POOL_MAX_BYTES) {grow = bytes;}
            if(other_bytes + grow <= NGL_SHARED_POOL_MAX_BYTES) {
                if(g_ngl_shared_pool[idle].ptr) {
                    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_ngl_shared_pool[idle].ptr);
                    g_ngl_shared_pool[idle].ptr = nullptr;
                    g_ngl_shared_pool[idle].cap = 0;
                }
                void *p = ngl_alloc_shared(grow, label);
                if(p) {
                    g_ngl_shared_pool[idle].ptr = p;
                    g_ngl_shared_pool[idle].cap = grow;
                    g_ngl_shared_pool[idle].in_use = 1;
                    return p;
                }
            }
        }
    }
    return ngl_alloc_shared(bytes, label);
}

static void ngl_shared_pool_release(void *p)
{
    if(!p) {return;}
    for(int s = 0; s < NGL_SHARED_POOL_SLOTS; s++) {
        if(g_ngl_shared_pool[s].ptr == p) {
            g_ngl_shared_pool[s].in_use = 0;
            if(g_ngl_scratch_pool.closed) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(p);
                g_ngl_shared_pool[s].ptr = nullptr;
                g_ngl_shared_pool[s].cap = 0;
            }
            return;
        }
    }
    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(p);
}

static int ngl_shared_pool_trim_if_idle(void)
{
    bool any = false;
    for(int s = 0; s < NGL_SHARED_POOL_SLOTS; s++) {
        if(!g_ngl_shared_pool[s].in_use && g_ngl_shared_pool[s].ptr) {any = true; break;}
    }
    if(!any) {return 0;}
    try { Kokkos::DefaultExecutionSpace().fence(g_ngl_pool_fence_lbl); }
    catch(...) { return 0; }
    for(int s = 0; s < NGL_SHARED_POOL_SLOTS; s++) {
        if(!g_ngl_shared_pool[s].in_use && g_ngl_shared_pool[s].ptr) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_ngl_shared_pool[s].ptr);
            g_ngl_shared_pool[s].ptr = nullptr;
            g_ngl_shared_pool[s].cap = 0;
        }
    }
    return 1;
}

static size_t ngl_ngb_pool_total_bytes(void)
{
    size_t tot = 0;
    for(int s = 0; s < NGL_NGB_POOL_SLOTS; s++) {tot += g_ngl_ngb_pool[s].cap;}
    return tot;
}

static int *ngl_ngb_pool_acquire(size_t bytes, const char *label)
{
    if(bytes == 0) {bytes = sizeof(int);}
    if(!g_ngl_scratch_pool.closed && !gizmo_gpu_default_space_is_host() && bytes <= NGL_NGB_POOL_MAX_BYTES) {
        int best = -1;
        for(int s = 0; s < NGL_NGB_POOL_SLOTS; s++) {
            if(!g_ngl_ngb_pool[s].in_use && g_ngl_ngb_pool[s].ptr && g_ngl_ngb_pool[s].cap >= bytes) {
                if(best < 0 || g_ngl_ngb_pool[s].cap < g_ngl_ngb_pool[best].cap) {best = s;}
            }
        }
        if(best >= 0) {
            g_ngl_ngb_pool[best].in_use = 1;
            return (int *) g_ngl_ngb_pool[best].ptr;
        }
        int idle = -1;
        for(int s = 0; s < NGL_NGB_POOL_SLOTS; s++) {
            if(!g_ngl_ngb_pool[s].in_use) {
                if(idle < 0 || g_ngl_ngb_pool[s].cap < g_ngl_ngb_pool[idle].cap) {idle = s;}
            }
        }
        if(idle >= 0) {
            size_t grow = bytes + (bytes >> 2);
            if(grow < 65536ULL) {grow = 65536ULL;}
            const size_t other_bytes = ngl_ngb_pool_total_bytes() - g_ngl_ngb_pool[idle].cap;
            if(other_bytes + grow > NGL_NGB_POOL_MAX_BYTES) {grow = bytes;}
            if(other_bytes + grow <= NGL_NGB_POOL_MAX_BYTES) {
                if(g_ngl_ngb_pool[idle].ptr) {
                    gizmo_gpu_free_device(g_ngl_ngb_pool[idle].ptr);
                    g_ngl_ngb_pool[idle].ptr = nullptr;
                    g_ngl_ngb_pool[idle].cap = 0;
                }
                if(gizmo_device_has_room(grow, 0.35)) {
                    void *p = gizmo_gpu_alloc_device(grow, label);
                    if(p) {
                        g_ngl_ngb_pool[idle].ptr = p;
                        g_ngl_ngb_pool[idle].cap = grow;
                        g_ngl_ngb_pool[idle].in_use = 1;
                        return (int *) p;
                    }
                }
            }
        }
    }
    return (int *) ngl_alloc_device(bytes, label);
}

static void ngl_ngb_pool_release(void *p, bool unfenced)
{
    if(!p) {return;}
    for(int s = 0; s < NGL_NGB_POOL_SLOTS; s++) {
        if(g_ngl_ngb_pool[s].ptr == p) {
            if(!unfenced) {
                try { Kokkos::fence("ngl_ngb_pool_release"); }
                catch(...) {}
            }
            g_ngl_ngb_pool[s].in_use = 0;
            if(g_ngl_scratch_pool.closed) {
                if(unfenced) {gizmo_gpu_free_device_unfenced(p);}
                else {gizmo_gpu_free_device(p);}
                g_ngl_ngb_pool[s].ptr = nullptr;
                g_ngl_ngb_pool[s].cap = 0;
            }
            return;
        }
    }
    if(unfenced) {gizmo_gpu_free_device_unfenced(p);}
    else {gizmo_gpu_free_device(p);}
}

static int ngl_ngb_pool_trim_if_idle(void)
{
    bool any = false;
    for(int s = 0; s < NGL_NGB_POOL_SLOTS; s++) {
        if(!g_ngl_ngb_pool[s].in_use && g_ngl_ngb_pool[s].ptr) {any = true; break;}
    }
    if(!any) {return 0;}
    try { Kokkos::DefaultExecutionSpace().fence(g_ngl_pool_fence_lbl); }
    catch(...) { return 0; }
    for(int s = 0; s < NGL_NGB_POOL_SLOTS; s++) {
        if(!g_ngl_ngb_pool[s].in_use && g_ngl_ngb_pool[s].ptr) {
            gizmo_gpu_free_device_unfenced(g_ngl_ngb_pool[s].ptr);
            g_ngl_ngb_pool[s].ptr = nullptr;
            g_ngl_ngb_pool[s].cap = 0;
        }
    }
    return 1;
}

extern "C" int gpu_ngb_build_scratch_trim_if_idle(void)
{
    int trimmed = mode_b_filter_pool_trim_if_idle();
    trimmed |= ngl_ngb_pool_trim_if_idle();
    trimmed |= ngl_shared_pool_trim_if_idle();
    trimmed |= g_sidx_ghost_pool.trim_if_idle(false);
    const bool trim_scratch   = !g_ngl_scratch_pool.acquiring && !g_ngl_scratch_pool.scratch_in_use
                             && (g_ngl_scratch_pool.scratch || g_ngl_scratch_pool.counts);
    const bool trim_query     = !g_ngl_scratch_pool.acquiring && !g_ngl_scratch_pool.query_in_use
                             && (g_ngl_scratch_pool.radii   || g_ngl_scratch_pool.src_pos);
    const bool trim_drift_dev = !g_ngl_scratch_pool.drift_in_use
                             && (g_ngl_scratch_pool.drift_seen || g_ngl_scratch_pool.drift_behind || g_ngl_scratch_pool.drift_cnt);
    const bool trim_drift_host= !g_ngl_scratch_pool.drift_host_in_use && (g_ngl_scratch_pool.drift_behind_host.capacity() > 0);
    const bool trim_trim_dev  = !g_ngl_scratch_pool.trim_in_use  && (g_ngl_scratch_pool.trim_kept || g_ngl_scratch_pool.trim_keep || g_ngl_scratch_pool.trim_spare);
    const bool trim_status_dev = !g_ngl_scratch_pool.acquiring && !g_ngl_scratch_pool.status_in_use
                              && (g_ngl_scratch_pool.ngl_status_d || g_ngl_scratch_pool.ngl_status_pin);
    const bool trim_ovf_dev    = !g_ngl_scratch_pool.acquiring
                              && (g_ngl_scratch_pool.ovf_rows || g_ngl_scratch_pool.ovf_cnt);
    const bool trim_slice_dev  = !g_ngl_scratch_pool.acquiring && !g_ngl_scratch_pool.slice_in_use
                              && (g_ngl_scratch_pool.slice_buf != nullptr || g_ngl_scratch_pool.slice_cand != nullptr
                                  || g_ngl_scratch_pool.slice_meta_d != nullptr || g_ngl_scratch_pool.slice_meta_pin != nullptr);
    const bool trim_active_gas = !g_ngl_scratch_pool.active_gas_in_use && g_ngl_scratch_pool.active_gas;
    const bool any_dev = (trim_scratch || trim_query || trim_drift_dev || trim_trim_dev || trim_status_dev || trim_ovf_dev || trim_slice_dev || trim_active_gas);
    if(!any_dev && !trim_drift_host) {return trimmed;}
    if(any_dev) {
        try {
            Kokkos::DefaultExecutionSpace().fence(g_ngl_pool_fence_lbl);
        } catch(...) {
            return trimmed;
        }
        if(trim_active_gas) {ngl_scratch_pool_free_active_gas_unfenced();}
        if(trim_scratch)    {ngl_scratch_pool_free_scratch_unfenced();}
        if(trim_query)      {ngl_scratch_pool_free_query_unfenced();}
        if(trim_drift_dev)  {ngl_scratch_pool_free_drift_unfenced();}
        if(trim_drift_host) {std::vector<int>().swap(g_ngl_scratch_pool.drift_behind_host);}
        if(trim_trim_dev)   {ngl_scratch_pool_free_trim_unfenced();}
        if(trim_status_dev) {ngl_scratch_pool_free_status_unfenced();}
        if(trim_ovf_dev)    {ngl_scratch_pool_free_ovf_unfenced();}
        if(trim_slice_dev)  {ngl_scratch_pool_free_slice_unfenced();}
        return 1;
    }
    if(trim_drift_host) {std::vector<int>().swap(g_ngl_scratch_pool.drift_behind_host);}
    return trimmed;
}

extern "C" void gpu_ngb_build_scratch_release(void)
{
    mode_b_filter_pool_release();
    g_ngl_scratch_pool.closed = 1;
    g_ngl_drift_async_primed = false;
    (void) ngl_ngb_pool_trim_if_idle();
    (void) ngl_shared_pool_trim_if_idle();
    (void) g_sidx_ghost_pool.trim_if_idle(true);
    ngl_scratch_pool_free_unfenced();
}

void gpu_ngb_list_build(struct particle_data *P_shared, int num_total,
                        int *active_indices_host, int num_active,
                        int search_mode, int type_bitmask,
                        gpu_neighbor_list_t *gnl,
                        gpu_spatial_index_t *cached_idx,
                        double search_radius_factor,
                        const double *search_radii_host,
                        const double *source_positions_host,
                        const char *caller_label,
                        double j_kernel_radius_scale,
                        mode_b_radius_policy_t radius_policy,
                        bool raw_query_kernel_radius)
{
    ngl_build_impl(P_shared, num_total, active_indices_host, num_active, search_mode, type_bitmask, gnl, cached_idx,
                   search_radius_factor, search_radii_host, source_positions_host, caller_label, j_kernel_radius_scale,
                   radius_policy, -1, NULL, false, false, nullptr, nullptr, raw_query_kernel_radius);
}

void gpu_ngb_list_build_device_rows(particle_data *p, int num_total, const int *ids, const double *radii,
                                    int count, int search_mode, int type_bitmask, gpu_neighbor_list_t *gnl,
                                    gpu_spatial_index_t *index, const char *caller, mode_b_radius_policy_t policy,
                                    double j_kernel_radius_scale)
{
    ngl_build_impl(p, num_total, nullptr, count, search_mode, type_bitmask, gnl, index,
                   1.0, nullptr, nullptr, caller, j_kernel_radius_scale, policy,
                   -1, nullptr, false, true, ids, radii);
}

static void ngl_build_impl(struct particle_data *P_shared, int num_total,
                           int *active_indices_host, int num_active,
                           int search_mode, int type_bitmask,
                           gpu_neighbor_list_t *gnl,
                           gpu_spatial_index_t *cached_idx,
                           double search_radius_factor,
                           const double *search_radii_host,
                           const double *source_positions_host,
                           const char *caller_label,
                           double j_kernel_radius_scale,
                           mode_b_radius_policy_t radius_policy,
                           int64_t max_pairs,
                           int *fit_sources, bool recycle_csr, bool canonical_query_rows,
                           const int *device_ids, const double *device_radii, bool raw_query_kernel_radius,
                           bool host_only_empty_offsets)
{
    if(fit_sources) {*fit_sources = num_active;}

    /* Everything this function hands back starts null, so a failure part-way through
     * leaves a list whose unbuilt parts are recognisable rather than whatever the
     * caller's struct happened to contain. Several callers declare it uninitialised. */
    *gnl = {};
    gnl->num_active = num_active;
    double t_entry = my_second(); /* DIAG: entry */
    const double cpu_rows_child0 = CPU_ChildCharged;
    /* A cached index holds only the types it was built for. Walked under a
     * different type_bitmask it would return neighbours outside the caller's
     * mask (e.g. DM in a gas-only density walk, whose lazy drift then stops on
     * Type=1). Refuse it here with a clear message, so a Spec routed to the
     * wrong cache fails at the right layer: request the stop, hand back the
     * empty list and return without walking. The companion warning in
     * gpu_neighbor_list.h on gpu_step_sidx_alltypes_ptr documents this
     * invariant. */
    if (cached_idx && (cached_idx->owned.valid || cached_idx->ghost.valid) &&
        cached_idx->cache_tbm != type_bitmask) {
        fprintf(stderr,
            "gpu_ngb_list_build FATAL: caller='%s' type_bitmask=0x%x but cached "
            "SIDX was built with tbm=0x%x. The cached compact_xyzh / pool only "
            "contains the originally-built types — walking it under a different "
            "mask returns wrong-type neighbors and triggers downstream aborts "
            "(e.g. drift_particle 'no prediction into past allowed' on Type=1 "
            "during a gas-only density walk). Spec author: declare "
            "sidx_cache_kind matching your neighbor_type_mask, or rebuild "
            "the cache. See gpu_neighbor_list.h docstring on "
            "gpu_step_sidx_alltypes_ptr.\n",
            caller_label ? caller_label : "?", type_bitmask, cached_idx->cache_tbm);
        fflush(stderr);
        endrun(913005);
        ngl_leave_csr_empty(gnl, num_active);
        return;
    }
    /* The same refusal for a radius_policy mismatch: a cached row's reach is the
     * build-time policy's, so walking it under another policy would use the
     * wrong leaf-side reach and miss valid pairs. */
    if (cached_idx && (cached_idx->owned.valid || cached_idx->ghost.valid) &&
        cached_idx->cache_radius_policy != radius_policy) {
        fprintf(stderr,
            "gpu_ngb_list_build FATAL: caller='%s' radius_policy=0x%x but cached "
            "SIDX was built with radius_policy=0x%x. The cached compact_xyzh[j*4+3] "
            "encodes the build-time policy's per-particle pair-search reach; "
            "walking it under a different policy returns wrong leaf-h_j values "
            "and silently misses valid pairs.  Spec author: ensure Spec::radius_policy "
            "matches the cache's owner (or declare SidxCacheKind::None to rebuild "
            "per call).\n",
            caller_label ? caller_label : "?",
            (unsigned)radius_policy, (unsigned)cached_idx->cache_radius_policy);
        fflush(stderr);
        endrun(913006);
        ngl_leave_csr_empty(gnl, num_active);
        return;
    }
    /* The empty corridor has no device CSR consumers. Keep its writable host
     * offset leased from SharedSpace while the list is live, including parking.
     * Other empty lists retain the normal allocation and fence contract. */
    if(num_active == 0) {
        const char *label = "ngl_pairs_offsets_stub";
        gnl->offsets = static_cast<int64_t *>(host_only_empty_offsets
            ? ngl_shared_pool_acquire(sizeof(int64_t), label)
            : ngl_alloc_shared(sizeof(int64_t), label));
        if(!gnl->offsets) {
            ngl_build_leave_empty(gnl, num_active, NULL, NULL, NULL, NULL,
                                  "the empty-list placeholders", sizeof(int64_t));
            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
            return;
        }
        gnl->offsets[0] = 0;
        gnl->host_only_empty_offsets = host_only_empty_offsets;
        cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
        return;
    }

    GIZMO_GPU_ENSURE_ALL_FRESH();

    /* Use cached spatial index if available, otherwise build fresh.
     * If caller provided a cached_idx but it's not yet built, populate it (this
     * enables persistent caching across calls — caller controls invalidation). */
    /* Value-initialise: the positional form listed fewer entries than the struct has members and
     * put them in the wrong slots, so it overrode the members that carry a non-zero default --
     * dirty_handle (-1 = not registered), cache_tbm (-1 = no build yet) and cache_radius_policy.
     * A zero dirty_handle passes the `>= 0` test that guards gpu_dirty_tracker_unregister, so an
     * index that had never registered anything would unregister handle 0, which belongs to
     * whoever did register first. */
    gpu_spatial_index_t local_idx = {};
    /* An index built for this call alone is released on every way out of it; the
     * list it produced holds no part of it. Freeing an index that was never built
     * (the cached route) does nothing. */
    struct ngl_call_index_release {
        gpu_spatial_index_t *owned;
        ~ngl_call_index_release()
        {
            try {
                gpu_spatial_index_free(owned);
            } catch(const std::exception &e) {
                gizmo_request_controlled_stop(7711, e.what(), __FILE__, __LINE__, __FUNCTION__);
            }
        }
    } local_idx_release = {&local_idx};
    gpu_spatial_index_t *idx = cached_idx ? cached_idx : &local_idx;
    const int maintained = (cached_idx != NULL);   /* a kept index is raised; one built for this call is not */
    const integertime t_now = gizmo_host_ti_current();
    const struct DriftKickTableView host_tables = drift_kick_table_view_host();
    /* The particles this call searches: the rank's own, [0, owned_end), and, while an import is live, the
     * imported ones, [ghost_base, ghost_end).  A caller takes the imported particles by passing the whole
     * count, or leaves them out by passing the count of its own (hii_fb searches only the rank's own gas,
     * and the imported segment it leaves out stays as it is for the next caller).  ghost_base cannot move
     * during this call: every layout change refuses a live import.  Only the particle storage holds
     * imported particles: a caller searching an array of its own (group finding) has none, and is searched where
     * its particles stand, as it tests them: nothing global -- clock, certificate, cell data, drift -- describes it. */
    const int callers_array = (P_shared != P);
    const int pool_live = ghost_pool_is_live() && !callers_array;
    const int ghost_base = pool_live ? ghost_get_num_local() : num_total;
    const int ghost_end = pool_live ? ghost_base + ghost_get_num_ghosts() : num_total;
    const int owned_end = (num_total < ghost_base) ? num_total : ghost_base;
    const int walk_ghosts = pool_live && (num_total > ghost_base);
    if(walk_ghosts && num_total != ghost_end) {
        ngl_stop_empty(gnl, num_active, 7741, __LINE__, "gpu_ngb_list_build (caller '%s'): asked for %d of the %d imported "
                       "particles; a neighbour list covers all of them or none", caller_label ? caller_label : "?",
                       num_total - ghost_base, ghost_end - ghost_base);
        return;
    }
    /* Whether the members are already at the time of this search.  The rank's own
     * particles by the full-drift certificate (move_particles drifts only the active
     * set, so it does not advance it, which is what makes it a proof rather than a
     * convention); the imported ones by their owners having advanced them before
     * packing.  A new timestep advances All.Ti_Current, so a certificate from an
     * earlier time simply stops matching.  A caller's own array is read as it stands, so it is current by definition. */
    const int owned_current = callers_array || (gizmo_full_drift_ti() == t_now);
    const int ghosts_current = (ghost_pool_current_ti() == t_now);
    const int pool_current = owned_current && (!walk_ghosts || ghosts_current);
    struct SidxBuildReport report;

    /* Call-scoped RAII guard for deferred async work inside ngl_build_impl:
     * (1) async sidx_raise_members_gpu (SIDX_RAISE_REACH),
     * (2) single-kernel fused small ghost SIDX (pending in fresh_ghost until verified),
     * (3) async ngl_build_query_rows.
     * Guarantees every early return or exception fences BEFORE releasing fresh_ghost /
     * sidx_raise_ws.idx_in_use / ngl_status_d, and enforces exact live failure precedence
     * (raise_fault 7740 -> ghost_refused 7740 -> ghost_not_current 7742 -> publish ghost -> query 7743). */
    struct NglPendingAsyncGuard {
        bool raise_async = false;
        bool query_async = false;
        bool ghost_pending = false;
        bool status_pinned = false;
        bool small_meta_pinned = false;
        bool readbacks_staged = false;
        gpu_index_segment_t fresh_ghost{};
        gpu_index_segment_t *own_seg = nullptr;
        gpu_index_segment_t *ghost_dst = nullptr;
        gpu_spatial_index_t *idx_dst = nullptr;
        int type_bitmask = 0;
        mode_b_radius_policy_t radius_policy = MODE_B_RADIUS_DEFAULT;
        const char *caller_label = nullptr;
        int num_active = 0;
        long queries_bad_out = 0;

        bool has_pending() const { return raise_async || query_async || ghost_pending; }

        void arm_status_clear(const Kokkos::DefaultExecutionSpace &ex) {
            if(status_pinned) {return;}
            if(!gizmo_gpu_default_space_is_host() && ngl_scratch_pool_ensure_status()) {
                Kokkos::deep_copy(ex,
                    Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        g_ngl_scratch_pool.ngl_status_d, 4), 0);
                g_ngl_scratch_pool.status_in_use = 1;
                status_pinned = true;
            }
        }

        bool pin_small_meta() {
            if(small_meta_pinned) {return true;}
            if(!g_sidx_ghost_pool.ensure_small_meta()) {return false;}
            g_sidx_ghost_pool.small_meta_in_use = true;
            small_meta_pinned = true;
            return true;
        }

        void release_small_meta() {
            if(small_meta_pinned) {
                g_sidx_ghost_pool.small_meta_in_use = false;
                small_meta_pinned = false;
            }
        }

        void stage_readbacks(const Kokkos::DefaultExecutionSpace &ex) {
            using UmPinI = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using UmDevCI = Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            if(status_pinned && g_ngl_scratch_pool.ngl_status_d && g_ngl_scratch_pool.ngl_status_pin) {
                Kokkos::deep_copy(ex, UmPinI(g_ngl_scratch_pool.ngl_status_pin, 4),
                                      UmDevCI(g_ngl_scratch_pool.ngl_status_d, 4));
            }
            if(ghost_pending && small_meta_pinned && g_sidx_ghost_pool.d_small_meta && g_sidx_ghost_pool.h_small_meta_pin) {
                Kokkos::deep_copy(ex, UmPinI(g_sidx_ghost_pool.h_small_meta_pin, 4),
                                      UmDevCI(g_sidx_ghost_pool.d_small_meta, 4));
                readbacks_staged = true;
            }
        }

        /* Discard all pending async state AFTER the caller has already fenced (used on failed chains/launches). */
        void discard_after_fence(bool mark_own_rebuild) {
            if(raise_async) {
                g_sidx_raise_ws.idx_in_use = 0;
                if(mark_own_rebuild && own_seg) {own_seg->rebuild_needed = 1;}
                raise_async = false;
            }
            if(ghost_pending) {
                sidx_segment_free(&fresh_ghost);
                ghost_pending = false;
            }
            query_async = false;
            readbacks_staged = false;
            release_small_meta();
            if(status_pinned) {g_ngl_scratch_pool.status_in_use = 0; status_pinned = false;}
        }

        /* Returns 0 on success; 1 if stop already requested (7740/7742/error); 2 if query_not_current > 0. */
        int drain_and_verify(const Kokkos::DefaultExecutionSpace &ex, bool already_fenced) {
            queries_bad_out = 0;
            if(!has_pending()) {
                readbacks_staged = false;
                release_small_meta();
                if(status_pinned) {g_ngl_scratch_pool.status_in_use = 0; status_pinned = false;}
                return 0;
            }
            if(!already_fenced) {
                stage_readbacks(ex);
                ex.fence("ngl_pending_drain");
            }
            const bool dev_err = (gizmo_gpu_check_last_error("ngl_pending_drain", num_active, 0) != 0);
            if(raise_async) {g_sidx_raise_ws.idx_in_use = 0;}
            const bool had_raise = raise_async;
            const bool had_query = query_async;
            const bool had_ghost = ghost_pending;
            const bool meta_ready = readbacks_staged && small_meta_pinned && (g_sidx_ghost_pool.h_small_meta_pin != nullptr);
            raise_async = false;
            query_async = false;
            readbacks_staged = false;

            const int raise_fault = (status_pinned && g_ngl_scratch_pool.ngl_status_pin) ? g_ngl_scratch_pool.ngl_status_pin[0] : 0;
            const int query_bad   = (status_pinned && g_ngl_scratch_pool.ngl_status_pin) ? g_ngl_scratch_pool.ngl_status_pin[1] : 0;
            const int gh_refused  = meta_ready ? g_sidx_ghost_pool.h_small_meta_pin[0] : 0;
            const int gh_not_cur  = meta_ready ? g_sidx_ghost_pool.h_small_meta_pin[1] : 0;
            const int gh_ntiles   = meta_ready ? g_sidx_ghost_pool.h_small_meta_pin[2] : 0;
            const int gh_nnodes   = meta_ready ? g_sidx_ghost_pool.h_small_meta_pin[3] : 0;

            release_small_meta();
            if(status_pinned) {g_ngl_scratch_pool.status_in_use = 0; status_pinned = false;}

            if(dev_err || (had_ghost && !meta_ready)) {
                if(had_raise && own_seg) {own_seg->rebuild_needed = 1;}
                if(had_ghost) {sidx_segment_free(&fresh_ghost); ghost_pending = false;}
                if(gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(90009001, "ngl_build_impl: deferred GPU stage failed or metadata missing",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                return 1;
            }
            if(had_raise && raise_fault != 0) {
                if(own_seg) {own_seg->rebuild_needed = 1;}
                if(had_ghost) {sidx_segment_free(&fresh_ghost); ghost_pending = false;}
                gizmo_request_controlled_stop(7740, "a particle kept in the neighbour index has a velocity that is not finite, "
                                              "so no search can bound where it is", __FILE__, __LINE__, __FUNCTION__);
                return 1;
            }
            if(had_ghost) {
                ghost_pending = false;
                if(gh_refused > 0) {
                    sidx_segment_free(&fresh_ghost);
                    char msg[320];
                    snprintf(msg, sizeof(msg), "spatial index build (caller '%s') on the device route: a member's clock is outside [0, now] or its "
                             "position or velocity is not finite, so no search can bound where it is; spatial index left unbuilt",
                             caller_label ? caller_label : "?");
                    gizmo_request_controlled_stop(7740, msg, __FILE__, __LINE__, __FUNCTION__);
                    return 1;
                }
                if(gh_not_cur > 0) {
                    sidx_segment_free(&fresh_ghost);
                    char msg[320];
                    snprintf(msg, sizeof(msg), "gpu_ngb_list_build (caller '%s'): an imported particle is "
                             "not at the time of this search although its import was certified current; neighbour list left empty",
                             caller_label ? caller_label : "?");
                    gizmo_request_controlled_stop(7742, msg, __FILE__, __LINE__, __FUNCTION__);
                    return 1;
                }
                fresh_ghost.ntiles = gh_ntiles;
                fresh_ghost.bvh_nnodes = gh_nnodes;
                fresh_ghost.num_pool = gh_ntiles * TILE_TARGET_SIZE;
                fresh_ghost.bvh_root = 0;
                fresh_ghost.rows_are_positions = 1;
                fresh_ghost.rebuild_needed = 0;
                fresh_ghost.ghost_provenance_when_built = ghost_provenance_epoch();
                fresh_ghost.valid = 1;
                *ghost_dst = fresh_ghost;
                fresh_ghost = gpu_index_segment_t{};
                idx_dst->cache_tbm = type_bitmask;
                idx_dst->cache_radius_policy = radius_policy;
            }
            if(had_query && query_bad > 0) {
                queries_bad_out = (long)query_bad;
                return 2;
            }
            return 0;
        }

        ~NglPendingAsyncGuard() {
            if(has_pending()) {
                try { Kokkos::DefaultExecutionSpace().fence("ngl_pending_unwind"); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "ngl_build_impl: pending async recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                if(ghost_pending) {sidx_segment_free(&fresh_ghost); ghost_pending = false;}
                if(raise_async) {g_sidx_raise_ws.idx_in_use = 0; raise_async = false;}
                query_async = false;
            }
            release_small_meta();
            if(status_pinned) {g_ngl_scratch_pool.status_in_use = 0; status_pinned = false;}
        }
    } pending;
    pending.own_seg = &idx->owned;
    pending.ghost_dst = &idx->ghost;
    pending.idx_dst = idx;
    pending.type_bitmask = type_bitmask;
    pending.radius_policy = radius_policy;
    pending.caller_label = caller_label;
    pending.num_active = num_active;

    /* The owned segment.  Released unless it still describes the rank's own particles: the
     * same range, and the owned epoch (a change of membership or a position written outside
     * a drift, which no count can show).  A drift changes neither: the segment is read at the
     * time of the search (sfc_tiles.h), so reuse across a drift is the common path, and an
     * import or its cleanup does not touch it. */
    gpu_index_segment_t *own = &idx->owned;
    /* The all-types index holds sinks, stars and dark matter, whose positions and membership can be
     * written in place between two of its searches (sink repositioning, accretion, mergers) without
     * advancing the owned epoch; its owned segment is therefore rebuilt at every import, as the whole
     * index was before it was split. */
    const int owned_follows_import = (idx == &g_step_sidx_alltypes);
    if(own->valid && (own->source_count != owned_end || own->owned_epoch_when_built != g_sidx_owned_epoch ||
                      own->ti_ref > t_now || own->rebuild_needed ||
                      (owned_follows_import && (own->ghost_provenance_when_built != ghost_provenance_epoch() ||
                                                own->member_loss_epoch_when_built != g_sidx_member_loss_epoch)))) {
        sidx_segment_free(own);
    }
    /* A kept segment is rebuilt instead when its boxes can have grown by more than their
     * own size, or when every member is current and the search is large enough to repay a
     * fresh segment, which it reads exactly.  A small search reads the kept one in its
     * drifted frame and the trim makes its list exact, for far less than a build. */
    if(own->valid && own->ti_ref < t_now) {
        const int fresh_repays = owned_current && (double)num_active >= SIDX_FRESH_SEARCH_FRACTION * (double)owned_end;
        if(fresh_repays) {
            sidx_segment_free(own);
        }
    }
    if(own->valid && sidx_flush_pending_motion(idx) != 0) {
        sidx_segment_free(own);
    }
    if(own->valid && own->ti_ref < t_now) {
        const double D_kept = get_drift_factor_impl(own->ti_ref, t_now, 1.0, &host_tables);
        if(!(*own->looseness * D_kept <= SIDX_MAX_BOX_GROWTH)) {
            sidx_segment_free(own);
        }
    }
    /* Bring a kept segment's reaches up to date.  Every particle whose radius changed
     * since was marked dirty (gizmo_mark_kernel_radius_dirty_*); its row takes its
     * current reach and the bands above it are raised to cover it.  All-dirty refits
     * every reach and band in place: the boxes, motion ranges and membership do not
     * depend on the radii.  A refresh that cannot be staged rebuilds the segment
     * instead: a fresh segment starts current.  Per-segment state means consuming-and-
     * clearing this segment's bits leaves the other registered segments' bitsets untouched. */
    if(own->valid && own->dirty_handle >= 0) {
        const int handle = own->dirty_handle;
        if(2 * (long)gpu_dirty_tracker_popcount(handle) >= (long)own->source_count && own->source_count > 0) {
            /* most members changed: one refit, whose bands may also fall, rather than a raise per member */
            const int rc = sidx_raise_members(idx, NULL, own->source_count, SIDX_RAISE_REACH | SIDX_REFIT_REACH);
            if(rc == 0) {
                gpu_dirty_tracker_clear(handle);
                /* a fallen band shrinks a tile's size floor, so the box growth is judged again */
                if(own->ti_ref < t_now && !(*own->looseness * get_drift_factor_impl(own->ti_ref, t_now, 1.0, &host_tables) <= SIDX_MAX_BOX_GROWTH)) {
                    sidx_segment_free(own);
                }
            } else {
                sidx_segment_free(own);
                if(rc == 1) {ngl_leave_csr_empty(gnl, num_active); return;}
            }
        } else if(gpu_dirty_tracker_popcount(handle) > 0) {
            /* Drain bitset -> host list -> raise (async on default stream; status clear runs AFTER
             * host *own->looseness read above so CUDA concurrentManagedAccess==0 never faults). */
            if(!callers_array && P_shared == P) {pending.arm_status_clear(Kokkos::DefaultExecutionSpace());}
            std::vector<int> dirty_host;
            dirty_host.reserve(gpu_dirty_tracker_popcount(handle));
            gpu_dirty_tracker_consume(handle,
                [](int j, void *ud){ ((std::vector<int> *)ud)->push_back(j); },
                &dirty_host);
            int *const raise_fault_dev = pending.status_pinned ? g_ngl_scratch_pool.ngl_status_d : nullptr;
            const int rc = sidx_raise_members(idx, dirty_host.data(), (int)dirty_host.size(), SIDX_RAISE_REACH,
                                              /*defer_bvh_sweep=*/0, raise_fault_dev, &pending.raise_async);
            if(rc) {
                sidx_segment_free(own);
                if(rc == 1) {ngl_leave_csr_empty(gnl, num_active); return;}
            }
        }
    }
    if(!own->valid) {
        /* A build that is refused an allocation, or meets a member no search can bound, leaves
         * the segment invalid and has already asked for the stop, naming the cause.
         * There is nothing to walk, so hand back the same empty list any other
         * exhausted allocation here produces. */
        /* none of a caller's own array is the rank's own particles, so none can outgrow the domain's extent */
        const struct SidxParticleSource src = {P_shared, callers_array ? NULL : CellP, 0, owned_end, callers_array ? 0 : owned_end,
                                               type_bitmask, 0, callers_array};
        /* Only the gas index takes the order as it stands: every in-place write of a gas particle's
         * position, and every particle that becomes gas, advances the owned epoch, which is not so for the
         * other types.  (A particle that stops being gas leaves its slot to be retired, not the order.) */
        const int presorted = (P_shared == P) && (type_bitmask == 1) && sidx_particles_still_ordered(owned_end, t_now);
        if(sidx_build_segment_now(src, maintained, presorted, radius_policy, caller_label, own, &report)) {
            ngl_leave_csr_empty(gnl, num_active);
            return;
        }
        own->owned_epoch_when_built = g_sidx_owned_epoch;
        own->member_loss_epoch_when_built = g_sidx_member_loss_epoch;
        own->ghost_provenance_when_built = ghost_provenance_epoch();
        idx->cache_tbm = type_bitmask;
        idx->cache_radius_policy = radius_policy;
    }

    /* The ghost segment: the imported particles, exact.  An imported particle is current
     * when it arrives and stays so for as long as it is imported (Ti_Current advances only
     * between sync points, and its owner writes its values back, not its position, radius
     * or type), so the segment needs no raises and is released with the import
     * (gpu_sidx_ghost_pool_cleanup).  Rebuilt when the import it was built over is not
     * the live one, or the time is not the one it was built at. */
    gpu_index_segment_t *ghost = &idx->ghost;
    if(ghost->valid && (!pool_live || ghost->ghost_provenance_when_built != ghost_provenance_epoch() ||
                        ghost->source_base != ghost_base || ghost->source_count != ghost_end - ghost_base ||
                        ghost->ti_ref != t_now)) {
        sidx_segment_free(ghost);
    }
    /* Searched exactly only while its owners' certificate holds; otherwise there is no exact
     * search of the imported particles, kept or fresh. */
    if(walk_ghosts && !ghosts_current) {
        ngl_stop_empty(gnl, num_active, 7742, __LINE__, "gpu_ngb_list_build (caller '%s'): the imported particles are "
                       "not certified to be at the time of this search, so no exact search of them exists; neighbour "
                       "list left empty", caller_label ? caller_label : "?");
        return;
    }
    if(walk_ghosts && !ghost->valid) {
        /* Built aside and published only whole: a build that fails leaves no part of a
         * segment visible, and the owned segment untouched. For small exact device ghost
         * segments (<= 2048 ghosts), launch single-kernel fused builder and verify/publish
         * at ngl_build_impl's end-of-build fence (1 launch, 0 intermediate fences). */
        const struct SidxParticleSource src = {P_shared, CellP, ghost_base, ghost_end - ghost_base, ghost_base, type_bitmask, 1, 0};
        if(!callers_array && P_shared == P) {pending.arm_status_clear(Kokkos::DefaultExecutionSpace());}
        const bool try_fused_ghost = pending.status_pinned
            && !gizmo_gpu_default_space_is_host()
            && src.count > 0 && src.count <= 2048
            && pending.pin_small_meta();
        if(try_fused_ghost && sidx_try_build_ghost_small_fused_async(
                src, radius_policy, t_now, caller_label, &pending.fresh_ghost, g_sidx_ghost_pool.d_small_meta)) {
            pending.ghost_pending = true;
        } else {
            pending.release_small_meta();
            gpu_index_segment_t fresh;
            if(sidx_build_segment_now(src, 0, 0, radius_policy, caller_label, &fresh, &report)) {
                ngl_leave_csr_empty(gnl, num_active);
                return;
            }
            if(!fresh.rows_are_positions) {
                sidx_segment_free(&fresh);
                ngl_stop_empty(gnl, num_active, 7742, __LINE__, "gpu_ngb_list_build (caller '%s'): an imported particle is "
                               "not at the time of this search although its import was certified current; neighbour list "
                               "left empty", caller_label ? caller_label : "?");
                return;
            }
            fresh.ghost_provenance_when_built = ghost_provenance_epoch();
            *ghost = fresh;
            idx->cache_tbm = type_bitmask;
            idx->cache_radius_policy = radius_policy;
        }
    }

    /* How this search reads each segment (sfc_walk_frame).  The owned segment: exact when
     * nothing can have moved since its rows were written -- built at this time from members
     * that were all current then, and all current now; each member's reach is its stored
     * one when they are current (the rows were brought up to date above), otherwise its
     * drifted reach.  The ghost segment is always read exactly. */
    struct sfc_walk_frame own_frame;
    own_frame.D = (own->ti_ref < t_now) ? get_drift_factor_impl(own->ti_ref, t_now, 1.0, &host_tables) : 0.0;
    own_frame.exact = (own->ti_ref == t_now) && owned_current && own->rows_are_positions;
    own_frame.reach_current = owned_current;
    struct sfc_walk_frame ghost_frame;
    ghost_frame.D = 0.0;
    ghost_frame.exact = 1;
    ghost_frame.reach_current = 1;
    if(!(own_frame.D >= 0.0 && own_frame.D < 1.0e30)) {
        ngl_stop_empty(gnl, num_active, 7740, __LINE__, "gpu_ngb_list_build (caller '%s'): the drift interval since the "
                       "neighbour index was built is %g, which bounds nothing; neighbour list left empty",
                       caller_label ? caller_label : "?", own_frame.D);
        return;
    }
    const struct SidxSegmentView own_view = sidx_segment_view(*own, own_frame, 1);
    struct SidxSegmentView ghost_view;
    if(pending.ghost_pending) {
        ghost_view.rows = pending.fresh_ghost.d_compact_xyzh;
        ghost_view.tiles = pending.fresh_ghost.d_tiles;
        ghost_view.ntiles = pending.fresh_ghost.ntiles;
        ghost_view.pool = pending.fresh_ghost.d_pool;
        ghost_view.bvh = pending.fresh_ghost.d_bvh;
        ghost_view.root = 0;
        ghost_view.frame = ghost_frame;
    } else {
        ghost_view = sidx_segment_view(*ghost, ghost_frame, walk_ghosts);
    }

    /* Refill only the live rows, even when a tiny step borrows a large workspace. */
    const bool host_ngl = gizmo_gpu_default_space_is_host();
    recycle_csr = recycle_csr && !host_ngl;
    if(recycle_csr) {
        const std::lock_guard<std::mutex> lock(g_ngl_idle_csr_mutex);
        if(g_ngl_idle_csr.row_capacity >= num_active) {
            *gnl = g_ngl_idle_csr;
            g_ngl_idle_csr = {};
            gnl->num_active = num_active;
            gnl->total_pairs = 0;
        } else {
            /* On row growth the old pair storage can still service the scan. */
            gnl->neighbors = g_ngl_idle_csr.neighbors;
            gnl->pair_capacity = g_ngl_idle_csr.pair_capacity;
            g_ngl_idle_csr.neighbors = nullptr;
            gpu_ngb_list_free_unfenced(g_ngl_idle_csr);
        }
    }
    size_t active_bytes = (size_t)std::max(1, num_active) * sizeof(int);
    if(!gnl->d_active) {
        gnl->d_active = (int *)(recycle_csr ? ngl_alloc_shared(active_bytes, "ngl_pairs_active")
                                           : ngl_shared_pool_acquire(active_bytes, "ngl_pairs_active"));
    }
    if(!gnl->d_active) {ngl_build_leave_empty(gnl, num_active, NULL, NULL, NULL, NULL, "the active-index list", active_bytes); return;}
    if(!device_ids) {
        if(pending.has_pending()) {
            const int drc = pending.drain_and_verify(Kokkos::DefaultExecutionSpace(), false);
            if(drc != 0) {ngl_leave_csr_empty(gnl, num_active); return;}
        }
        memcpy(gnl->d_active, active_indices_host, num_active * sizeof(int));
    }

    /* Each query's radius and position.  A caller may supply either (a loop with a
     * different kernel than the particle's own, e.g. KernelRadiusDM or AGS_Hsml; a
     * source not backed by a P[] entry, e.g. a grid cell).  Otherwise they are the
     * query particle's own -- its reach under the loop's policy, its stored position,
     * which must be at the time of the search (checked below) -- and never the index's
     * rows, which describe members at the index's reference time.  Positions:
     * [aa*3 + k] for axis k. */
    size_t radii_bytes = (size_t)((num_active > 0) ? num_active : 1) * sizeof(double);
    size_t srcpos_bytes = (size_t)((num_active > 0) ? num_active : 1) * 3 * sizeof(double);
    struct NglPoolBorrowGuard {
        int &flag;
        bool active;
        explicit NglPoolBorrowGuard(int &f) : flag(f), active(false) {}
        void engage() {if(!active) {flag = 1; active = true;}}
        void release() {if(active) {flag = 0; active = false;}}
        ~NglPoolBorrowGuard() {
            if(active) {
                try {
                    Kokkos::fence("ngl_pool_borrow_recover");
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "gpu_ngb_list_build: pool borrow recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                release();
            }
        }
    };
    const size_t na_safe = (size_t)(num_active > 0 ? num_active : 1);
    const int scratch_stride = ngl_scratch_stride_for(na_safe);
    const size_t scratch_bytes = na_safe * (size_t)scratch_stride * sizeof(int);
    const size_t counts_bytes = na_safe * sizeof(int);
    const int canonical_q_min = !gizmo_gpu_memory_is_host_coherent() ? 1 : 512;
    canonical_query_rows = gizmo_particle_storage_device_reads_in_place() && (canonical_query_rows ||
        (!host_ngl && !callers_array && !search_radii_host && !source_positions_host && num_active >= canonical_q_min
         && (gizmo_particle_storage_is_device_resident()
             || own_frame.exact)));

    struct NglBuildLease {
        int &in_use;
        bool borrowed = false;
        bool on_device;
        void *first = nullptr, *second = nullptr;
        void borrow() {in_use = 1; borrowed = true;}
        void release() {
            if(borrowed) {in_use = 0; borrowed = false;}
            else if(on_device) {
                if(first) {gizmo_gpu_free_device_unfenced(first);}
                if(second) {gizmo_gpu_free_device_unfenced(second);}
            } else {
                if(first) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(first);}
                if(second) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(second);}
            }
            first = second = nullptr;
        }
        ~NglBuildLease() {
            if((first || second) && std::uncaught_exceptions()) {
                try {Kokkos::fence("ngl_build_lease_unwind");}
                catch(...) {gizmo_fatal_hard_exit_reviewed(90009003, "NGL lease recovery failed", __FILE__, __LINE__, __FUNCTION__);}
            }
            release();
        }
    } query_lease{g_ngl_scratch_pool.query_in_use, false, canonical_query_rows},
      scratch_lease{g_ngl_scratch_pool.scratch_in_use, false, true};
    double *d_radii = nullptr, *d_source_pos = nullptr;
    if(canonical_query_rows && ngl_scratch_pool_ensure_query(na_safe, &d_radii, &d_source_pos)) {
        query_lease.borrow();
    } else if(canonical_query_rows) {
        d_radii = (double *)ngl_alloc_device(radii_bytes, "ngl_pairs_radii");
        d_source_pos = d_radii ? (double *)ngl_alloc_device(srcpos_bytes, "ngl_pairs_source_pos") : nullptr;
        if(!d_radii || !d_source_pos) {
            if(d_radii) {gizmo_gpu_free_device_unfenced(d_radii); d_radii = nullptr;}
            if(d_source_pos) {gizmo_gpu_free_device_unfenced(d_source_pos); d_source_pos = nullptr;}
            canonical_query_rows = false;
            query_lease.on_device = false;
            d_radii = (double *)ngl_alloc_shared(radii_bytes, "ngl_pairs_radii");
            d_source_pos = d_radii ? (double *)ngl_alloc_shared(srcpos_bytes, "ngl_pairs_source_pos") : nullptr;
        }
    } else {
        d_radii = (double *)ngl_alloc_shared(radii_bytes, "ngl_pairs_radii");
        d_source_pos = d_radii ? (double *)ngl_alloc_shared(srcpos_bytes, "ngl_pairs_source_pos") : nullptr;
    }
    query_lease.first = d_radii;
    query_lease.second = d_source_pos;
    if(!d_radii || !d_source_pos) {
        ngl_build_leave_empty(gnl, num_active, nullptr, nullptr, nullptr, nullptr,
                              "the per-active queries", radii_bytes + srcpos_bytes);
        return;
    }
    if(recycle_csr && !gnl->d_radii) {
        gnl->d_radii = (double *)ngl_alloc_shared((size_t)IMAX(num_active, gnl->row_capacity) * sizeof(double),
                                                 "ngl_pairs_corridor_radii");
    }
    if(gnl->d_radii) {d_radii = gnl->d_radii;}
    /* Allocate CSR offsets (64-bit row pointers) */
    size_t offsets_bytes = (size_t)(num_active + 1) * sizeof(int64_t);
    if(!gnl->offsets) {
        gnl->offsets = (int64_t *)(recycle_csr ? ngl_alloc_shared(offsets_bytes, "ngl_pairs_offsets")
                                              : ngl_shared_pool_acquire(offsets_bytes, "ngl_pairs_offsets"));
        if(recycle_csr && gnl->offsets) {gnl->row_capacity = num_active;}
    }
    if(!gnl->offsets) {
        ngl_build_leave_empty(gnl, num_active, nullptr, nullptr,
                              NULL, NULL, "the CSR row offsets", offsets_bytes); return;
    }

    /* A query named by its particle index is searched from where that particle is, so it must be at the time of
     * the search: the import that brought its neighbours, the walk on the other route and the pair kernels all
     * read its stored position, and a prediction here would put the list in a frame of its own.  A source at
     * any other position passes it (source_positions_host). */
    long queries_not_current = 0;
    if(canonical_query_rows && num_active > 0) {
        if(!own_frame.exact && !callers_array && P_shared == P) {pending.arm_status_clear(Kokkos::DefaultExecutionSpace());}
        using namespace particle_arena;
        auto phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN), 0, "ngl_build_query_rows");
        const auto *p = phase.p;
        int *rows = gnl->d_active;
        const auto stage_query = KOKKOS_LAMBDA(int aa) {
            const int i = device_ids ? device_ids[aa] : rows[aa];
            if(device_ids) {rows[aa] = i;}
            d_radii[aa] = device_radii ? device_radii[aa]
                         : (raw_query_kernel_radius ? (double)p[i].KernelRadius : nlr_particle_symmetric_radius(p[i], radius_policy));
            const size_t off = (size_t)aa * 3;
            for(int k = 0; k < 3; ++k) {d_source_pos[off + k] = p[i].Pos[k];}
            return p[i].Ti_current != t_now;
        };
        try {
            if(own_frame.exact) {
                Kokkos::parallel_for("ngl_build_query_rows_current", num_active, stage_query);
                if(pending.has_pending() ? gizmo_gpu_check_launch_error("ngl_build_query_rows", num_active)
                                         : gizmo_gpu_check_last_error("ngl_build_query_rows", num_active)) {
                    Kokkos::fence("ngl_build_query_rows_error");
                    queries_not_current = num_active;
                }
            } else if(pending.status_pinned && g_ngl_scratch_pool.ngl_status_d) {
                int *const qbad_dev = g_ngl_scratch_pool.ngl_status_d + 1;
                Kokkos::parallel_for("ngl_build_query_rows_async", num_active, KOKKOS_LAMBDA(int aa) {
                    if(stage_query(aa)) {Kokkos::atomic_inc(qbad_dev);}
                });
                if(gizmo_gpu_check_launch_error("ngl_build_query_rows_async", num_active)) {
                    Kokkos::fence("ngl_build_query_rows_error");
                    queries_not_current = num_active;
                } else {
                    pending.query_async = true;
                }
            } else {
                Kokkos::parallel_reduce("ngl_build_query_rows", num_active,
                    KOKKOS_LAMBDA(int aa, long &bad) {bad += stage_query(aa);}, queries_not_current);
                if(gizmo_gpu_check_last_error("ngl_build_query_rows", num_active)) {
                    Kokkos::fence("ngl_build_query_rows_error");
                    queries_not_current = num_active;
                }
            }
        } catch(...) {
            Kokkos::fence("ngl_build_query_rows_recover");
            queries_not_current = num_active;
        }
        device_end(phase);
    } else {
        if(pending.has_pending()) {
            const int drc = pending.drain_and_verify(Kokkos::DefaultExecutionSpace(), false);
            if(drc != 0) {ngl_leave_csr_empty(gnl, num_active); return;}
        }
        if(device_ids && num_active > 0) {
            if(active_indices_host) {
                memcpy(gnl->d_active, active_indices_host, (size_t)num_active * sizeof(int));
            } else if(!gizmo_gpu_copy_from_device_staged(gnl->d_active, device_ids, (size_t)num_active * sizeof(int))) {
                ngl_build_leave_empty(gnl, num_active, nullptr, nullptr, NULL, NULL,
                                      "the fallback active-index list", (size_t)num_active * sizeof(int));
                return;
            }
        }
        bool copied_device_radii = false;
        if(device_radii && !search_radii_host && num_active > 0) {
            if(!gizmo_gpu_copy_from_device_staged(d_radii, device_radii, (size_t)num_active * sizeof(double))) {
                ngl_build_leave_empty(gnl, num_active, nullptr, nullptr, NULL, NULL,
                                      "the fallback search radii", (size_t)num_active * sizeof(double));
                return;
            }
            copied_device_radii = true;
        }
        const int *host_rows = active_indices_host ? active_indices_host : gnl->d_active;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(+:queries_not_current)
#endif
        for(int aa = 0; aa < num_active; aa++) {
            const int i = host_rows[aa];
            if(!copied_device_radii) {
                d_radii[aa] = search_radii_host ? search_radii_host[aa]
                            : (raw_query_kernel_radius ? (double)P_shared[i].KernelRadius : nlr_particle_symmetric_radius(P_shared[i], radius_policy));
            }
            if(source_positions_host) {
                for(int k = 0; k < 3; k++) {d_source_pos[aa*3 + k] = source_positions_host[aa*3 + k];}
            } else {
                if(!callers_array && P_shared[i].Ti_current != t_now) {queries_not_current++;}
                for(int k = 0; k < 3; k++) {d_source_pos[aa*3 + k] = (double)P_shared[i].Pos[k];}
            }
        }
    }
    if(queries_not_current > 0) {
        if(canonical_query_rows) {Kokkos::fence("ngl_query_failure");}
        ngl_stop_empty(gnl, num_active, 7743, __LINE__, "gpu_ngb_list_build (caller '%s'): %ld of %d queries named by "
                       "particle index are not at the time of the search, so they have no position the rest of the step "
                       "agrees on; neighbour list left empty", caller_label ? caller_label : "?", queries_not_current, num_active);
        return;
    }

    /* Per-particle scratchpad for fused single-pass build.
     * On CPU (HostSpace), avoid allocating/freeing num_active * 512 * 4 bytes (0.5-2 GB)
     * per call and 2 KB strided writes: use persistent per-thread dense std::vector<int>
     * buffers with an L1-hot stack staging buffer, then scatter into exact-size gnl->neighbors.
     * Produces the exact same CSR offsets and neighbor order as the GPU path. */
    bool chain_completed = false;
    if(host_ngl) {
        int n_threads = 1;
#ifdef _OPENMP
        n_threads = omp_get_max_threads();
        if(n_threads < 1) {n_threads = 1;}
#endif
        static std::vector<std::vector<int>> tls_ngb;
        static std::vector<int> host_counts, host_src_tid;
        static std::vector<int64_t> host_src_off;
        if((int)tls_ngb.size() < n_threads) {tls_ngb.resize((size_t)n_threads);}
        if(host_counts.size() < na_safe) {
            host_counts.resize(na_safe);
            host_src_tid.resize(na_safe);
            host_src_off.resize(na_safe);
        }
        const int smode = search_mode;
        const double sr_fac = search_radius_factor;
        const double j_rad_scale = j_kernel_radius_scale;
        const double *radii = d_radii;
        const double *src_pos = d_source_pos;
        const struct SidxSegmentView own_walk = own_view, ghost_walk = ghost_view;
        const int ngb_threaded = gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, num_active);
        const int base_chunk = gizmo_omp_particle_chunk(num_active);
        const int ngb_chunk = (base_chunk < 1) ? 1 : ((base_chunk > 64) ? 64 : base_chunk);
        (void)ngb_threaded;
        (void)ngb_chunk;
        if(max_pairs >= 0 && fit_sources && num_active > 1) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, ngb_chunk) if(ngb_threaded)
#endif
            for(int aa = 0; aa < num_active; aa++) {
                const double h_i = radii[aa] * sr_fac;
                const double pos_i[3] = {src_pos[aa*3+0], src_pos[aa*3+1], src_pos[aa*3+2]};
                host_counts[(size_t)aa] = sidx_search_segments(own_walk, ghost_walk, pos_i, h_i, j_rad_scale, smode,
                                                               nullptr, 0);
            }
            int64_t pre_total = 0;
            for(int aa = 0; aa < num_active; aa++) {
                gnl->offsets[aa] = pre_total;
                pre_total += (int64_t)host_counts[(size_t)aa];
            }
            gnl->offsets[num_active] = pre_total;
            if(pre_total > max_pairs) {
                int k = 1;
                while(k < num_active && gnl->offsets[k + 1] <= max_pairs) {k++;}
                *fit_sources = k;
                ngl_leave_csr_empty(gnl, num_active);
                cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                return;
            }
        }
        int host_oom = 0;
#ifdef _OPENMP
        #pragma omp parallel if(ngb_threaded)
#endif
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            std::vector<int> &buf = tls_ngb[(size_t)tid];
            buf.clear();
            int local_buf[NGL_SCRATCH_STRIDE_WIDE];
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, ngb_chunk)
#endif
            for(int aa = 0; aa < num_active; aa++) {
                if(__atomic_load_n(&host_oom, __ATOMIC_RELAXED)) {
                    host_counts[(size_t)aa] = 0;
                    host_src_tid[(size_t)aa] = tid;
                    host_src_off[(size_t)aa] = 0;
                    continue;
                }
                const double h_i = radii[aa] * sr_fac;
                const double pos_i[3] = {src_pos[aa*3+0], src_pos[aa*3+1], src_pos[aa*3+2]};
                const int cnt = sidx_search_segments(own_walk, ghost_walk, pos_i, h_i, j_rad_scale, smode,
                                                     local_buf, NGL_SCRATCH_STRIDE_WIDE);
                host_counts[(size_t)aa] = cnt;
                host_src_tid[(size_t)aa] = tid;
                const size_t base = buf.size();
                host_src_off[(size_t)aa] = (int64_t)base;
                if(cnt > 0) {
                    try {
                        if(cnt <= NGL_SCRATCH_STRIDE_WIDE) {
                            buf.insert(buf.end(), local_buf, local_buf + cnt);
                        } else {
                            buf.resize(base + (size_t)cnt);
                            sidx_search_segments(own_walk, ghost_walk, pos_i, h_i, j_rad_scale, smode,
                                                 buf.data() + base, cnt);
                        }
                    } catch(const std::bad_alloc &) {
                        host_counts[(size_t)aa] = 0;
                        buf.resize(base);
                        __atomic_store_n(&host_oom, 1, __ATOMIC_RELAXED);
                    }
                }
            }
        }
        if(host_oom) {
            gizmo_request_controlled_stop(913008, "NGL host build: neighbor scratch allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            for(auto &b : tls_ngb) {std::vector<int>().swap(b);}
            ngl_leave_csr_empty(gnl, num_active);
            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
            return;
        }
        int64_t total = 0;
        for(int aa = 0; aa < num_active; aa++) {
            gnl->offsets[aa] = total;
            total += (int64_t)host_counts[(size_t)aa];
        }
        if(total < 0 || (uint64_t)total > (uint64_t)(SIZE_MAX / sizeof(int))) {
            fprintf(stderr,
                "[NGL FATAL rank=%d] CSR total_pairs implausible: caller=%s num_active=%d "
                "total_pairs=%lld  search_radius_factor=%g j_kernel_radius_scale=%g\n",
                ThisTask, caller_label ? caller_label : "?", num_active, (long long)total,
                search_radius_factor, j_kernel_radius_scale);
            fflush(stderr);
            endrun(915100);
        }
        gnl->offsets[num_active] = total;
        gnl->total_pairs = total;

        /* Mirror the device path's bounded-list contract (max_pairs >= 0, fit_sources set) for batched group search. */
        if(max_pairs >= 0 && fit_sources && total > max_pairs && num_active > 1) {
            int k = 1;
            while(k < num_active && gnl->offsets[k + 1] <= max_pairs) {k++;}
            *fit_sources = k;
            constexpr size_t NGL_TLS_MAX_RETAINED_INTS = (size_t)4 * 1024 * 1024;
            for(auto &b : tls_ngb) {
                if(b.capacity() > NGL_TLS_MAX_RETAINED_INTS) {std::vector<int>().swap(b);}
            }
            ngl_leave_csr_empty(gnl, num_active);
            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
            return;
        }

        size_t neighbors_bytes = (size_t)((total > 0) ? total : 1) * sizeof(int);
        gnl->neighbors = ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors");
        if(!gnl->neighbors) {
            for(auto &b : tls_ngb) {std::vector<int>().swap(b);}
            std::vector<int>().swap(host_counts);
            std::vector<int>().swap(host_src_tid);
            std::vector<int64_t>().swap(host_src_off);
            ngl_build_leave_empty(gnl, num_active, nullptr, nullptr, nullptr, nullptr, "the CSR neighbour list", neighbors_bytes);
            return;
        }
        int *neighbors = gnl->neighbors;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(num_active > 1024)
#endif
        for(int aa = 0; aa < num_active; aa++) {
            const int cnt = host_counts[(size_t)aa];
            if(cnt > 0) {
                const int *src = tls_ngb[(size_t)host_src_tid[(size_t)aa]].data() + host_src_off[(size_t)aa];
                memcpy(neighbors + gnl->offsets[aa], src, (size_t)cnt * sizeof(int));
            }
        }
        /* Bound persistent per-thread scratch capacity so a one-off spike never stays resident. */
        constexpr size_t NGL_TLS_MAX_RETAINED_INTS = (size_t)4 * 1024 * 1024;
        for(auto &b : tls_ngb) {
            if(b.capacity() > NGL_TLS_MAX_RETAINED_INTS) {std::vector<int>().swap(b);}
        }
    } else {
    const Kokkos::DefaultExecutionSpace slice_exec;
    bool slice_done = false;
    {
        const bool has_own_seg   = (own_view.ntiles > 0 && own_view.root >= 0);
        const bool has_ghost_seg = (ghost_view.ntiles > 0 && ghost_view.root >= 0);
        const int enabled_tiles  = (has_own_seg ? own_view.ntiles : 0)
                                 + ((has_ghost_seg && !pending.ghost_pending) ? ghost_view.ntiles : 0);
        const bool want_slice_mode = !gizmo_gpu_default_space_is_host()
            && max_pairs < 0 && fit_sources == nullptr
            && d_radii != nullptr && d_source_pos != nullptr
            && num_active >= 1 && num_active <= 256
            && enabled_tiles >= 64;
        if(want_slice_mode) {
            auto max_seg_depth = [](int ntiles) {
                int d = 0;
                while((1 << (d + 1)) <= ntiles && d < 10) {++d;}
                return d;
            };
            const int own_max_d   = has_own_seg   ? max_seg_depth(own_view.ntiles)   : 0;
            /* Never descend into an async pending ghost BVH (host max_ntiles may exceed actual device ntiles):
             * walk it unsliced from root 0 (ghost_d = 0 -> 1 slice) while slicing own_view across CUs. */
            const int ghost_max_d = (has_ghost_seg && !pending.ghost_pending) ? max_seg_depth(ghost_view.ntiles) : 0;
            int own_d   = has_own_seg   ? (own_max_d < 3 ? own_max_d : 3)     : 0;
            int ghost_d = (has_ghost_seg && !pending.ghost_pending) ? (ghost_max_d < 3 ? ghost_max_d : 3) : 0;
            auto seg_slices = [&](bool en, int d) { return en ? (1 << d) : 0; };
            while(num_active * (seg_slices(has_own_seg, own_d) + seg_slices(has_ghost_seg, ghost_d)) < 2048) {
                const bool can_own   = has_own_seg   && (own_d < own_max_d)
                    && (num_active * ((1 << (own_d + 1)) + seg_slices(has_ghost_seg, ghost_d)) <= NGL_SLICE_MAX_TOTAL);
                const bool can_ghost = has_ghost_seg && (ghost_d < ghost_max_d)
                    && (num_active * (seg_slices(has_own_seg, own_d) + (1 << (ghost_d + 1))) <= NGL_SLICE_MAX_TOTAL);
                if(!can_own && !can_ghost) {break;}
                if(can_own && (!can_ghost || (own_view.ntiles >> own_d) >= (ghost_view.ntiles >> ghost_d))) {
                    ++own_d;
                } else {
                    ++ghost_d;
                }
            }
            const int own_S = seg_slices(has_own_seg, own_d);
            const int ghost_S = seg_slices(has_ghost_seg, ghost_d);
            const int slices_per_row = own_S + ghost_S;
            const int total_slices = num_active * slices_per_row;
            const int vlen = ngl_walk_lanes_per_query(num_active);
            int *d_sc = nullptr;
            int64_t *d_so = nullptr;
            if((own_d >= 1 || ghost_d >= 1) && slices_per_row >= 2
               && total_slices > 0 && total_slices <= NGL_SLICE_MAX_TOTAL && vlen >= 8
               && ngl_scratch_pool_ensure_slice(&d_sc, &d_so)) {
                int *d_slice_cand = nullptr;
                int *d_slice_meta = nullptr;
                int *h_slice_meta_pin = nullptr;
                const int slice_stride = (int)(NGL_SLICE_CAND_INTS / (size_t)total_slices);
                bool use_slice_single = ngl_scratch_pool_ensure_slice_single(&d_slice_cand, &d_slice_meta, &h_slice_meta_pin);
                NglPoolBorrowGuard slice_guard(g_ngl_scratch_pool.slice_in_use);
                slice_guard.engage();
                const int smode = search_mode;
                const double sr_fac = search_radius_factor;
                const double j_rad_scale = j_kernel_radius_scale;
                const double *radii = d_radii;
                const double *src_pos = d_source_pos;
                const struct SidxSegmentView own_walk = own_view, ghost_walk = ghost_view;
                const int *const status_chk = pending.status_pinned ? g_ngl_scratch_pool.ngl_status_d : nullptr;
                const int *const gmeta_chk  = pending.ghost_pending ? g_sidx_ghost_pool.d_small_meta : nullptr;
                using NglScratchI = Kokkos::View<int *, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                const size_t per_row_sh = NglScratchI::shmem_size(TILE_BVH_STACK_SIZE);
                const auto slice_count_fn = KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                    const int idx = team.league_rank();
                    if((status_chk && (status_chk[0] || status_chk[1]))
                       || (gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))) {
                        Kokkos::single(Kokkos::PerThread(team), [&]() {d_sc[idx] = 0;});
                        return;
                    }
                    const int aa = idx / slices_per_row;
                    const int rem = idx - aa * slices_per_row;
                    const bool is_ghost = (rem >= own_S);
                    const int s = is_ghost ? (rem - own_S) : rem;
                    const int s_depth = is_ghost ? ghost_d : own_d;
                    const struct SidxSegmentView &seg = is_ghost ? ghost_walk : own_walk;
                    const double h_i = radii[aa] * sr_fac;
                    const double pos_i[3] = {src_pos[aa*3+0], src_pos[aa*3+1], src_pos[aa*3+2]};
                    const int root = bvh_subtree_root_for_slice(pos_i, h_i, j_rad_scale, smode,
                                                                seg.bvh, seg.root, nullptr, (1u << 6) - 1u,
                                                                seg.frame, s_depth, s);
                    NglScratchI row_stack(team.thread_scratch(0), TILE_BVH_STACK_SIZE);
                    const int cnt = (root >= 0)
                        ? sidx_search_segment_root_team_lds(team, seg, root, pos_i, h_i, j_rad_scale, smode,
                                                            nullptr, 0, row_stack.data(), vlen, 1)
                        : 0;
                    Kokkos::single(Kokkos::PerThread(team), [&]() {d_sc[idx] = cnt;});
                };
                const auto slice_single_fn = KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                    const int idx = team.league_rank();
                    if((status_chk && (status_chk[0] || status_chk[1]))
                       || (gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))) {
                        Kokkos::single(Kokkos::PerThread(team), [&]() {d_sc[idx] = 0;});
                        return;
                    }
                    const int aa = idx / slices_per_row;
                    const int rem = idx - aa * slices_per_row;
                    const bool is_ghost = (rem >= own_S);
                    const int s = is_ghost ? (rem - own_S) : rem;
                    const int s_depth = is_ghost ? ghost_d : own_d;
                    const struct SidxSegmentView &seg = is_ghost ? ghost_walk : own_walk;
                    const double h_i = radii[aa] * sr_fac;
                    const double pos_i[3] = {src_pos[aa*3+0], src_pos[aa*3+1], src_pos[aa*3+2]};
                    const int root = bvh_subtree_root_for_slice(pos_i, h_i, j_rad_scale, smode,
                                                                seg.bvh, seg.root, nullptr, (1u << 6) - 1u,
                                                                seg.frame, s_depth, s);
                    NglScratchI row_stack(team.thread_scratch(0), TILE_BVH_STACK_SIZE);
                    int *const dst_slice = d_slice_cand ? (&d_slice_cand[(size_t)idx * (size_t)slice_stride]) : nullptr;
                    const int cap_slice = d_slice_cand ? slice_stride : 0;
                    const int cnt = (root >= 0)
                        ? sidx_search_segment_root_team_lds(team, seg, root, pos_i, h_i, j_rad_scale, smode,
                                                            dst_slice, cap_slice, row_stack.data(), vlen, 1)
                        : 0;
                    Kokkos::single(Kokkos::PerThread(team), [&]() {
                        d_sc[idx] = cnt;
                        if(d_slice_meta && cnt > slice_stride) {Kokkos::atomic_store(&d_slice_meta[1], 1);}
                    });
                };
                const struct particle_data *const P_exact = P_shared;
                const int tbm_exact = type_bitmask;
                const mode_b_radius_policy_t pol_exact = radius_policy;
                const int first_ex_exact = walk_ghosts ? ghost_base : num_total;
                const auto slice_single_exact_fn = KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                    const int idx = team.league_rank();
                    if((status_chk && (status_chk[0] || status_chk[1]))
                       || (gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))) {
                        Kokkos::single(Kokkos::PerThread(team), [&]() {d_sc[idx] = 0;});
                        return;
                    }
                    const int aa = idx / slices_per_row;
                    const int rem = idx - aa * slices_per_row;
                    const bool is_ghost = (rem >= own_S);
                    const int s = is_ghost ? (rem - own_S) : rem;
                    const int s_depth = is_ghost ? ghost_d : own_d;
                    const struct SidxSegmentView &seg = is_ghost ? ghost_walk : own_walk;
                    const double h_i = radii[aa] * sr_fac;
                    const double pos_i[3] = {src_pos[aa*3+0], src_pos[aa*3+1], src_pos[aa*3+2]};
                    const int root = bvh_subtree_root_for_slice(pos_i, h_i, j_rad_scale, smode,
                                                                seg.bvh, seg.root, nullptr, (1u << 6) - 1u,
                                                                seg.frame, s_depth, s);
                    NglScratchI row_stack(team.thread_scratch(0), TILE_BVH_STACK_SIZE);
                    int *const dst_slice = d_slice_cand ? (&d_slice_cand[(size_t)idx * (size_t)slice_stride]) : nullptr;
                    const int cap_slice = d_slice_cand ? slice_stride : 0;
                    int cnt = (root >= 0)
                        ? sidx_search_segment_root_team_lds(team, seg, root, pos_i, h_i, j_rad_scale, smode,
                                                            dst_slice, cap_slice, row_stack.data(), vlen, 1)
                        : 0;
                    if(cnt > slice_stride) {
                        Kokkos::single(Kokkos::PerThread(team), [&]() {
                            d_sc[idx] = cnt;
                            if(d_slice_meta) {Kokkos::atomic_store(&d_slice_meta[1], 1);}
                        });
                        return;
                    }
                    if(cnt > 0 && dst_slice) {
                        /* cnt is row-uniform across all vlen lanes (TileCandidateStoreTeam::count);
                         * team_barrier ensures cross-lane stores into dst_slice[0..cnt-1] are visible. */
                        team.team_barrier();
                        cnt = ngl_vector_ballot_compact(team, cnt, vlen, 0,
                            [&](const int k) {
                                return ngl_exact_keep(dst_slice[k], first_ex_exact, P_exact, tbm_exact,
                                                      pos_i, h_i, j_rad_scale, smode, pol_exact);
                            },
                            [&](const int j, const int pos) {
                                dst_slice[pos] = j;
                            });
                    }
                    Kokkos::single(Kokkos::PerThread(team), [&]() {
                        d_sc[idx] = cnt;
                    });
                };
                const auto make_slice_fill = [&](int *neighbors_ptr) {
                    return KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                        const int idx = team.league_rank();
                        const int sc = d_sc[idx];
                        if(sc <= 0) {return;}
                        const int64_t dst = d_so[idx];
                        const int aa = idx / slices_per_row;
                        const int rem = idx - aa * slices_per_row;
                        const bool is_ghost = (rem >= own_S);
                        const int s = is_ghost ? (rem - own_S) : rem;
                        const int s_depth = is_ghost ? ghost_d : own_d;
                        const struct SidxSegmentView &seg = is_ghost ? ghost_walk : own_walk;
                        const double h_i = radii[aa] * sr_fac;
                        const double pos_i[3] = {src_pos[aa*3+0], src_pos[aa*3+1], src_pos[aa*3+2]};
                        const int root = bvh_subtree_root_for_slice(pos_i, h_i, j_rad_scale, smode,
                                                                    seg.bvh, seg.root, nullptr, (1u << 6) - 1u,
                                                                    seg.frame, s_depth, s);
                        if(root < 0) {return;}
                        NglScratchI row_stack(team.thread_scratch(0), TILE_BVH_STACK_SIZE);
                        (void)sidx_search_segment_root_team_lds(team, seg, root, pos_i, h_i, j_rad_scale, smode,
                                                                &neighbors_ptr[dst], sc, row_stack.data(), vlen, 1);
                    };
                };
                static int s_ngb_slice_count_rows_max[7]  = {-1, -1, -1, -1, -1, -1, -1};
                static int s_ngb_slice_single_rows_max[7] = {-1, -1, -1, -1, -1, -1, -1};
                static int s_ngb_slice_single_exact_rows_max[7] = {-1, -1, -1, -1, -1, -1, -1};
                int vslot = 0;
                for(int w = vlen; w > 1 && vslot < 6; w >>= 1) {++vslot;}
                int count_rows_max = s_ngb_slice_count_rows_max[vslot];
                if(count_rows_max < 0) {
                    const int cmax = gizmo_gpu_team_size_max_rows(slice_count_fn, vlen, per_row_sh);
                    const int fmax = (cmax >= 1) ? gizmo_gpu_team_size_max_rows(make_slice_fill(nullptr), vlen, per_row_sh) : 0;
                    count_rows_max = (cmax < fmax) ? cmax : fmax;
                    if(count_rows_max > 0) {s_ngb_slice_count_rows_max[vslot] = count_rows_max;}
                }
                if(use_slice_single) {
                    int smax = s_ngb_slice_single_rows_max[vslot];
                    if(smax < 0) {
                        smax = gizmo_gpu_team_size_max_rows(slice_single_fn, vlen, per_row_sh);
                        s_ngb_slice_single_rows_max[vslot] = smax;
                    }
                    if(smax < 1) {use_slice_single = false;}
                }
                bool inline_exact_trim = false;
#ifndef GHOST_WRITE_DETECTOR
                if(use_slice_single && pool_current && !own_frame.exact
                   && !callers_array && P_shared == P
                   && gizmo_particle_storage_is_device_resident()
                   && !gizmo_gpu_default_space_is_host()
                   && !gizmo_gpu_memory_is_host_coherent()) {
                    int emax = s_ngb_slice_single_exact_rows_max[vslot];
                    if(emax < 0) {
                        emax = gizmo_gpu_team_size_max_rows(slice_single_exact_fn, vlen, per_row_sh);
                        s_ngb_slice_single_exact_rows_max[vslot] = emax;
                    }
                    inline_exact_trim = (emax >= 1);
                }
#endif
                if(count_rows_max >= 1) {
                    using NglScratchI64 = Kokkos::View<int64_t *, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    int64_t *offsets = gnl->offsets;
                    const int n_rows = num_active;
                    constexpr int kScanTeam = 256;
                    constexpr int kCompactTeam = 32;
                    constexpr bool slice_pin_dev_ok = Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;

                    auto launch_slice_scan = [&](const char *label, bool write_meta, int64_t meta_cap, int *drift_cnt_clr) {
                        Kokkos::TeamPolicy<> spol(slice_exec, 1, kScanTeam, 1);
                        spol.set_scratch_size(0, Kokkos::PerTeam(NglScratchI64::shmem_size(kScanTeam)));
                        Kokkos::parallel_for(label, spol,
                            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                const int tid = team.team_rank();
                                const int tsize = team.team_size();
                                NglScratchI64 s_blk(team.team_scratch(0), tsize);
                                const int chunk = (total_slices + tsize - 1) / tsize;
                                const int lo = tid * chunk;
                                const int hi = (lo + chunk < total_slices) ? (lo + chunk) : total_slices;
                                int64_t my_sum = 0;
                                for(int k = lo; k < hi; ++k) {my_sum += (int64_t)d_sc[k];}
                                s_blk(tid) = my_sum;
                                team.team_barrier();
                                int64_t grand = 0;
                                Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, tsize),
                                    [&](int i, int64_t &upd, bool final) {
                                        const int64_t v = s_blk(i);
                                        if(final) {s_blk(i) = upd;}
                                        upd += v;
                                    }, grand);
                                team.team_barrier();
                                int64_t cur = s_blk(tid);
                                for(int k = lo; k < hi; ++k) {
                                    d_so[k] = cur;
                                    cur += (int64_t)d_sc[k];
                                }
                                if(tid == 0) {
                                    offsets[n_rows] = grand;
                                    if(drift_cnt_clr) {drift_cnt_clr[0] = 0; drift_cnt_clr[1] = 0;}
                                    if(write_meta) {
                                        const bool prod_bad = (status_chk && (status_chk[0] || status_chk[1]))
                                            || (gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]));
                                        const int ovf_flag = d_slice_meta[1];
                                        const bool fast_ok = !prod_bad && (ovf_flag == 0)
                                            && (grand >= 0) && (grand <= meta_cap);
                                        d_slice_meta[0] = fast_ok ? 1 : 0;
                                        if constexpr (slice_pin_dev_ok) {
                                            if(h_slice_meta_pin) {
                                                h_slice_meta_pin[0] = fast_ok ? 1 : 0;
                                                h_slice_meta_pin[1] = ovf_flag;
                                            }
                                        }
                                    }
                                }
                                team.team_barrier();
                                for(int aa = tid; aa < n_rows; aa += tsize) {
                                    offsets[aa] = d_so[aa * slices_per_row];
                                }
                            });
                    };

                    auto drain_pending_or_stop = [&]() -> bool {
                        if(!pending.has_pending()) {return false;}
                        const int drc = pending.drain_and_verify(slice_exec, /*already_fenced=*/true);
                        if(drc == 2) {
                            slice_guard.release();
                            ngl_stop_empty(gnl, num_active, 7743, __LINE__,
                                "gpu_ngb_list_build (caller '%s'): %ld of %d queries named by "
                                "particle index are not at the time of the search, so they have no position the rest of the step "
                                "agrees on; neighbour list left empty", caller_label ? caller_label : "?",
                                pending.queries_bad_out, num_active);
                            return true;
                        }
                        if(drc != 0) {slice_guard.release(); ngl_leave_csr_empty(gnl, num_active); return true;}
                        return false;
                    };

                    auto launch_slice_copy_from_cand = [&](int *dst_neighbors) {
                        Kokkos::TeamPolicy<> kpol(slice_exec, total_slices, kCompactTeam, 1);
                        Kokkos::parallel_for("ngb_slice_copy_cand", kpol,
                            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                const int idx = team.league_rank();
                                const int sc = d_sc[idx];
                                if(sc <= 0) {return;}
                                const int64_t dst = d_so[idx];
                                const int *const src = &d_slice_cand[(size_t)idx * (size_t)slice_stride];
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, sc), [&](const int k) {
                                    dst_neighbors[dst + (int64_t)k] = src[k];
                                });
                            });
                    };

                    auto finish_slice_realloc_and_fill = [&](bool can_copy_cand) -> bool {
                        if(!can_copy_cand && inline_exact_trim) {
                            /* Rare slice_stride overflow under inline_exact_trim: non-overflowing slices
                             * stored filtered counts in d_sc, so restore exact raw counts before unfiltered
                             * make_slice_fill (covers Path B, drift-refused, and post-drift realloc sites). */
                            Kokkos::TeamPolicy<> rpol(slice_exec, total_slices, 1, vlen);
                            rpol.set_scratch_size(0, Kokkos::PerThread(per_row_sh));
                            Kokkos::parallel_for("ngb_slice_recount", rpol, slice_count_fn);
                            launch_slice_scan("ngb_slice_scan_recount", /*write_meta=*/false, 0, nullptr);
                            OTH_CONTROL_SITE(NglBuildFence);
                            slice_exec.fence("ngb_slice_recount");
                            if(gizmo_gpu_check_last_error("ngb_slice_recount", num_active) != 0) {
                                slice_guard.release();
                                ngl_leave_csr_empty(gnl, num_active);
                                return true;
                            }
                        }
                        const int64_t total = gnl->offsets[num_active];
                        if(total < 0 || (uint64_t)total > (uint64_t)(SIZE_MAX / sizeof(int))) {
                            fprintf(stderr,
                                "[NGL FATAL rank=%d] CSR total_pairs implausible (slice): caller=%s num_active=%d "
                                "total_pairs=%lld  search_radius_factor=%g j_kernel_radius_scale=%g\n",
                                ThisTask, caller_label ? caller_label : "?", num_active, (long long)total,
                                search_radius_factor, j_kernel_radius_scale);
                            fflush(stderr);
                            endrun(915100);
                        }
                        const int64_t required_pairs = total > 0 ? total : 1;
                        if(!gnl->neighbors || gnl->pair_capacity < required_pairs) {
                            if(gnl->neighbors) {ngl_ngb_pool_release(gnl->neighbors, true); gnl->neighbors = nullptr;}
                            const size_t row_bytes = gpu_ngb_list_storage_bytes(*gnl);
                            const int64_t retain_pairs = row_bytes < NGL_CSR_RETAIN_CAP
                                ? (int64_t)((NGL_CSR_RETAIN_CAP - row_bytes) / sizeof(int)) : 0;
                            int64_t capacity = (recycle_csr && required_pairs < retain_pairs)
                                ? std::min(retain_pairs, required_pairs + required_pairs / 4) : required_pairs;
                            size_t neighbors_bytes = (size_t)capacity * sizeof(int);
                            gnl->neighbors = (int *)(recycle_csr ? ngl_alloc_device(neighbors_bytes, "ngl_pairs_neighbors")
                                                                 : ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors"));
                            if(!gnl->neighbors && capacity != required_pairs) {
                                capacity = required_pairs;
                                neighbors_bytes = (size_t)capacity * sizeof(int);
                                gnl->neighbors = (int *)(recycle_csr ? ngl_alloc_device(neighbors_bytes, "ngl_pairs_neighbors_exact")
                                                                     : ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors_exact"));
                            }
                            if(!gnl->neighbors) {
                                (void)gpu_ngb_build_scratch_trim_if_idle();
                                capacity = required_pairs;
                                neighbors_bytes = (size_t)capacity * sizeof(int);
                                gnl->neighbors = (int *)(recycle_csr ? ngl_alloc_device(neighbors_bytes, "ngl_pairs_neighbors_reclaim")
                                                                     : ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors_reclaim"));
                            }
                            gnl->pair_capacity = (recycle_csr && gnl->neighbors) ? capacity : 0;
                        }
                        if(!gnl->neighbors) {
                            /* Fall through to the full path, which can release the query lease and retry. */
                            gnl->total_pairs = 0;
                            slice_guard.release();
                            return false;
                        }
                        gnl->total_pairs = total;
                        if(total > 0) {
                            if(can_copy_cand) {
                                launch_slice_copy_from_cand(gnl->neighbors);
                            } else {
                                Kokkos::TeamPolicy<> fpol(slice_exec, total_slices, 1, vlen);
                                fpol.set_scratch_size(0, Kokkos::PerThread(per_row_sh));
                                Kokkos::parallel_for("ngb_slice_fill", fpol, make_slice_fill(gnl->neighbors));
                            }
                            OTH_CONTROL_SITE(NglBuildFence);
                            slice_exec.fence(can_copy_cand ? "ngb_slice_copy_cand" : "ngb_slice_fill");
                            if(gizmo_gpu_check_last_error(can_copy_cand ? "ngb_slice_copy_cand" : "ngb_slice_fill", num_active) != 0) {
                                slice_guard.release();
                                ngl_leave_csr_empty(gnl, num_active);
                                return true; /* caller checks gnl->neighbors/err via empty flag; handle cleanly below */
                            }
                        }
                        slice_guard.release();
                        slice_done = true;
                        return false;
                    };

                    if(use_slice_single) {
                        const bool need_drift_sl = !pool_current;
                        const bool need_trim_sl  = !own_frame.exact;
                        constexpr int64_t kSliceChainCapPairs = (32LL * 1024 * 1024) / (int64_t)sizeof(int);
                        auto &pool = g_ngl_scratch_pool;
                        const size_t na_p1 = (size_t)num_active + 1u;
                        const int64_t chain_pcap = (gnl->neighbors && gnl->pair_capacity >= 64)
                            ? std::min(gnl->pair_capacity, kSliceChainCapPairs) : 0;
                        bool can_slice_chain = false;
                        bool want_slice_keep = false;
#ifndef GHOST_WRITE_DETECTOR
                        if(!inline_exact_trim && recycle_csr && gnl->neighbors && gnl->pair_capacity >= 64
                           && need_trim_sl && !callers_array && P_shared == P
                           && gizmo_particle_storage_is_device_resident()
                           && !gizmo_gpu_default_space_is_host()
                           && !gizmo_gpu_memory_is_host_coherent()
                           && (!need_drift_sl || (All.GPUDriftOffloadMinCount != INT_MAX
                                                  && (!pending.has_pending() || !All.ComovingIntegrationOn || g_ngl_drift_async_primed)))
                           && !pool.closed && !pool.drift_in_use && !pool.trim_in_use) {
                            const bool drift_tags_warm = !need_drift_sl || (num_total > 0
                                && pool.drift_seen && pool.drift_seen_cap >= (size_t)num_total
                                && pool.drift_behind && pool.drift_behind_cap >= (size_t)num_total
                                && pool.drift_cnt && pool.drift_seen_gen != UINT_MAX);
                            if(drift_tags_warm) {
                                auto calc_add = [&]() -> size_t {
                                    size_t b = 0;
                                    if(!pool.trim_kept || pool.trim_kept_cap < na_p1) {b += ngl_alloc_rounded_bytes(na_p1 * sizeof(int64_t));}
                                    if(!pool.trim_spare || pool.trim_spare_cap < chain_pcap) {b += ngl_alloc_rounded_bytes((size_t)chain_pcap * sizeof(int));}
                                    return b;
                                };
                                auto calc_keep_add = [&]() -> size_t {
                                    return (!pool.trim_keep || pool.trim_keep_cap < (size_t)chain_pcap)
                                        ? ngl_alloc_rounded_bytes((size_t)chain_pcap * sizeof(unsigned char)) : 0u;
                                };
                                size_t add_b = calc_add();
                                bool pre_ok = (add_b == 0) || (gizmo_device_has_room(add_b, 0.25) != 0);
                                if(pre_ok && add_b > 0) {
                                    const size_t post_b = calc_add();
                                    if(post_b > add_b) {pre_ok = (gizmo_device_has_room(post_b, 0.25) != 0);}
                                }
                                const size_t keep_add_b = pre_ok ? calc_keep_add() : 0u;
                                want_slice_keep = pre_ok && keep_add_b > 0
                                    && ngl_optional_device_fits_no_trim(calc_add() + keep_add_b, 0.25);
                                const bool drift_still_warm = !need_drift_sl || (num_total > 0
                                    && pool.drift_seen && pool.drift_seen_cap >= (size_t)num_total
                                    && pool.drift_behind && pool.drift_behind_cap >= (size_t)num_total
                                    && pool.drift_cnt && pool.drift_seen_gen != UINT_MAX);
                                can_slice_chain = pre_ok && drift_still_warm;
                            }
                        }
#endif
                        NglPoolBorrowGuard ch_drift_guard(pool.drift_in_use);
                        NglPoolBorrowGuard ch_trim_guard(pool.trim_in_use);
                        if(can_slice_chain) {
                            if(need_drift_sl) {ch_drift_guard.engage();}
                            ch_trim_guard.engage();
                            bool bufs_ok = true;
                            if(need_drift_sl && !pool.drift_cnt_pin) {
                                pool.drift_cnt_pin = (int *)gizmo_gpu_alloc_pinned_host(2u * sizeof(int), "ngl_drift_cnt_pin");
                                if(!pool.drift_cnt_pin) {bufs_ok = false;}
                            }
                            if(bufs_ok && (!pool.trim_kept || pool.trim_kept_cap < na_p1)) {
                                NglScopedDevFree nk_g;
                                nk_g.ptr = gizmo_gpu_alloc_device(na_p1 * sizeof(int64_t), "ngl_trim_kept");
                                if(nk_g.ptr) {
                                    if(pool.trim_kept) {slice_exec.fence("ngl_trim_kept_grow"); gizmo_gpu_free_device_unfenced(pool.trim_kept);}
                                    pool.trim_kept = (int64_t *)nk_g.release();
                                    pool.trim_kept_cap = na_p1;
                                } else {bufs_ok = false;}
                            }
                            if(bufs_ok && (!pool.trim_off_pin || pool.trim_off_pin_cap < na_p1)) {
                                const size_t next_p = std::max(na_p1, pool.trim_kept_cap);
                                if(pool.trim_off_pin) {
                                    slice_exec.fence("ngl_trim_off_pin_grow");
                                    gizmo_gpu_free_pinned_host(pool.trim_off_pin);
                                    pool.trim_off_pin = nullptr;
                                    pool.trim_off_pin_cap = 0;
                                }
                                int64_t *np = (int64_t *)gizmo_gpu_alloc_pinned_host(next_p * sizeof(int64_t), "ngl_trim_off_pin");
                                if(np) {
                                    pool.trim_off_pin = np;
                                    pool.trim_off_pin_cap = next_p;
                                } else {bufs_ok = false;}
                            }
                            if(bufs_ok && (!pool.trim_spare || pool.trim_spare_cap < chain_pcap)) {
                                NglScopedDevFree ns_sp;
                                ns_sp.ptr = gizmo_gpu_alloc_device((size_t)chain_pcap * sizeof(int), "ngl_trim_spare");
                                if(ns_sp.ptr) {
                                    if(pool.trim_spare) {slice_exec.fence("ngl_trim_spare_grow"); gizmo_gpu_free_device_unfenced(pool.trim_spare);}
                                    pool.trim_spare = (int *)ns_sp.release();
                                    pool.trim_spare_cap = chain_pcap;
                                } else {bufs_ok = false;}
                            }
                            if(bufs_ok && want_slice_keep && (!pool.trim_keep || pool.trim_keep_cap < (size_t)chain_pcap)) {
                                NglScopedDevFree nm_g;
                                nm_g.ptr = gizmo_gpu_alloc_device((size_t)chain_pcap * sizeof(unsigned char), "ngl_trim_keep");
                                if(nm_g.ptr) {
                                    if(pool.trim_keep) {slice_exec.fence("ngl_trim_keep_grow"); gizmo_gpu_free_device_unfenced(pool.trim_keep);}
                                    pool.trim_keep = (unsigned char *)nm_g.release();
                                    pool.trim_keep_cap = (size_t)chain_pcap;
                                }
                            }
                            if(!bufs_ok) {
                                ch_trim_guard.release();
                                ch_drift_guard.release();
                                can_slice_chain = false;
                            }
                        }

                        const int64_t fast_pcap = can_slice_chain
                            ? chain_pcap
                            : ((recycle_csr && gnl->neighbors && gnl->pair_capacity > 0) ? gnl->pair_capacity : 0);
                        bool chain_drift_launched = false;
                        bool chain_drift_attempted = false;
                        bool chain_drift_refused = false;
                        try {
                            Kokkos::deep_copy(slice_exec,
                                Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_slice_meta, 2), 0);

                            Kokkos::TeamPolicy<> cpol(slice_exec, total_slices, 1, vlen);
                            cpol.set_scratch_size(0, Kokkos::PerThread(per_row_sh));
                            if(inline_exact_trim) {
                                Kokkos::parallel_for("ngb_slice_single_exact", cpol, slice_single_exact_fn);
                            } else {
                                Kokkos::parallel_for("ngb_slice_single_pass", cpol, slice_single_fn);
                            }
                            if(gizmo_gpu_check_launch_error("ngb_slice_single_pass", num_active) != 0) {
                                slice_exec.fence("ngb_slice_single_launch_err");
                                pending.discard_after_fence(true);
                                ch_trim_guard.release();
                                ch_drift_guard.release();
                                slice_guard.release();
                                ngl_leave_csr_empty(gnl, num_active);
                                cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                return;
                            }

                            launch_slice_scan("ngb_slice_scan_single", /*write_meta=*/true, fast_pcap,
                                              (can_slice_chain && need_drift_sl) ? pool.drift_cnt : nullptr);

                            if(fast_pcap > 0) {
                                int *const dst_ngb = gnl->neighbors;
                                const bool do_behind = can_slice_chain && need_drift_sl;
                                unsigned int *const d_seen = do_behind ? pool.drift_seen : nullptr;
                                int *const d_behind = do_behind ? pool.drift_behind : nullptr;
                                int *const d_cnt = do_behind ? pool.drift_cnt : nullptr;
                                const unsigned int gen = do_behind ? (++pool.drift_seen_gen) : 0u;
                                const struct particle_data *const P_dev = P_shared;
                                const int gh_curr = ghosts_current;
                                const int gh_base = ghost_base;
                                const int ntot = num_total;
                                const integertime t1 = t_now;
                                Kokkos::TeamPolicy<> kpol(slice_exec, total_slices, kCompactTeam, 1);
                                Kokkos::parallel_for("ngb_slice_compact", kpol,
                                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                        if(d_slice_meta[0] == 0) {return;}
                                        const int idx = team.league_rank();
                                        const int sc = d_sc[idx];
                                        if(sc <= 0) {return;}
                                        const int64_t dst = d_so[idx];
                                        const int *const src = &d_slice_cand[(size_t)idx * (size_t)slice_stride];
                                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, sc), [&](const int k) {
                                            const int j = src[k];
                                            dst_ngb[dst + (int64_t)k] = j;
                                            if(do_behind && j >= 0 && j < ntot && !(gh_curr && j >= gh_base)
                                               && P_dev[j].Ti_current != t1) {
                                                if(Kokkos::atomic_exchange(&d_seen[j], gen) != gen) {
                                                    const int pos = Kokkos::atomic_fetch_add(d_cnt, 1);
                                                    if(pos >= 0 && pos < ntot) {d_behind[pos] = j;}
                                                }
                                            }
                                        });
                                    });
                            }

                            if(can_slice_chain) {
                                if(need_drift_sl) {
                                    const int drift_hint = (int)std::max<int64_t>(256, std::min<int64_t>(65536, (int64_t)num_active * 128));
                                    chain_drift_attempted = true;
                                    const int rc_ch = drift_particles_device_unique_async(
                                        pool.drift_behind, num_total, t_now, pool.drift_cnt + 1, /*mark_dirty_spatial=*/true,
                                        /*count_dev=*/pool.drift_cnt, /*defer_shadow_dirty=*/true, /*launch_hint=*/drift_hint);
                                    if(rc_ch == 0) {
                                        g_ngl_drift_async_primed = true;
                                        chain_drift_launched = true;
                                    } else if(rc_ch < 0) {
                                        chain_drift_attempted = false;
                                        if(gizmo_controlled_stop_local_reason() != NULL) {
                                            slice_exec.fence("ngb_slice_chain_drift_stop");
                                            pending.discard_after_fence(true);
                                            if(gnl->offsets) {for(int aa = 0; aa <= num_active; ++aa) {gnl->offsets[aa] = 0;}}
                                            gnl->total_pairs = 0;
                                            ch_trim_guard.release();
                                            ch_drift_guard.release();
                                            slice_guard.release();
                                            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                            return;
                                        }
                                        chain_drift_refused = true;
                                    } else {
                                        slice_exec.fence("ngb_slice_chain_drift_fail");
                                        host_walk_shadow_mark_dirty_epoch();
                                        gizmo_note_device_geometry_write();
                                        nlr_mode_b_sym_step_cache_invalidate();
                                        DomainExtentOutgrownLocal = 1;
                                        pending.discard_after_fence(true);
                                        if(gnl->offsets) {for(int aa = 0; aa <= num_active; ++aa) {gnl->offsets[aa] = 0;}}
                                        gnl->total_pairs = 0;
                                        ch_trim_guard.release();
                                        ch_drift_guard.release();
                                        slice_guard.release();
                                        cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                        return;
                                    }
                                }

                                if(chain_drift_refused) {
                                    if constexpr (!slice_pin_dev_ok) {
                                        Kokkos::deep_copy(slice_exec,
                                            Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_slice_meta_pin, 2),
                                            Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_slice_meta, 2));
                                    }
                                    if(pending.has_pending()) {pending.stage_readbacks(slice_exec);}
                                    OTH_CONTROL_SITE(NglBuildFence);
                                    slice_exec.fence("ngb_slice_chain_drift_refused");
                                    const int ngb_err = gizmo_gpu_check_last_error("ngb_slice_chain_refused", num_active, 0);
                                    ch_trim_guard.release();
                                    ch_drift_guard.release();
                                    if(ngb_err != 0) {
                                        pending.discard_after_fence(true);
                                        slice_guard.release();
                                        ngl_leave_csr_empty(gnl, num_active);
                                        cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                        return;
                                    }
                                    if(drain_pending_or_stop()) {return;}
                                    if(h_slice_meta_pin[0] == 1) {
                                        gnl->total_pairs = gnl->offsets[num_active];
                                        slice_guard.release();
                                        slice_done = true; /* untrimmed intact CSR handed to standalone drift/trim */
                                    } else {
                                        if(finish_slice_realloc_and_fill(h_slice_meta_pin[1] == 0)) {
                                            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                            return;
                                        }
                                    }
                                } else {
                                    int64_t *const d_kept = pool.trim_kept;
                                    unsigned char *const d_keep_mask = (pool.trim_keep && pool.trim_keep_cap >= (size_t)chain_pcap)
                                        ? pool.trim_keep : nullptr;
                                    int *const new_ngb = pool.trim_spare;
                                    const int64_t spare_cap = pool.trim_spare_cap;
                                    const struct particle_data *const P_dev = P_shared;
                                    int64_t *const old_off = gnl->offsets;
                                    const int *const old_ngb = gnl->neighbors;
                                    const double *const radii_t = d_radii;
                                    const double *const src_pos_t = d_source_pos;
                                    const int *const d_act_t = gnl->d_active;
                                    const double rfac_t = search_radius_factor;
                                    const int smode_t = search_mode;
                                    const int tbm_t = type_bitmask;
                                    const mode_b_radius_policy_t pol_t = radius_policy;
                                    const double jscale_t = j_kernel_radius_scale;
                                    const int first_ex = walk_ghosts ? ghost_base : num_total;
                                    const int na_t = num_active;
                                    const int lanes_t = vlen;
                                    const int rows_t = (lanes_t > 1) ? ((128 / lanes_t > 1) ? 128 / lanes_t : 1) : 1;
                                    const int league_t = (num_active + rows_t - 1) / rows_t;
                                    const int *const d_cnt_in = chain_drift_launched ? pool.drift_cnt : nullptr;
                                    int *const d_cnt_pin_out = chain_drift_launched ? pool.drift_cnt_pin : nullptr;

                                    Kokkos::parallel_for("ngb_slice_trim_count", Kokkos::TeamPolicy<>(slice_exec, league_t, rows_t, lanes_t),
                                        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                            const int aa = team.league_rank() * team.team_size() + team.team_rank();
                                            if(aa >= na_t) {return;}
                                            const int64_t np = old_off[na_t];
                                            if(d_slice_meta[0] == 0 || np <= 0 || np > chain_pcap) {
                                                Kokkos::single(Kokkos::PerThread(team), [&]() {d_kept[aa] = 0;});
                                                return;
                                            }
                                            const int64_t lo = old_off[aa];
                                            const int len = (int)(old_off[aa + 1] - lo);
                                            const double R = radii_t[aa] * rfac_t;
                                            const double qx = src_pos_t[aa*3+0], qy = src_pos_t[aa*3+1], qz = src_pos_t[aa*3+2];
                                            int kept_cnt = 0;
                                            Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(team, len),
                                                [&](const int s, int &l_cnt) {
                                                    const int j = old_ngb[lo + s];
                                                    int ok = 1;
                                                    if(j < first_ex) {
                                                        const struct particle_data &pj = P_dev[j];
                                                        if(!((1 << pj.Type) & tbm_t)) {
                                                            ok = 0;
                                                        } else {
                                                            const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                                             : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                                            ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                                              qy - (double)pj.Pos[1],
                                                                                              qz - (double)pj.Pos[2],
                                                                                              R, h_j, smode_t) ? 1 : 0;
                                                        }
                                                    }
                                                    if(d_keep_mask) {d_keep_mask[lo + s] = (unsigned char)ok;}
                                                    l_cnt += ok;
                                                }, kept_cnt);
                                            Kokkos::single(Kokkos::PerThread(team), [&]() {d_kept[aa] = (int64_t)kept_cnt;});
                                        });

                                    int64_t *const trim_off_pin_v = pool.trim_off_pin;
                                    Kokkos::TeamPolicy<> tspol(slice_exec, 1, kScanTeam, 1);
                                    tspol.set_scratch_size(0, Kokkos::PerTeam(NglScratchI64::shmem_size(kScanTeam)));
                                    Kokkos::parallel_for("ngb_slice_trim_scan_small", tspol,
                                        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                            const int tid = team.team_rank();
                                            const int tsize = team.team_size();
                                            NglScratchI64 s_blk(team.team_scratch(0), tsize);
                                            const int64_t np = old_off[na_t];
                                            const bool ok_run = (d_slice_meta[0] != 0) && (np > 0) && (np <= chain_pcap);
                                            const int chunk = (na_t + tsize - 1) / tsize;
                                            const int lo = (tid * chunk < na_t) ? (tid * chunk) : na_t;
                                            const int hi = (lo + chunk < na_t) ? (lo + chunk) : na_t;
                                            int64_t my_sum = 0;
                                            if(ok_run) {
                                                for(int aa = lo; aa < hi; ++aa) {my_sum += d_kept[aa];}
                                            }
                                            s_blk(tid) = my_sum;
                                            team.team_barrier();
                                            int64_t grand = 0;
                                            Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, tsize),
                                                [&](const int i, int64_t &upd, const bool final) {
                                                    const int64_t v = s_blk(i);
                                                    if(final) {s_blk(i) = upd;}
                                                    upd += v;
                                                }, grand);
                                            team.team_barrier();
                                            int64_t cur = ok_run ? s_blk(tid) : 0;
                                            for(int aa = lo; aa < hi; ++aa) {
                                                const int64_t c = ok_run ? d_kept[aa] : 0;
                                                d_kept[aa] = cur;
                                                if constexpr (slice_pin_dev_ok) {trim_off_pin_v[aa] = cur;}
                                                cur += c;
                                            }
                                            if(tid == 0) {
                                                const int64_t tot = ok_run ? grand : 0;
                                                d_kept[na_t] = tot;
                                                if constexpr (slice_pin_dev_ok) {
                                                    trim_off_pin_v[na_t] = tot;
                                                    if(d_cnt_in && d_cnt_pin_out) {
                                                        d_cnt_pin_out[0] = d_cnt_in[0];
                                                        d_cnt_pin_out[1] = d_cnt_in[1];
                                                    }
                                                }
                                            }
                                        });

                                    Kokkos::parallel_for("ngb_slice_trim_compact", Kokkos::TeamPolicy<>(slice_exec, league_t, rows_t, lanes_t),
                                        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                            const int aa = team.league_rank() * team.team_size() + team.team_rank();
                                            if(aa >= na_t) {return;}
                                            const int64_t np = old_off[na_t];
                                            const int64_t nt_val = d_kept[na_t];
                                            if(d_slice_meta[0] == 0 || np <= 0 || np > chain_pcap
                                               || nt_val <= 0 || nt_val >= np || nt_val > spare_cap) {return;}
                                            const int64_t lo = old_off[aa];
                                            const int len = (int)(old_off[aa + 1] - lo);
                                            const int64_t dst = d_kept[aa];
                                            const double R = radii_t[aa] * rfac_t;
                                            const double qx = src_pos_t[aa*3+0], qy = src_pos_t[aa*3+1], qz = src_pos_t[aa*3+2];
                                            (void)ngl_vector_ballot_compact(team, len, lanes_t, 0,
                                                [&](const int s) {
                                                    const int j = old_ngb[lo + s];
                                                    int ok = 1;
                                                    if(d_keep_mask) {
                                                        ok = d_keep_mask[lo + s] ? 1 : 0;
                                                    } else if(j < first_ex) {
                                                        const struct particle_data &pj = P_dev[j];
                                                        if(!((1 << pj.Type) & tbm_t)) {
                                                            ok = 0;
                                                        } else {
                                                            const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                                             : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                                            ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                                              qy - (double)pj.Pos[1],
                                                                                              qz - (double)pj.Pos[2],
                                                                                              R, h_j, smode_t) ? 1 : 0;
                                                        }
                                                    }
                                                    return ok ? j : -1;
                                                },
                                                [&](const int j, const int pos) {
                                                    new_ngb[dst + (int64_t)pos] = j;
                                                });
                                        });
                                    (void)d_act_t;

                                    if constexpr (!slice_pin_dev_ok) {
                                        Kokkos::deep_copy(slice_exec,
                                            Kokkos::View<int64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                                pool.trim_off_pin, na_p1),
                                            Kokkos::View<const int64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                                d_kept, na_p1));
                                        Kokkos::deep_copy(slice_exec,
                                            Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                                h_slice_meta_pin, 2),
                                            Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                                d_slice_meta, 2));
                                        if(chain_drift_launched) {
                                            Kokkos::deep_copy(slice_exec,
                                                Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                                    pool.drift_cnt_pin, 2),
                                                Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                                    pool.drift_cnt, 2));
                                        }
                                    }
                                    if(pending.has_pending()) {pending.stage_readbacks(slice_exec);}
                                    OTH_CONTROL_SITE(NglBuildFence);
                                    slice_exec.fence("ngb_slice_chain_done");

                                    const int ngb_err = gizmo_gpu_check_last_error("ngb_slice_chain", num_active, 0);
                                    const int drf_err = chain_drift_launched
                                        ? gpu_drift_check_device_error("ngb_slice_chain_drift", num_active) : 0;
                                    if(ngb_err != 0 || drf_err != 0) {
                                        if(chain_drift_launched) {
                                            host_walk_shadow_mark_dirty_epoch();
                                            gizmo_note_device_geometry_write();
                                            nlr_mode_b_sym_step_cache_invalidate();
                                            DomainExtentOutgrownLocal = 1;
                                        }
                                        pending.discard_after_fence(true);
                                        if(gizmo_controlled_stop_local_reason() == NULL) {
                                            gizmo_request_controlled_stop(90009001, "ngl_build_impl: sliced GPU chain failed",
                                                                          __FILE__, __LINE__, __FUNCTION__);
                                        }
                                        if(gnl->offsets) {for(int aa = 0; aa <= num_active; ++aa) {gnl->offsets[aa] = 0;}}
                                        gnl->total_pairs = 0;
                                        ch_trim_guard.release();
                                        ch_drift_guard.release();
                                        slice_guard.release();
                                        cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                        return;
                                    }
                                    if(chain_drift_launched) {
                                        if(pool.drift_cnt_pin[0] > 0) {
                                            host_walk_shadow_mark_dirty_epoch();
                                            gizmo_note_device_geometry_write();
                                            nlr_mode_b_sym_step_cache_invalidate();
                                        }
                                        if(pool.drift_cnt_pin[1]) {DomainExtentOutgrownLocal = 1;}
                                    }
                                    ch_drift_guard.release();
                                    if(pending.has_pending()) {
                                        const int drc = pending.drain_and_verify(slice_exec, /*already_fenced=*/true);
                                        if(drc != 0) {
                                            ch_trim_guard.release();
                                            slice_guard.release();
                                            if(drc == 2) {
                                                ngl_stop_empty(gnl, num_active, 7743, __LINE__,
                                                    "gpu_ngb_list_build (caller '%s'): %ld of %d queries named by "
                                                    "particle index are not at the time of the search, so they have no position the rest of the step "
                                                    "agrees on; neighbour list left empty", caller_label ? caller_label : "?",
                                                    pending.queries_bad_out, num_active);
                                            } else {
                                                ngl_leave_csr_empty(gnl, num_active);
                                            }
                                            return;
                                        }
                                    }
                                    if(h_slice_meta_pin[0] == 1) {
                                        const int64_t raw_total = old_off[num_active];
                                        const int64_t new_total = pool.trim_off_pin[num_active];
                                        if(raw_total == 0) {
                                            gnl->total_pairs = 0;
                                            ch_trim_guard.release();
                                            slice_guard.release();
                                            slice_done = true;
                                            chain_completed = true;
                                        } else if(raw_total > 0 && raw_total <= chain_pcap && new_total >= 0 && new_total <= raw_total) {
                                            if(new_total == raw_total) {
                                                gnl->total_pairs = raw_total;
                                            } else if(new_total == 0) {
                                                for(int aa = 0; aa <= num_active; ++aa) {old_off[aa] = 0;}
                                                gnl->total_pairs = 0;
                                            } else {
                                                memcpy(old_off, pool.trim_off_pin, na_p1 * sizeof(int64_t));
                                                std::swap(pool.trim_spare, gnl->neighbors);
                                                std::swap(pool.trim_spare_cap, gnl->pair_capacity);
                                                if(pool.trim_spare_cap > kSliceChainCapPairs) {
                                                    gizmo_gpu_free_device_unfenced(pool.trim_spare);
                                                    pool.trim_spare = nullptr;
                                                    pool.trim_spare_cap = 0;
                                                }
                                                gnl->total_pairs = new_total;
                                            }
                                            ch_trim_guard.release();
                                            slice_guard.release();
                                            slice_done = true;
                                            chain_completed = true;
                                        } else {
                                            /* Defensive: untrimmed CSR is intact in gnl->neighbors; let standalone trim run. */
                                            gnl->total_pairs = raw_total;
                                            ch_trim_guard.release();
                                            slice_guard.release();
                                            slice_done = true;
                                        }
                                    } else {
                                        ch_trim_guard.release();
                                        if(finish_slice_realloc_and_fill(h_slice_meta_pin[1] == 0)) {
                                            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                            return;
                                        }
                                    }
                                }
                            } else {
                                /* Path B: non-chained single-pass sliced walk (inline_exact_trim, exact-frame, non-recycled, or host-coherent). */
                                if constexpr (!slice_pin_dev_ok) {
                                    Kokkos::deep_copy(slice_exec,
                                        Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                            h_slice_meta_pin, 2),
                                        Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                            d_slice_meta, 2));
                                }
                                if(pending.has_pending()) {pending.stage_readbacks(slice_exec);}
                                OTH_CONTROL_SITE(NglBuildFence);
                                slice_exec.fence("ngb_slice_single_done");
                                if(gizmo_gpu_check_last_error("ngb_slice_single_pass", num_active) != 0) {
                                    pending.discard_after_fence(true);
                                    slice_guard.release();
                                    ngl_leave_csr_empty(gnl, num_active);
                                    cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                    return;
                                }
                                if(drain_pending_or_stop()) {return;}
                                if(h_slice_meta_pin[0] == 1) {
                                    gnl->total_pairs = gnl->offsets[num_active];
                                    slice_guard.release();
                                    slice_done = true;
                                    /* Never skip standalone drift/trim unless both are satisfied (exact-frame or inline_exact_trim). */
                                    if(inline_exact_trim || (!need_drift_sl && !need_trim_sl)) {chain_completed = true;}
                                } else {
                                    const bool can_copy_cand = (h_slice_meta_pin[1] == 0);
                                    if(finish_slice_realloc_and_fill(can_copy_cand)) {
                                        cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                        return;
                                    }
                                    if(slice_done && can_copy_cand && inline_exact_trim) {
                                        chain_completed = true;
                                    }
                                }
                            }
                        } catch(...) {
                            try { Kokkos::fence("ngb_slice_chain_recover"); }
                            catch(...) {
                                gizmo_fatal_hard_exit_reviewed(90009003,
                                    "ngl_build_impl: sliced GPU build recovery fence failed",
                                    __FILE__, __LINE__, __FUNCTION__);
                            }
                            if(chain_drift_launched || chain_drift_attempted) {
                                host_walk_shadow_mark_dirty_epoch();
                                gizmo_note_device_geometry_write();
                                nlr_mode_b_sym_step_cache_invalidate();
                                DomainExtentOutgrownLocal = 1;
                            }
                            pending.discard_after_fence(true);
                            if(gizmo_controlled_stop_local_reason() == NULL) {
                                gizmo_request_controlled_stop(90009001, "ngl_build_impl: sliced GPU build threw",
                                                              __FILE__, __LINE__, __FUNCTION__);
                            }
                            if(gnl->offsets) {for(int aa = 0; aa <= num_active; ++aa) {gnl->offsets[aa] = 0;}}
                            gnl->total_pairs = 0;
                            ch_trim_guard.release();
                            ch_drift_guard.release();
                            slice_guard.release();
                            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                            return;
                        }
                    } else {
                        /* Fallback when 4 MiB candidate buffer was declined by HBM budget: original 2-pass count/fill. */
                        Kokkos::TeamPolicy<> cpol(slice_exec, total_slices, 1, vlen);
                        cpol.set_scratch_size(0, Kokkos::PerThread(per_row_sh));
                        Kokkos::parallel_for("ngb_slice_count", cpol, slice_count_fn);
                        if(gizmo_gpu_check_launch_error("ngb_slice_count", num_active) != 0) {
                            slice_exec.fence("ngb_slice_count_launch_err");
                            pending.discard_after_fence(true);
                            slice_guard.release();
                            ngl_leave_csr_empty(gnl, num_active);
                            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                            return;
                        }

                        launch_slice_scan("ngb_slice_scan", /*write_meta=*/false, 0, nullptr);

                        if(pending.has_pending()) {pending.stage_readbacks(slice_exec);}
                        OTH_CONTROL_SITE(NglBuildFence);
                        slice_exec.fence("ngb_slice_counts");
                        if(gizmo_gpu_check_last_error("ngb_slice_count", num_active) != 0) {
                            pending.discard_after_fence(true);
                            slice_guard.release();
                            ngl_leave_csr_empty(gnl, num_active);
                            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                            return;
                        }
                        if(drain_pending_or_stop()) {return;}
                        if(finish_slice_realloc_and_fill(false)) {
                            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                            return;
                        }
                    }
                } else {
                    slice_guard.release();
                }
            }
        }
    }
    if(!slice_done) {
    /* size_t cast required: int * int overflows for num_active > ~4.19M (e.g. fire_m11i
     * gas-per-rank), wrapping to negative int → ~UINT64_MAX after promotion to size_t. */
    int *d_scratch = nullptr;
    int *d_counts = nullptr;
    if(ngl_scratch_pool_ensure_scratch(na_safe, scratch_stride, &d_scratch, &d_counts)) {scratch_lease.borrow();}
    else {
        d_scratch = (int *)ngl_alloc_device(scratch_bytes, "ngl_pairs_scratch");
        d_counts = (int *)ngl_alloc_device(counts_bytes, "ngl_pairs_counts");
    }
    scratch_lease.first = d_scratch;
    scratch_lease.second = d_counts;
    if(!d_scratch || !d_counts) {
        if(canonical_query_rows) {Kokkos::fence("ngl_scratch_failure");}
        ngl_build_leave_empty(gnl, num_active, nullptr, nullptr, nullptr, nullptr,
                              "the neighbour-build scratch buffers", scratch_bytes + counts_bytes);
        return;
    }
    /* Scan and compact into the resident arena before publishing the host
     * count. A capacity miss leaves the counts and scratch for the exact retry.
     * Drift/trim, when needed, sees the same published rows. */
    const bool speculate = recycle_csr && max_pairs < 0 && gnl->neighbors;
    /* Inline exact trim for N > 256 (ngb_fused_rows* / ngb_fused) on discrete HBM when
     * pool_current && !own_frame.exact: filters and compacts scratch[] in-place right after
     * the BVH walk, eliminating the 5-kernel used_chain trim pipeline and trim_spare swap
     * on non-overflowing builds while falling back cleanly if any row overflows scratch_stride. */
#ifndef GHOST_WRITE_DETECTOR
    bool inline_exact_trim_rows =
        speculate && pool_current && !own_frame.exact && !callers_array && P_shared == P
        && gizmo_particle_storage_is_device_resident()
        && !gizmo_gpu_default_space_is_host()
        && !gizmo_gpu_memory_is_host_coherent()
        && !g_ngl_scratch_pool.closed;
#else
    bool inline_exact_trim_rows = false;
#endif
    if(inline_exact_trim_rows && !g_ngl_scratch_pool.ovf_cnt_pin) {
        g_ngl_scratch_pool.ovf_cnt_pin = (int *)gizmo_gpu_alloc_pinned_host(sizeof(int), "ngl_ovf_cnt_pin");
        if(!g_ngl_scratch_pool.ovf_cnt_pin) {inline_exact_trim_rows = false;}
    }

    /* Fused single pass: BVH walk + write neighbors into per-particle scratchpad */
    {
        int *scratch = d_scratch;
        int *counts = d_counts;
        int smode = search_mode;
        double sr_fac = search_radius_factor;
        double j_rad_scale = j_kernel_radius_scale;
        const double *radii = d_radii;
        const double *src_pos = d_source_pos;
        const struct SidxSegmentView own_walk = own_view, ghost_walk = ghost_view;
        const int *const status_chk = pending.status_pinned ? g_ngl_scratch_pool.ngl_status_d : nullptr;
        const int *const gmeta_chk  = pending.ghost_pending ? g_sidx_ghost_pool.d_small_meta : nullptr;
        const struct particle_data *const P_exact = P_shared;
        const int tbm_exact = type_bitmask;
        const mode_b_radius_policy_t pol_exact = radius_policy;
        const int first_ex_exact = walk_ghosts ? ghost_base : num_total;
        /* Lanes per query, and queries per team so that a team (one block) holds about 128 lanes. */
        const int lanes_per_query = ngl_walk_lanes_per_query(num_active);
        const int queries_per_team = (lanes_per_query > 1) ? ((128 / lanes_per_query > 1) ? 128 / lanes_per_query : 1) : 1;
        const int n_active_q = num_active;
        const size_t scratch_stride_q = na_safe;
        const bool use_lds_stack = (lanes_per_query >= 8 && !gizmo_gpu_default_space_is_host());
        using NglScratchI = Kokkos::View<int *, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        const size_t per_row_sh = NglScratchI::shmem_size(TILE_BVH_STACK_SIZE);
        const NglFusedRowsFn<false, false> fused_rows{
            n_active_q, scratch_stride, scratch_stride_q, lanes_per_query, smode, sr_fac, j_rad_scale,
            radii, src_pos, own_walk, ghost_walk, scratch, counts,
            status_chk, gmeta_chk, P_exact, tbm_exact, pol_exact, first_ex_exact};
        const NglFusedRowsFn<true, false> fused_rows_lds{
            n_active_q, scratch_stride, scratch_stride_q, lanes_per_query, smode, sr_fac, j_rad_scale,
            radii, src_pos, own_walk, ghost_walk, scratch, counts,
            status_chk, gmeta_chk, P_exact, tbm_exact, pol_exact, first_ex_exact};
        const NglFusedRowsFn<false, true> fused_rows_exact{
            n_active_q, scratch_stride, scratch_stride_q, lanes_per_query, smode, sr_fac, j_rad_scale,
            radii, src_pos, own_walk, ghost_walk, scratch, counts,
            status_chk, gmeta_chk, P_exact, tbm_exact, pol_exact, first_ex_exact};
        const NglFusedRowsFn<true, true> fused_rows_lds_exact{
            n_active_q, scratch_stride, scratch_stride_q, lanes_per_query, smode, sr_fac, j_rad_scale,
            radii, src_pos, own_walk, ghost_walk, scratch, counts,
            status_chk, gmeta_chk, P_exact, tbm_exact, pol_exact, first_ex_exact};
        int rows = queries_per_team;
        if(lanes_per_query > 1) {
            /* Indexed by log2(lanes_per_query) in [1..6]; use_lds_stack and per_row_sh depend
             * solely on lanes_per_query, so each slot maps to a single kernel+LDS shape. */
            static int s_ngb_fused_rows_max[7]       = {-1, -1, -1, -1, -1, -1, -1};
            static int s_ngb_fused_rows_exact_max[7] = {-1, -1, -1, -1, -1, -1, -1};
            int slot = 0;
            for(int w = lanes_per_query; w > 1 && slot < 6; w >>= 1) {++slot;}
            if(inline_exact_trim_rows) {
                int exact_rows_max = s_ngb_fused_rows_exact_max[slot];
                if(exact_rows_max < 0) {
                    exact_rows_max = use_lds_stack
                        ? gizmo_gpu_team_size_max_rows(fused_rows_lds_exact, lanes_per_query, per_row_sh)
                        : gizmo_gpu_team_size_max_rows(fused_rows_exact, lanes_per_query, 0);
                    s_ngb_fused_rows_exact_max[slot] = (exact_rows_max > 0) ? exact_rows_max : 0;
                }
                if(exact_rows_max >= 1) {
                    if(rows > exact_rows_max) {rows = exact_rows_max;}
                } else {
                    inline_exact_trim_rows = false;
                }
            }
            if(!inline_exact_trim_rows) {
                int rows_max = s_ngb_fused_rows_max[slot];
                if(rows_max < 0) {
                    rows_max = use_lds_stack
                        ? gizmo_gpu_team_size_max_rows(fused_rows_lds, lanes_per_query, per_row_sh)
                        : gizmo_gpu_team_size_max_rows(fused_rows, lanes_per_query, 0);
                    if(rows_max > 0) {s_ngb_fused_rows_max[slot] = rows_max;}
                }
                if(rows > rows_max) {rows = rows_max;}
            }
        }
        int fused_launch_err = 0;
        if(lanes_per_query > 1 && rows >= 1) {
            const int league = (num_active + rows - 1) / rows;
            if(use_lds_stack) {
                Kokkos::TeamPolicy<> fpol(league, rows, lanes_per_query);
                fpol.set_scratch_size(0, Kokkos::PerThread(per_row_sh));
                if(inline_exact_trim_rows) {
                    Kokkos::parallel_for("ngb_fused_rows_lds_exact", fpol, fused_rows_lds_exact);
                } else {
                    Kokkos::parallel_for("ngb_fused_rows_lds", fpol, fused_rows_lds);
                }
            } else {
                if(inline_exact_trim_rows) {
                    Kokkos::parallel_for("ngb_fused_rows_exact", Kokkos::TeamPolicy<>(league, rows, lanes_per_query), fused_rows_exact);
                } else {
                    Kokkos::parallel_for("ngb_fused_rows", Kokkos::TeamPolicy<>(league, rows, lanes_per_query), fused_rows);
                }
            }
            fused_launch_err = (pending.has_pending() || recycle_csr)
                ? gizmo_gpu_check_launch_error("ngb_fused_rows", num_active)
                : gizmo_gpu_check_last_error("ngb_fused_rows", num_active);
        }
        else
        {
            if(inline_exact_trim_rows) {
                Kokkos::parallel_for("ngb_fused_exact", num_active, KOKKOS_LAMBDA(int aa) {
                    if((status_chk && (status_chk[0] || status_chk[1]))
                       || (gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))) {
                        counts[aa] = 0;
                        return;
                    }
                    const double h_i = radii[aa] * sr_fac;
                    const double pos_i[3] = {src_pos[aa*3+0], src_pos[aa*3+1], src_pos[aa*3+2]};
                    int cnt = sidx_search_segments(own_walk, ghost_walk, pos_i, h_i, j_rad_scale, smode,
                                                   &scratch[aa], scratch_stride, scratch_stride_q);
                    if(cnt > 0 && cnt <= scratch_stride) {
                        int kept = 0;
                        for(int k = 0; k < cnt; ++k) {
                            const int j = ngl_exact_keep(scratch[(size_t)k * scratch_stride_q + (size_t)aa],
                                                         first_ex_exact, P_exact, tbm_exact,
                                                         pos_i, h_i, j_rad_scale, smode, pol_exact);
                            if(j >= 0) {
                                if(kept != k) {scratch[(size_t)kept * scratch_stride_q + (size_t)aa] = j;}
                                ++kept;
                            }
                        }
                        cnt = kept;
                    }
                    counts[aa] = cnt;
                });
            } else {
                Kokkos::parallel_for("ngb_fused", num_active, KOKKOS_LAMBDA(int aa) {
                    double h_i = radii[aa] * sr_fac;
                    double pos_i[3] = {src_pos[aa*3+0], src_pos[aa*3+1], src_pos[aa*3+2]};
                    int cnt = sidx_search_segments(own_walk, ghost_walk, pos_i, h_i, j_rad_scale, smode,
                                                   &scratch[aa], scratch_stride, scratch_stride_q);
                    counts[aa] = cnt;
                });
            }
            fused_launch_err = (pending.has_pending() || recycle_csr)
                ? gizmo_gpu_check_launch_error("ngb_fused", num_active)
                : gizmo_gpu_check_last_error("ngb_fused", num_active);
        }
        if(fused_launch_err != 0) {
            Kokkos::DefaultExecutionSpace().fence("ngb_fused_launch_err");
            pending.discard_after_fence(true);
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009001, "ngl_build_impl: fused neighbor walk launch failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            ngl_leave_csr_empty(gnl, num_active);
            cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
            return;
        }

    }

    const Kokkos::DefaultExecutionSpace exec;
    const auto queue_compact = [&] {
        return device_ids && recycle_csr && cached_idx && pool_current && own_frame.exact
            && scratch_lease.borrowed && query_lease.borrowed && !pending.has_pending();
    };
    int64_t total_ll = 0;
    int *counts = d_counts;
    int64_t *offsets = gnl->offsets;
    const int n_rows = num_active;
    const auto scan = KOKKOS_LAMBDA(int aa, int64_t &update, const bool final) {
        if(final) {offsets[aa] = update;}
        update += (int64_t)counts[aa];
        if(final && aa == n_rows - 1) {offsets[n_rows] = update;}
    };
    const Kokkos::RangePolicy<> rows(exec, 0, num_active);

    /* Single-fence speculative end-to-end chain for recycled-CSR non-fulldrift steps:
     * chains offsets_scan -> compact -> collect_behind -> drift -> trim_count -> async trim_scan -> trim_compact
     * behind ONE end-of-build fence (ngb_build_chain_done). Any rare pair_capacity overflow causes every
     * downstream chained kernel to exit as a verified no-op and replays cleanly into the resize path below. */
    const bool need_drift_ch = !pool_current;
    const bool need_trim_ch  = !own_frame.exact;
    bool used_chain = false;
#ifndef GHOST_WRITE_DETECTOR
    constexpr int64_t kChainCapPairs = (32LL * 1024 * 1024) / (int64_t)sizeof(int);
    if(speculate && need_trim_ch && !inline_exact_trim_rows && !callers_array && P_shared == P
       && gizmo_particle_storage_is_device_resident()
       && !gizmo_gpu_default_space_is_host()
       && !gizmo_gpu_memory_is_host_coherent()
       && (!need_drift_ch || All.GPUDriftOffloadMinCount != INT_MAX)
       && !g_ngl_scratch_pool.closed && !g_ngl_scratch_pool.drift_in_use && !g_ngl_scratch_pool.trim_in_use
       && gnl->pair_capacity >= 64
       && (gnl->pair_capacity <= kChainCapPairs || num_active <= 131072)) {
        auto &pool = g_ngl_scratch_pool;
        const size_t na_p1 = (size_t)num_active + 1u;
        const int64_t pcap = std::min(gnl->pair_capacity, kChainCapPairs);
        const bool drift_tags_warm = !need_drift_ch || (num_total > 0
            && pool.drift_seen && pool.drift_seen_cap >= (size_t)num_total
            && pool.drift_behind && pool.drift_behind_cap >= (size_t)num_total
            && pool.drift_cnt && pool.drift_seen_gen != UINT_MAX);
        if(drift_tags_warm) {
            /* Complete advisory preflights BEFORE engaging pool guards or capturing pointers.
             * Recompute aggregate bytes after potential reclaim during gizmo_device_has_room. */
            auto calc_chain_add = [&]() -> size_t {
                size_t b = 0;
                if(!pool.trim_kept || pool.trim_kept_cap < na_p1) {b += ngl_alloc_rounded_bytes(na_p1 * sizeof(int64_t));}
                if(!pool.trim_spare || pool.trim_spare_cap < pcap) {b += ngl_alloc_rounded_bytes((size_t)pcap * sizeof(int));}
                return b;
            };
            auto calc_chain_keep_add = [&]() -> size_t {
                return (!pool.trim_keep || pool.trim_keep_cap < (size_t)pcap)
                    ? ngl_alloc_rounded_bytes((size_t)pcap * sizeof(unsigned char)) : 0u;
            };
            size_t add_b = calc_chain_add();
            bool preflight_ok = (add_b == 0) || (gizmo_device_has_room(add_b, 0.25) != 0);
            if(preflight_ok && add_b > 0) {
                const size_t post_b = calc_chain_add();
                if(post_b > add_b) {preflight_ok = (gizmo_device_has_room(post_b, 0.25) != 0);}
            }
            const size_t keep_add_b = preflight_ok ? calc_chain_keep_add() : 0u;
            const bool want_chain_keep = preflight_ok && keep_add_b > 0
                && ngl_optional_device_fits_no_trim(calc_chain_add() + keep_add_b, 0.25);
            /* Re-verify warm drift tags after potential reclaim during preflight. */
            const bool drift_still_warm = !need_drift_ch || (num_total > 0
                && pool.drift_seen && pool.drift_seen_cap >= (size_t)num_total
                && pool.drift_behind && pool.drift_behind_cap >= (size_t)num_total
                && pool.drift_cnt && pool.drift_seen_gen != UINT_MAX);
            if(preflight_ok && drift_still_warm) {
                NglPoolBorrowGuard ch_drift_guard(pool.drift_in_use);
                NglPoolBorrowGuard ch_trim_guard(pool.trim_in_use);
                if(need_drift_ch) {ch_drift_guard.engage();}
                ch_trim_guard.engage();
                bool bufs_ok = true;
                if(need_drift_ch && !pool.drift_cnt_pin) {
                    pool.drift_cnt_pin = (int *)gizmo_gpu_alloc_pinned_host(2u * sizeof(int), "ngl_drift_cnt_pin");
                    if(!pool.drift_cnt_pin) {bufs_ok = false;}
                }
                if(bufs_ok && (!pool.trim_kept || pool.trim_kept_cap < na_p1)) {
                    NglScopedDevFree nk_g;
                    nk_g.ptr = gizmo_gpu_alloc_device(na_p1 * sizeof(int64_t), "ngl_trim_kept");
                    if(nk_g.ptr) {
                        if(pool.trim_kept) {exec.fence("ngl_trim_kept_grow"); gizmo_gpu_free_device_unfenced(pool.trim_kept);}
                        pool.trim_kept = (int64_t *)nk_g.release();
                        pool.trim_kept_cap = na_p1;
                    } else {bufs_ok = false;}
                }
                if(bufs_ok && (!pool.trim_off_pin || pool.trim_off_pin_cap < na_p1)) {
                    const size_t next_p = std::max(na_p1, pool.trim_kept_cap);
                    int64_t *np = (int64_t *)gizmo_gpu_alloc_pinned_host(next_p * sizeof(int64_t), "ngl_trim_off_pin");
                    if(np) {
                        if(pool.trim_off_pin) {exec.fence("ngl_trim_off_pin_grow"); gizmo_gpu_free_pinned_host(pool.trim_off_pin);}
                        pool.trim_off_pin = np;
                        pool.trim_off_pin_cap = next_p;
                    } else {bufs_ok = false;}
                }
                if(bufs_ok && (!pool.trim_spare || pool.trim_spare_cap < pcap)) {
                    NglScopedDevFree ns_sp;
                    ns_sp.ptr = gizmo_gpu_alloc_device((size_t)pcap * sizeof(int), "ngl_trim_spare");
                    if(ns_sp.ptr) {
                        if(pool.trim_spare) {exec.fence("ngl_trim_spare_grow"); gizmo_gpu_free_device_unfenced(pool.trim_spare);}
                        pool.trim_spare = (int *)ns_sp.release();
                        pool.trim_spare_cap = pcap;
                    } else {bufs_ok = false;}
                }
                /* Optional 1 B/pair trim_keep mask: avoids re-reading P_dev[j] in ngb_trim_compact.
                 * Fail-soft to nullptr if HBM is tight or allocation declines. */
                if(bufs_ok && want_chain_keep && (!pool.trim_keep || pool.trim_keep_cap < (size_t)pcap)) {
                    NglScopedDevFree nm_g;
                    nm_g.ptr = gizmo_gpu_alloc_device((size_t)pcap * sizeof(unsigned char), "ngl_trim_keep");
                    if(nm_g.ptr) {
                        if(pool.trim_keep) {exec.fence("ngl_trim_keep_grow"); gizmo_gpu_free_device_unfenced(pool.trim_keep);}
                        pool.trim_keep = (unsigned char *)nm_g.release();
                        pool.trim_keep_cap = (size_t)pcap;
                    }
                }
                if(bufs_ok) {
                    /* Pre-warm overflow pool ahead of ngb_offsets_scan so growth never fences mid-chain. */
                    if(!gizmo_gpu_default_space_is_host()) {
                        (void)ngl_scratch_pool_ensure_ovf(exec, na_safe, nullptr, nullptr, /*allow_alloc=*/true);
                    }
                    used_chain = true;
                    bool chain_drift_launched = false;
                    bool chain_drift_attempted = false;
                    bool chain_drift_refused = false;
                    try {
                        int *const d_cnt_clr = need_drift_ch ? pool.drift_cnt : nullptr;
                        Kokkos::parallel_scan("ngb_offsets_scan", rows,
                            KOKKOS_LAMBDA(int aa, int64_t &update, const bool final) {
                                if(final) {
                                    offsets[aa] = update;
                                    if(aa == 0 && d_cnt_clr) {d_cnt_clr[0] = 0; d_cnt_clr[1] = 0;}
                                }
                                update += (int64_t)counts[aa];
                                if(final && aa == n_rows - 1) {offsets[n_rows] = update;}
                            });
                        const int *const status_chk = pending.status_pinned ? pool.ngl_status_d : nullptr;
                        const int *const gmeta_chk  = pending.ghost_pending ? g_sidx_ghost_pool.d_small_meta : nullptr;
                        const struct particle_data *const P_dev = P_shared;
                        int64_t *const old_off = gnl->offsets;
                        const int *const old_ngb = gnl->neighbors;
                        const int lanes_t = ngl_walk_lanes_per_query(num_active);
                        const int rows_t = (lanes_t > 1) ? ((128 / lanes_t > 1) ? 128 / lanes_t : 1) : 1;
                        const int na_t = num_active;

                        NglBehindCollectArgs behind_args{};
                        if(need_drift_ch) {
                            behind_args.active         = true;
                            behind_args.d_seen         = pool.drift_seen;
                            behind_args.d_behind       = pool.drift_behind;
                            behind_args.d_cnt          = pool.drift_cnt;
                            behind_args.gen            = ++pool.drift_seen_gen;
                            behind_args.P_dev          = P_dev;
                            behind_args.ghosts_current = ghosts_current;
                            behind_args.ghost_base     = ghost_base;
                            behind_args.num_total      = num_total;
                            behind_args.t_now          = t_now;
                            behind_args.status_chk     = status_chk;
                            behind_args.gmeta_chk      = gmeta_chk;
                            behind_args.cap            = pcap;
                        }
                        ngl_compact_rows(exec, num_active, scratch_stride, d_scratch, d_counts, gnl->offsets,
                                         gnl->neighbors, gnl->pair_capacity, search_mode, search_radius_factor,
                                         j_kernel_radius_scale, d_radii, d_source_pos, own_view, ghost_view,
                                         nullptr, nullptr, MODE_B_RADIUS_DEFAULT, false, /*allow_ovf_alloc=*/false,
                                         nullptr, behind_args);

                        if(need_drift_ch) {
                            const int drift_hint = (int)std::max<int64_t>(256, std::min<int64_t>(65536, (int64_t)num_active * 128));
                            chain_drift_attempted = true;
                            const int rc_ch = drift_particles_device_unique_async(
                                pool.drift_behind, num_total, t_now, pool.drift_cnt + 1, /*mark_dirty_spatial=*/true,
                                /*count_dev=*/pool.drift_cnt, /*defer_shadow_dirty=*/true, /*launch_hint=*/drift_hint);
                            if(rc_ch == 0) {
                                g_ngl_drift_async_primed = true;
                                chain_drift_launched = true;
                            } else if(rc_ch < 0) {
                                chain_drift_attempted = false;
                                /* Prelaunch refusal: if a controlled stop was already requested, fail cleanly;
                                 * otherwise skip queued trim, drain intact compacted CSR & fall back cleanly. */
                                if(gizmo_controlled_stop_local_reason() != NULL) {
                                    exec.fence("ngb_chain_drift_stop");
                                    pending.discard_after_fence(true);
                                    if(gnl->offsets) {for(int aa = 0; aa <= num_active; ++aa) {gnl->offsets[aa] = 0;}}
                                    gnl->total_pairs = 0;
                                    ch_trim_guard.release();
                                    ch_drift_guard.release();
                                    scratch_lease.release();
                                    cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                    return;
                                }
                                chain_drift_refused = true;
                            } else {
                                /* Postlaunch failure: drain, apply conservative invalidations, discard pending state, leave CSR empty. */
                                exec.fence("ngb_chain_drift_fail");
                                host_walk_shadow_mark_dirty_epoch();
                                gizmo_note_device_geometry_write();
                                nlr_mode_b_sym_step_cache_invalidate();
                                DomainExtentOutgrownLocal = 1;
                                pending.discard_after_fence(true);
                                if(gnl->offsets) {for(int aa = 0; aa <= num_active; ++aa) {gnl->offsets[aa] = 0;}}
                                gnl->total_pairs = 0;
                                ch_trim_guard.release();
                                ch_drift_guard.release();
                                scratch_lease.release();
                                cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                return;
                            }
                        }

                        if(chain_drift_refused) {
                            pending.stage_readbacks(exec);
                            exec.fence("ngb_chain_drift_refused");
                            const int drc = pending.drain_and_verify(exec, /*already_fenced=*/true);
                            if(drc == 2) {
                                ngl_stop_empty(gnl, num_active, 7743, __LINE__,
                                    "gpu_ngb_list_build (caller '%s'): %ld of %d queries named by "
                                    "particle index are not at the time of the search, so they have no position the rest of the step "
                                    "agrees on; neighbour list left empty", caller_label ? caller_label : "?",
                                    pending.queries_bad_out, num_active);
                                return;
                            }
                            if(drc != 0) {ngl_leave_csr_empty(gnl, num_active); return;}
                            total_ll = offsets[num_active];
                            ch_trim_guard.release();
                            ch_drift_guard.release();
                        } else {
                            int64_t *const d_kept = pool.trim_kept;
                            unsigned char *const d_keep_mask = (pool.trim_keep && pool.trim_keep_cap >= (size_t)pcap)
                                ? pool.trim_keep : nullptr;
                            int *const new_ngb = pool.trim_spare;
                            const int64_t spare_cap = pool.trim_spare_cap;
                            const double *const radii_t = d_radii;
                            const double *const src_pos_t = d_source_pos;
                            const int *const d_act_t = gnl->d_active;
                            const double rfac_t = search_radius_factor;
                            const int smode_t = search_mode;
                            const int tbm_t = type_bitmask;
                            const mode_b_radius_policy_t pol_t = radius_policy;
                            const double jscale_t = j_kernel_radius_scale;
                            const int first_ex = walk_ghosts ? ghost_base : num_total;

                            if(lanes_t > 1) {
                                const int league_t = (num_active + rows_t - 1) / rows_t;
                                Kokkos::parallel_for("ngb_trim_count_team", Kokkos::TeamPolicy<>(exec, league_t, rows_t, lanes_t),
                                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                        const int aa = team.league_rank() * team.team_size() + team.team_rank();
                                        if(aa >= na_t) {return;}
                                        const int64_t np = old_off[na_t];
                                        const bool ok_run = !(status_chk && (status_chk[0] || status_chk[1]))
                                            && !(gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))
                                            && (np > 0 && np <= pcap);
                                        if(!ok_run) {
                                            Kokkos::single(Kokkos::PerThread(team), [&]() {d_kept[aa] = 0;});
                                            return;
                                        }
                                        const int64_t lo = old_off[aa];
                                        const int len = (int)(old_off[aa + 1] - lo);
                                        double R, qx, qy, qz;
                                        if(radii_t && src_pos_t) {
                                            R = radii_t[aa] * rfac_t;
                                            qx = src_pos_t[aa*3+0]; qy = src_pos_t[aa*3+1]; qz = src_pos_t[aa*3+2];
                                        } else {
                                            const int i = d_act_t[aa];
                                            R = (raw_query_kernel_radius ? (double)P_dev[i].KernelRadius : nlr_particle_symmetric_radius(P_dev[i], pol_t)) * rfac_t;
                                            qx = (double)P_dev[i].Pos[0]; qy = (double)P_dev[i].Pos[1]; qz = (double)P_dev[i].Pos[2];
                                        }
                                        int kept_cnt = 0;
                                        Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(team, len),
                                            [&](const int s, int &l_cnt) {
                                                const int j = old_ngb[lo + s];
                                                int ok = 1;
                                                if(j < first_ex) {
                                                    const struct particle_data &pj = P_dev[j];
                                                    if(!((1 << pj.Type) & tbm_t)) {
                                                        ok = 0;
                                                    } else {
                                                        const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                                         : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                                        ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                                          qy - (double)pj.Pos[1],
                                                                                          qz - (double)pj.Pos[2],
                                                                                          R, h_j, smode_t) ? 1 : 0;
                                                    }
                                                }
                                                if(d_keep_mask) {d_keep_mask[lo + s] = (unsigned char)ok;}
                                                l_cnt += ok;
                                            }, kept_cnt);
                                        Kokkos::single(Kokkos::PerThread(team), [&]() {d_kept[aa] = (int64_t)kept_cnt;});
                                    });
                            } else {
                                Kokkos::parallel_for("ngb_trim_count_gpu", Kokkos::RangePolicy<>(exec, 0, num_active),
                                    KOKKOS_LAMBDA(int aa) {
                                        const int64_t np = old_off[na_t];
                                        const bool ok_run = !(status_chk && (status_chk[0] || status_chk[1]))
                                            && !(gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))
                                            && (np > 0 && np <= pcap);
                                        if(!ok_run) {d_kept[aa] = 0; return;}
                                        const int64_t lo = old_off[aa];
                                        const int64_t hi = old_off[aa + 1];
                                        double R, qx, qy, qz;
                                        if(radii_t && src_pos_t) {
                                            R = radii_t[aa] * rfac_t;
                                            qx = src_pos_t[aa*3+0]; qy = src_pos_t[aa*3+1]; qz = src_pos_t[aa*3+2];
                                        } else {
                                            const int i = d_act_t[aa];
                                            R = (raw_query_kernel_radius ? (double)P_dev[i].KernelRadius : nlr_particle_symmetric_radius(P_dev[i], pol_t)) * rfac_t;
                                            qx = (double)P_dev[i].Pos[0]; qy = (double)P_dev[i].Pos[1]; qz = (double)P_dev[i].Pos[2];
                                        }
                                        int64_t kept_cnt = 0;
                                        for(int64_t n = lo; n < hi; ++n) {
                                            const int j = old_ngb[n];
                                            int ok = 1;
                                            if(j < first_ex) {
                                                const struct particle_data &pj = P_dev[j];
                                                if(!((1 << pj.Type) & tbm_t)) {
                                                    ok = 0;
                                                } else {
                                                    const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                                     : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                                    ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                                      qy - (double)pj.Pos[1],
                                                                                      qz - (double)pj.Pos[2],
                                                                                      R, h_j, smode_t) ? 1 : 0;
                                                }
                                            }
                                            if(d_keep_mask) {d_keep_mask[n] = (unsigned char)ok;}
                                            kept_cnt += ok;
                                        }
                                        d_kept[aa] = kept_cnt;
                                    });
                            }
                            /* Async scan: writes d_kept[0..na_t] (tail = new_total) without host scalar fence.
                             * On discrete GPUs with direct pinned access (when num_active > 0), also copy the
                             * 2-int drift_cnt scalar on the single terminal thread to save an 8-byte DMA launch. */
                            constexpr bool chain_pin_dev_ok =
                                Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
                            const bool chain_direct_pin = chain_pin_dev_ok && (num_active > 0);
                            const int *const d_cnt_in = (chain_drift_launched && chain_direct_pin) ? pool.drift_cnt : nullptr;
                            int *const d_cnt_pin_out = (chain_drift_launched && chain_direct_pin) ? pool.drift_cnt_pin : nullptr;
                            Kokkos::parallel_scan("ngb_trim_scan_async", Kokkos::RangePolicy<>(exec, 0, num_active),
                                KOKKOS_LAMBDA(int aa, int64_t &update, const bool final) {
                                    const int64_t np = old_off[na_t];
                                    const bool ok_run = !(status_chk && (status_chk[0] || status_chk[1]))
                                        && !(gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))
                                        && (np > 0 && np <= pcap);
                                    const int64_t v = ok_run ? d_kept[aa] : 0;
                                    if(final) {d_kept[aa] = ok_run ? update : 0;}
                                    update += v;
                                    if(final && aa == na_t - 1) {
                                        d_kept[na_t] = ok_run ? update : 0;
                                        if constexpr (chain_pin_dev_ok) {
                                            if(d_cnt_in && d_cnt_pin_out) {
                                                d_cnt_pin_out[0] = d_cnt_in[0];
                                                d_cnt_pin_out[1] = d_cnt_in[1];
                                            }
                                        }
                                    }
                                });
                            if(lanes_t > 1) {
                                const int league_t = (num_active + rows_t - 1) / rows_t;
                                Kokkos::parallel_for("ngb_trim_compact_team", Kokkos::TeamPolicy<>(exec, league_t, rows_t, lanes_t),
                                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                        const int aa = team.league_rank() * team.team_size() + team.team_rank();
                                        if(aa >= na_t) {return;}
                                        const int64_t np = old_off[na_t];
                                        const int64_t nt_val = d_kept[na_t];
                                        if((status_chk && (status_chk[0] || status_chk[1]))
                                           || (gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))
                                           || np <= 0 || np > pcap || nt_val <= 0 || nt_val >= np || nt_val > spare_cap) {return;}
                                        const int64_t lo = old_off[aa];
                                        const int len = (int)(old_off[aa + 1] - lo);
                                        const int64_t dst = d_kept[aa];
                                        double R = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
                                        if(!d_keep_mask) {
                                            if(radii_t && src_pos_t) {
                                                R = radii_t[aa] * rfac_t;
                                                qx = src_pos_t[aa*3+0]; qy = src_pos_t[aa*3+1]; qz = src_pos_t[aa*3+2];
                                            } else {
                                                const int i = d_act_t[aa];
                                                R = (raw_query_kernel_radius ? (double)P_dev[i].KernelRadius : nlr_particle_symmetric_radius(P_dev[i], pol_t)) * rfac_t;
                                                qx = (double)P_dev[i].Pos[0]; qy = (double)P_dev[i].Pos[1]; qz = (double)P_dev[i].Pos[2];
                                            }
                                        }
                                        (void)ngl_vector_ballot_compact(team, len, lanes_t, 0,
                                            [&](const int s) {
                                                const int j = old_ngb[lo + s];
                                                int ok = 1;
                                                if(d_keep_mask) {
                                                    ok = d_keep_mask[lo + s] ? 1 : 0;
                                                } else if(j < first_ex) {
                                                    const struct particle_data &pj = P_dev[j];
                                                    if(!((1 << pj.Type) & tbm_t)) {
                                                        ok = 0;
                                                    } else {
                                                        const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                                         : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                                        ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                                          qy - (double)pj.Pos[1],
                                                                                          qz - (double)pj.Pos[2],
                                                                                          R, h_j, smode_t) ? 1 : 0;
                                                    }
                                                }
                                                return ok ? j : -1;
                                            },
                                            [&](const int j, const int pos) {
                                                new_ngb[dst + (int64_t)pos] = j;
                                            });
                                    });
                            } else {
                                Kokkos::parallel_for("ngb_trim_compact_gpu", Kokkos::RangePolicy<>(exec, 0, num_active),
                                    KOKKOS_LAMBDA(int aa) {
                                        const int64_t np = old_off[na_t];
                                        const int64_t nt_val = d_kept[na_t];
                                        if((status_chk && (status_chk[0] || status_chk[1]))
                                           || (gmeta_chk && (gmeta_chk[0] || gmeta_chk[1]))
                                           || np <= 0 || np > pcap || nt_val <= 0 || nt_val >= np || nt_val > spare_cap) {return;}
                                        const int64_t lo = old_off[aa];
                                        const int64_t hi = old_off[aa + 1];
                                        int64_t w = d_kept[aa];
                                        double R = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
                                        if(!d_keep_mask) {
                                            if(radii_t && src_pos_t) {
                                                R = radii_t[aa] * rfac_t;
                                                qx = src_pos_t[aa*3+0]; qy = src_pos_t[aa*3+1]; qz = src_pos_t[aa*3+2];
                                            } else {
                                                const int i = d_act_t[aa];
                                                R = (raw_query_kernel_radius ? (double)P_dev[i].KernelRadius : nlr_particle_symmetric_radius(P_dev[i], pol_t)) * rfac_t;
                                                qx = (double)P_dev[i].Pos[0]; qy = (double)P_dev[i].Pos[1]; qz = (double)P_dev[i].Pos[2];
                                            }
                                        }
                                        for(int64_t n = lo; n < hi; ++n) {
                                            const int j = old_ngb[n];
                                            int ok = 1;
                                            if(d_keep_mask) {
                                                ok = d_keep_mask[n] ? 1 : 0;
                                            } else if(j < first_ex) {
                                                const struct particle_data &pj = P_dev[j];
                                                if(!((1 << pj.Type) & tbm_t)) {
                                                    ok = 0;
                                                } else {
                                                    const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                                     : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                                    ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                                      qy - (double)pj.Pos[1],
                                                                                      qz - (double)pj.Pos[2],
                                                                                      R, h_j, smode_t) ? 1 : 0;
                                                }
                                            }
                                            if(ok) {new_ngb[w++] = j;}
                                        }
                                    });
                            }
                            /* Stage ALL readbacks (trimmed offsets+tail, status, ghost meta, drift counts)
                             * ahead of ONE SINGLE end-of-build fence. */
                            Kokkos::deep_copy(exec,
                                Kokkos::View<int64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                    pool.trim_off_pin, na_p1),
                                Kokkos::View<const int64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                    d_kept, na_p1));
                            pending.stage_readbacks(exec);
                            if(chain_drift_launched && !chain_direct_pin) {
                                Kokkos::deep_copy(exec,
                                    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                        pool.drift_cnt_pin, 2),
                                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                        pool.drift_cnt, 2));
                            }
                            exec.fence("ngb_build_chain_done");

                            const int ngb_err = gizmo_gpu_check_last_error("ngb_build_chain", num_active, 0);
                            const int drf_err = chain_drift_launched
                                ? gpu_drift_check_device_error("ngb_build_chain_drift", num_active) : 0;
                            if(ngb_err != 0 || drf_err != 0) {
                                if(chain_drift_launched) {
                                    host_walk_shadow_mark_dirty_epoch();
                                    gizmo_note_device_geometry_write();
                                    nlr_mode_b_sym_step_cache_invalidate();
                                    DomainExtentOutgrownLocal = 1;
                                }
                                pending.discard_after_fence(true);
                                if(gizmo_controlled_stop_local_reason() == NULL) {
                                    gizmo_request_controlled_stop(90009001, "ngl_build_impl: chained GPU build failed",
                                                                  __FILE__, __LINE__, __FUNCTION__);
                                }
                                if(gnl->offsets) {for(int aa = 0; aa <= num_active; ++aa) {gnl->offsets[aa] = 0;}}
                                gnl->total_pairs = 0;
                                ch_trim_guard.release();
                                ch_drift_guard.release();
                                scratch_lease.release();
                                cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                                return;
                            }
                            if(chain_drift_launched) {
                                if(pool.drift_cnt_pin[0] > 0) {
                                    host_walk_shadow_mark_dirty_epoch();
                                    gizmo_note_device_geometry_write();
                                    nlr_mode_b_sym_step_cache_invalidate();
                                }
                                if(pool.drift_cnt_pin[1]) {DomainExtentOutgrownLocal = 1;}
                            }
                            const int drc = pending.drain_and_verify(exec, /*already_fenced=*/true);
                            if(drc == 2) {
                                ngl_stop_empty(gnl, num_active, 7743, __LINE__,
                                    "gpu_ngb_list_build (caller '%s'): %ld of %d queries named by "
                                    "particle index are not at the time of the search, so they have no position the rest of the step "
                                    "agrees on; neighbour list left empty", caller_label ? caller_label : "?",
                                    pending.queries_bad_out, num_active);
                                return;
                            }
                            if(drc != 0) {ngl_leave_csr_empty(gnl, num_active); return;}

                            total_ll = offsets[num_active];
                            if(total_ll >= 0 && total_ll <= pcap) {
                                const int64_t new_total = pool.trim_off_pin[num_active];
                                if(total_ll == 0) {
                                    gnl->total_pairs = 0;
                                    chain_completed = true;
                                } else if(new_total >= 0 && new_total <= total_ll) {
                                    if(new_total == total_ll) {
                                        /* 0-copy fast path: every pair survived exact trim */
                                        gnl->total_pairs = total_ll;
                                    } else if(new_total == 0) {
                                        for(int aa = 0; aa <= num_active; ++aa) {old_off[aa] = 0;}
                                        gnl->total_pairs = 0;
                                    } else {
                                        memcpy(old_off, pool.trim_off_pin, na_p1 * sizeof(int64_t));
                                        std::swap(pool.trim_spare, gnl->neighbors);
                                        std::swap(pool.trim_spare_cap, gnl->pair_capacity);
                                        if(pool.trim_spare_cap > kChainCapPairs) {
                                            /* Already fenced at ngb_build_chain_done: keep retained trim_spare <= 32 MiB. */
                                            gizmo_gpu_free_device_unfenced(pool.trim_spare);
                                            pool.trim_spare = nullptr;
                                            pool.trim_spare_cap = 0;
                                        }
                                        gnl->total_pairs = new_total;
                                    }
                                    chain_completed = true;
                                }
                            }
                            ch_trim_guard.release();
                            ch_drift_guard.release();
                        }
                    } catch(...) {
                        try { Kokkos::fence("ngb_chain_recover"); }
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "ngl_build_impl: chained build recovery fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        if(chain_drift_launched || chain_drift_attempted) {
                            host_walk_shadow_mark_dirty_epoch();
                            gizmo_note_device_geometry_write();
                            nlr_mode_b_sym_step_cache_invalidate();
                            DomainExtentOutgrownLocal = 1;
                        }
                        pending.discard_after_fence(true);
                        if(gizmo_controlled_stop_local_reason() == NULL) {
                            gizmo_request_controlled_stop(90009001, "ngl_build_impl: chained GPU build threw",
                                                          __FILE__, __LINE__, __FUNCTION__);
                        }
                        if(gnl->offsets) {for(int aa = 0; aa <= num_active; ++aa) {gnl->offsets[aa] = 0;}}
                        gnl->total_pairs = 0;
                        ch_trim_guard.release();
                        ch_drift_guard.release();
                        scratch_lease.release();
                        cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                        return;
                    }
                }
            }
        }
    }
#endif /* !GHOST_WRITE_DETECTOR */

    if(!used_chain) {
        if(speculate) {
            if(!gizmo_gpu_default_space_is_host()) {
                (void)ngl_scratch_pool_ensure_ovf(exec, na_safe, nullptr, nullptr, /*allow_alloc=*/true);
            }
            int *ovf_cnt_dev = nullptr;
            Kokkos::parallel_scan("ngb_offsets_scan", rows, scan);
            ngl_compact_rows(exec, num_active, scratch_stride, d_scratch, d_counts, gnl->offsets,
                             gnl->neighbors, gnl->pair_capacity, search_mode, search_radius_factor,
                             j_kernel_radius_scale, d_radii, d_source_pos, own_view, ghost_view,
                             nullptr, nullptr, MODE_B_RADIUS_DEFAULT, false, /*allow_ovf_alloc=*/false,
                             inline_exact_trim_rows ? &ovf_cnt_dev : nullptr);
            if(inline_exact_trim_rows && ovf_cnt_dev && g_ngl_scratch_pool.ovf_cnt_pin) {
                Kokkos::deep_copy(exec,
                    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        g_ngl_scratch_pool.ovf_cnt_pin, 1),
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        ovf_cnt_dev, 1));
            }
            pending.stage_readbacks(exec);
            exec.fence("ngb_csr_publish");
            if(gizmo_gpu_check_last_error("ngb_csr_publish", num_active) != 0) {
                pending.discard_after_fence(true);
                if(gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(90009001, "ngl_build_impl: CSR publish failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                ngl_leave_csr_empty(gnl, num_active);
                cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
                return;
            }
            const int drc = pending.drain_and_verify(exec, /*already_fenced=*/true);
            if(drc == 2) {
                ngl_stop_empty(gnl, num_active, 7743, __LINE__,
                    "gpu_ngb_list_build (caller '%s'): %ld of %d queries named by "
                    "particle index are not at the time of the search, so they have no position the rest of the step "
                    "agrees on; neighbour list left empty", caller_label ? caller_label : "?",
                    pending.queries_bad_out, num_active);
                return;
            }
            if(drc != 0) {ngl_leave_csr_empty(gnl, num_active); return;}
            total_ll = offsets[num_active];
            if(inline_exact_trim_rows && total_ll >= 0 && total_ll <= gnl->pair_capacity
               && (total_ll == 0 || (ovf_cnt_dev != nullptr && g_ngl_scratch_pool.ovf_cnt_pin && g_ngl_scratch_pool.ovf_cnt_pin[0] == 0))) {
                gnl->total_pairs = total_ll;
                chain_completed = true;
            }
        } else {
            /* Stage pending readbacks ahead of the blocking scan so the scan's fence drains both. */
            if(pending.has_pending()) {pending.stage_readbacks(exec);}
            Kokkos::parallel_scan("ngb_offsets_scan", rows, scan, total_ll);
            if(pending.has_pending()) {
                const int drc = pending.drain_and_verify(exec, /*already_fenced=*/true);
                if(drc == 2) {
                    ngl_stop_empty(gnl, num_active, 7743, __LINE__,
                        "gpu_ngb_list_build (caller '%s'): %ld of %d queries named by "
                        "particle index are not at the time of the search, so they have no position the rest of the step "
                        "agrees on; neighbour list left empty", caller_label ? caller_label : "?",
                        pending.queries_bad_out, num_active);
                    return;
                }
                if(drc != 0) {ngl_leave_csr_empty(gnl, num_active); return;}
            }
            gizmo_gpu_check_last_error("ngb_offsets_scan", num_active);
        }
    }

    if(!chain_completed) {
    /* Sanity guard: the CSR index (gnl->total_pairs / gnl->offsets) is 64-bit,
     * so INT_MAX is no longer a ceiling. Still abort cleanly on a nonsensical
     * total_pairs (negative => prefix-scan corruption; or a count so large the
     * neighbors allocation byte size would overflow size_t) rather than letting
     * a bad value reach kokkos_malloc / the device compact pass. */
    if(total_ll < 0 || (uint64_t)total_ll > (uint64_t)(SIZE_MAX / sizeof(int))) {
        fprintf(stderr,
            "[NGL FATAL rank=%d] CSR total_pairs implausible: caller=%s num_active=%d "
            "total_pairs=%lld  search_radius_factor=%g j_kernel_radius_scale=%g\n",
            ThisTask, caller_label ? caller_label : "?", num_active, (long long)total_ll,
            search_radius_factor, j_kernel_radius_scale);
        fflush(stderr);
        endrun(915100);
    }
    int64_t total = total_ll;
    /* The device scan already publishes the tail before compaction reads it. */
    if(max_pairs >= 0 || num_active == 0) {
        gnl->offsets[num_active] = total;
    }
    gnl->total_pairs = total;

    if(max_pairs >= 0 && fit_sources && total > max_pairs && num_active > 1) {
        int k = 1;
        while(k < num_active && gnl->offsets[k + 1] <= max_pairs) {k++;}
        *fit_sources = k;
        ngl_leave_csr_empty(gnl, num_active);
        cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
        return;
    }

    int64_t required_pairs = total > 0 ? total : 1;
    if(!gnl->neighbors || gnl->pair_capacity < required_pairs) {
        if(gnl->neighbors) {ngl_ngb_pool_release(gnl->neighbors, true); gnl->neighbors = nullptr;}
        const size_t row_bytes = gpu_ngb_list_storage_bytes(*gnl);
        const int64_t retain_pairs = row_bytes < NGL_CSR_RETAIN_CAP
            ? (int64_t)((NGL_CSR_RETAIN_CAP - row_bytes) / sizeof(int)) : 0;
        int64_t capacity = (recycle_csr && required_pairs < retain_pairs)
            ? std::min(retain_pairs, required_pairs + required_pairs / 4) : required_pairs;
        size_t neighbors_bytes = (size_t)capacity * sizeof(int);
        gnl->neighbors = (int *)(recycle_csr ? ngl_alloc_device(neighbors_bytes, "ngl_pairs_neighbors") : ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors"));
        if(!gnl->neighbors && capacity != required_pairs) {
            capacity = required_pairs;
            neighbors_bytes = (size_t)capacity * sizeof(int);
            gnl->neighbors = (int *)(recycle_csr ? ngl_alloc_device(neighbors_bytes, "ngl_pairs_neighbors_exact") : ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors_exact"));
        }
        if(!gnl->neighbors) {
            if(inline_exact_trim_rows) {
                /* First reclaim all OTHER idle pools while preserving exact-trimmed d_scratch. */
                (void)gpu_ngb_build_scratch_trim_if_idle();
                capacity = required_pairs;
                neighbors_bytes = (size_t)capacity * sizeof(int);
                gnl->neighbors = (int *)(recycle_csr ? ngl_alloc_device(neighbors_bytes, "ngl_pairs_neighbors_reclaim") : ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors_reclaim"));
                if(!gnl->neighbors) {
                    /* Last-resort low-HBM recovery: release GB-scale d_scratch, recount raw
                     * candidate counts directly into offsets[] so direct_all BVH replay matches
                     * offsets[] without truncating rows, then retry allocation. */
                    scratch_lease.release();
                    d_scratch = d_counts = nullptr;
                    (void)gpu_ngb_build_scratch_trim_if_idle();
                    const struct SidxSegmentView own_rc = own_view, ghost_rc = ghost_view;
                    const double *radii_rc = d_radii, *src_pos_rc = d_source_pos;
                    const double sr_rc = search_radius_factor, jr_rc = j_kernel_radius_scale;
                    const int sm_rc = search_mode;
                    int64_t *off_rc = gnl->offsets;
                    Kokkos::parallel_for("ngb_oom_raw_recount", Kokkos::RangePolicy<>(exec, 0, num_active),
                        KOKKOS_LAMBDA(int aa) {
                            const double h_i = radii_rc[aa] * sr_rc;
                            const double pos_i[3] = {src_pos_rc[aa*3+0], src_pos_rc[aa*3+1], src_pos_rc[aa*3+2]};
                            off_rc[aa] = (int64_t)sidx_search_segments(own_rc, ghost_rc, pos_i, h_i, jr_rc, sm_rc, nullptr, 0);
                        });
                    int64_t raw_total = 0;
                    Kokkos::parallel_scan("ngb_oom_raw_scan", Kokkos::RangePolicy<>(exec, 0, num_active),
                        KOKKOS_LAMBDA(int aa, int64_t &upd, const bool final) {
                            const int64_t c = off_rc[aa];
                            if(final) {off_rc[aa] = upd;}
                            upd += c;
                            if(final && aa == n_rows - 1) {off_rc[n_rows] = upd;}
                        }, raw_total);
                    if(gizmo_gpu_check_last_error("ngb_oom_raw_recount", num_active) == 0
                       && raw_total >= 0 && (uint64_t)raw_total <= (uint64_t)(SIZE_MAX / sizeof(int))) {
                        total = raw_total;
                        gnl->total_pairs = total;
                        required_pairs = total > 0 ? total : 1;
                        capacity = required_pairs;
                        neighbors_bytes = (size_t)capacity * sizeof(int);
                        gnl->neighbors = (int *)(recycle_csr ? ngl_alloc_device(neighbors_bytes, "ngl_pairs_neighbors_raw_reclaim") : ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors_raw_reclaim"));
                    }
                }
            } else {
                scratch_lease.release();
                d_scratch = d_counts = nullptr;
                (void)gpu_ngb_build_scratch_trim_if_idle();
                capacity = required_pairs;
                neighbors_bytes = (size_t)capacity * sizeof(int);
                gnl->neighbors = (int *)(recycle_csr ? ngl_alloc_device(neighbors_bytes, "ngl_pairs_neighbors_reclaim") : ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors_reclaim"));
                if(!gnl->neighbors && canonical_query_rows && pool_current && own_frame.exact
                   && (!device_radii || gnl->d_radii)) {
                    query_lease.release();
                    d_radii = gnl->d_radii;
                    d_source_pos = nullptr;
                    (void)gpu_ngb_build_scratch_trim_if_idle();
                    gnl->neighbors = (int *)(recycle_csr ? ngl_alloc_device(neighbors_bytes, "ngl_pairs_neighbors_rewalk") : ngl_ngb_pool_acquire(neighbors_bytes, "ngl_pairs_neighbors_rewalk"));
                }
            }
        }
        gnl->pair_capacity = (recycle_csr && gnl->neighbors) ? capacity : 0;
        if(!gnl->neighbors) {
            ngl_build_leave_empty(gnl, num_active, nullptr, nullptr, nullptr, nullptr,
                                  "the CSR neighbour list", neighbors_bytes);
            return;
        }
        ngl_compact_rows(exec, num_active, scratch_stride, d_scratch, d_counts, gnl->offsets,
                         gnl->neighbors, required_pairs, search_mode, search_radius_factor,
                         j_kernel_radius_scale, d_radii, d_source_pos, own_view, ghost_view,
                         gnl->d_active, P_shared, radius_policy, raw_query_kernel_radius);
        if(!queue_compact()) {OTH_CONTROL_SITE(NglBuildFence); exec.fence("ngb_compact");}
    } else if(!speculate) {
        ngl_compact_rows(exec, num_active, scratch_stride, d_scratch, d_counts, gnl->offsets,
                         gnl->neighbors, gnl->pair_capacity, search_mode, search_radius_factor,
                         j_kernel_radius_scale, d_radii, d_source_pos, own_view, ghost_view);
        if(!queue_compact()) {OTH_CONTROL_SITE(NglBuildFence); exec.fence("ngb_compact");}
    }
    gizmo_gpu_check_last_error("ngb_compact", num_active);
    }

    scratch_lease.release();
    } /* if(!slice_done) */
    }


    /* Two things may remain to be done to the walk's list, both on one host copy of it.
     *
     * The members it found that are behind the time of this search are drifted to it
     * (Attack C: lazy drift).  A kernel reads each neighbour's predicted state --
     * CellP[j].VelPred / Density / InternalEnergyPred / KernelRadius -- at this time,
     * and drift_particle(j, time1) provides all of it.  Not needed when the pool is
     * already current (pool_current above): every drift would return at once.
     * MEASURED on a production run: on fulldrift steps this sweep was 92.0 billion
     * pool visits with zero members behind, at ~97 s per rank.
     *
     * Then, unless the walk read the index exactly, its list is a superset -- every
     * member the pair test can accept once drifted -- and each row is trimmed to the
     * members that test accepts at their current positions and reaches. */
    const integertime time1 = t_now;
    const int need_drift = !pool_current;
    const int need_trim = !own_frame.exact;
    if(!chain_completed && gnl->total_pairs > 0 && gnl->neighbors && (need_drift || need_trim)) {
        bool drift_done_on_gpu = !need_drift;
        bool trim_done_on_gpu  = !need_trim;
        const bool try_gpu_dt = (!gizmo_gpu_default_space_is_host() &&
                                 !callers_array &&
                                 P_shared == P &&
                                 gizmo_particle_storage_is_device_resident() &&
                                 !g_ngl_scratch_pool.closed &&
                                 !g_ngl_scratch_pool.drift_in_use &&
                                 !g_ngl_scratch_pool.trim_in_use);
        if(try_gpu_dt) {
            struct ScopedDevIntBuf {
                int *ptr = nullptr;
                ~ScopedDevIntBuf() { if(ptr) { gizmo_gpu_free_device_unfenced(ptr); } }
                int *release() { int *p = ptr; ptr = nullptr; return p; }
            };
            ScopedDevIntBuf new_ngb_guard;
            NglScopedDevFree ns_g;
            int n_behind = 0;
            const Kokkos::DefaultExecutionSpace dt_ex;
            const struct particle_data *P_dev = P_shared;
            bool async_ngb_drift_used = false;
            bool drift_cnt_drained = false;
            int ngb_cnt_ext[2] = {0, 0};
            try {
            NglPoolBorrowGuard drift_pool_guard(g_ngl_scratch_pool.drift_in_use);
            /* Gate O(num_total) GPU lazy-drift scratch on non-sparse pair work so tiny-N
             * queries stay strictly O(total_pairs) without allocating/clearing num_total HBM. */
            const auto &drift_pool = g_ngl_scratch_pool;
            const bool can_reuse_tags = drift_pool.drift_seen && drift_pool.drift_seen_cap >= (size_t)num_total
                && drift_pool.drift_behind && drift_pool.drift_behind_cap >= (size_t)num_total
                && drift_pool.drift_cnt && drift_pool.drift_seen_gen != UINT_MAX;
            const bool allow_gpu_drift = can_reuse_tags
                || (gnl->total_pairs >= 4096 && gnl->total_pairs * 8 >= (int64_t)num_total);
            if(need_drift && allow_gpu_drift && num_total > 0) {
                const size_t nt = (size_t)num_total;
                bool seen_ok = false, beh_ok = false, cnt_ok = false;
                auto compute_drift_need = [&]() -> size_t {
                    seen_ok = (g_ngl_scratch_pool.drift_seen && g_ngl_scratch_pool.drift_seen_cap >= nt);
                    beh_ok  = (g_ngl_scratch_pool.drift_behind && g_ngl_scratch_pool.drift_behind_cap >= nt);
                    cnt_ok  = (g_ngl_scratch_pool.drift_cnt != nullptr);
                    size_t b = 0;
                    if(!seen_ok) b += ngl_alloc_rounded_bytes(nt * sizeof(unsigned int));
                    if(!beh_ok)  b += ngl_alloc_rounded_bytes(nt * sizeof(int));
                    if(!cnt_ok)  b += ngl_alloc_rounded_bytes(2u * sizeof(int));
                    return b;
                };
                /* Preflight while drift_in_use == 0 so undersized prior drift arrays can be
                 * reclaimed under HBM pressure; recompute reuse state before borrowing. */
                size_t add_b = compute_drift_need();
                bool room_ok = (add_b == 0);
                if(add_b > 0) {
                    room_ok = (gizmo_device_has_room(add_b, 0.25) != 0);
                    if(room_ok) {
                        const size_t post_b = compute_drift_need();
                        if(post_b > add_b) {room_ok = (gizmo_device_has_room(post_b, 0.25) != 0);}
                        add_b = post_b;
                    }
                }
                if(room_ok) {
                    drift_pool_guard.engage();
                    if(add_b > 0) {
                        if(!seen_ok) {
                            ns_g.ptr = gizmo_gpu_alloc_device(nt * sizeof(unsigned int), "ngl_drift_seen");
                            if(ns_g.ptr) {
                                unsigned int *ns = (unsigned int *) ns_g.ptr;
                                /* Zero and check BEFORE publishing into the pool so a failed launch
                                 * never leaves an uninitialized stamp table published. ns_g lives
                                 * outside the try block so any thrown exception runs recovery fence
                                 * before ns_g frees the buffer. */
                                Kokkos::parallel_for("ngb_drift_seen_zero", Kokkos::RangePolicy<size_t>(dt_ex, 0, nt),
                                    KOKKOS_LAMBDA(size_t k) { ns[k] = 0u; });
                                dt_ex.fence();
                                if(gizmo_gpu_check_last_error("ngb_drift_seen_zero", (int)((nt > 2000000000ULL) ? 2000000000ULL : nt), 0) == 0) {
                                    if(g_ngl_scratch_pool.drift_seen) {
                                        gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.drift_seen);
                                    }
                                    g_ngl_scratch_pool.drift_seen = (unsigned int *) ns_g.release();
                                    g_ngl_scratch_pool.drift_seen_cap = nt;
                                    g_ngl_scratch_pool.drift_seen_gen = 0;
                                    seen_ok = true;
                                } else {
                                    gizmo_gpu_free_device_unfenced(ns_g.release());
                                }
                            }
                        }
                        if(seen_ok && !beh_ok) {
                            NglScopedDevFree nb_g;
                            nb_g.ptr = gizmo_gpu_alloc_device(nt * sizeof(int), "ngl_drift_behind");
                            if(nb_g.ptr) {
                                if(g_ngl_scratch_pool.drift_behind) {
                                    dt_ex.fence("ngl_drift_behind_grow");
                                    gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.drift_behind);
                                }
                                g_ngl_scratch_pool.drift_behind = (int *) nb_g.release();
                                g_ngl_scratch_pool.drift_behind_cap = nt;
                                beh_ok = true;
                            }
                        }
                        if(seen_ok && beh_ok && !cnt_ok) {
                            g_ngl_scratch_pool.drift_cnt = (int *) gizmo_gpu_alloc_device(2u * sizeof(int), "ngl_drift_cnt");
                            cnt_ok = (g_ngl_scratch_pool.drift_cnt != nullptr);
                        }
                    }
                }
                if(seen_ok && beh_ok && cnt_ok) {
                    unsigned int *d_seen = g_ngl_scratch_pool.drift_seen;
                    int *d_behind = g_ngl_scratch_pool.drift_behind;
                    int *d_cnt = g_ngl_scratch_pool.drift_cnt; /* [0]=count, [1]=outside_extent */
                    if(++g_ngl_scratch_pool.drift_seen_gen == 0u) {
                        const size_t cap = g_ngl_scratch_pool.drift_seen_cap;
                        Kokkos::parallel_for("ngb_drift_seen_wrap", Kokkos::RangePolicy<size_t>(dt_ex, 0, cap),
                            KOKKOS_LAMBDA(size_t k) { d_seen[k] = 0u; });
                        g_ngl_scratch_pool.drift_seen_gen = 1u;
                    }
                    const unsigned int gen = g_ngl_scratch_pool.drift_seen_gen;
                    Kokkos::deep_copy(dt_ex,
                        Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt, 2), 0);
                    const int *d_ngb = gnl->neighbors;
                    const int64_t npairs = gnl->total_pairs;
                    const int gh_curr = ghosts_current;
                    const int gh_base = ghost_base;
                    const int ntot = num_total;
                    Kokkos::parallel_for("ngb_collect_behind_gpu", Kokkos::RangePolicy<int64_t>(dt_ex, 0, npairs),
                        KOKKOS_LAMBDA(int64_t idx_n) {
                            const int j = d_ngb[idx_n];
                            if(j < 0 || j >= ntot) return;
                            if(gh_curr && j >= gh_base) return;
                            if(P_dev[j].Ti_current == time1) return;
                            if(Kokkos::atomic_exchange(&d_seen[j], gen) != gen) {
                                const int pos = Kokkos::atomic_fetch_add(d_cnt, 1);
                                d_behind[pos] = j;
                            }
                        });
#ifndef GHOST_WRITE_DETECTOR
                    const bool try_zero_fence_ngb_drift = (!gizmo_gpu_memory_is_host_coherent() && npairs > 0 && npairs <= 262144);
#else
                    const bool try_zero_fence_ngb_drift = false;
#endif
                    if(try_zero_fence_ngb_drift) {
                        const int rc_async = drift_particles_device_unique_async(
                            d_behind, (int)npairs, time1, d_cnt + 1, /*mark_dirty_spatial=*/true,
                            /*count_dev=*/d_cnt, /*defer_shadow_dirty=*/true);
                        if(rc_async == 0) {
                            g_ngl_drift_async_primed = true;
                            async_ngb_drift_used = true;
                            drift_done_on_gpu = true;
                        } else if(rc_async > 0) {
                            if(gnl->offsets) {
                                for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}
                            }
                            gnl->total_pairs = 0;
                            drift_done_on_gpu = true;
                            trim_done_on_gpu  = true;
                        }
                    }
                    if(!drift_done_on_gpu) {
                    n_behind = 0;
                    Kokkos::deep_copy(dt_ex,
                        Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&n_behind, 1),
                        Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt, 1));
                    dt_ex.fence("ngb_collect_behind_cnt");
                    if(gizmo_gpu_check_last_error("ngb_collect_behind_gpu", (int)((npairs > 2000000000LL) ? 2000000000LL : npairs), 0) == 0) {
                        if(n_behind > 0) {
#ifndef GHOST_WRITE_DETECTOR
                            const int rc_async = !gizmo_gpu_memory_is_host_coherent()
                                ? drift_particles_device_unique_async(d_behind, n_behind, time1, d_cnt + 1, /*mark_dirty_spatial=*/true, nullptr)
                                : -1;
#else
                            const int rc_async = -1;
#endif
                            if(rc_async == 0) {
                                g_ngl_drift_async_primed = true;
                                async_ngb_drift_used = true;
                                drift_done_on_gpu = true;
                            } else if(rc_async > 0) {
                                if(gnl->offsets) {
                                    for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}
                                }
                                gnl->total_pairs = 0;
                                drift_done_on_gpu = true;
                                trim_done_on_gpu  = true;
                            } else {
                            NglPoolBorrowGuard drift_host_guard(g_ngl_scratch_pool.drift_host_in_use);
                            drift_host_guard.engage();
                            auto &pool_behind_gpu = g_ngl_scratch_pool.drift_behind_host;
                            pool_behind_gpu.resize((size_t)n_behind);
                            Kokkos::deep_copy(dt_ex,
                                Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(pool_behind_gpu.data(), (size_t)n_behind),
                                Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_behind, (size_t)n_behind));
                            dt_ex.fence("ngb_collect_behind_idx");
                            /* Device collection buffers are now idle; unpin them before drift_particles_batch
                             * so HBM pressure can reclaim them while drift_behind_host stays pinned. */
                            drift_pool_guard.release();
                            if(drift_particles_batch(pool_behind_gpu.data(), n_behind, time1) != 0) {
                                if(gizmo_controlled_stop_local_reason() == NULL) {
                                    gizmo_request_controlled_stop(90009001, "ngb_collect_behind_gpu: drift_particles_batch failed",
                                                                  __FILE__, __LINE__, __FUNCTION__);
                                }
                                if(gnl->offsets) {
                                    for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}
                                }
                                gnl->total_pairs = 0;
                                drift_done_on_gpu = true;
                                trim_done_on_gpu  = true;
                            } else {
                                gizmo_mark_lazy_drift_dirty_indices(pool_behind_gpu.data(), n_behind);
                                ghost_write_detector_resnapshot_after_lazy_drift();
                                drift_done_on_gpu = true;
                            }
                            }
                        } else {
                            ghost_write_detector_resnapshot_after_lazy_drift();
                            drift_done_on_gpu = true;
                        }
                    }
                    }
                }
            }
            if(need_trim && !trim_done_on_gpu && drift_done_on_gpu && num_active > 0) {
                NglPoolBorrowGuard trim_pool_guard(g_ngl_scratch_pool.trim_in_use);
                const size_t na_p1 = (size_t)num_active + 1;
                const int64_t old_total = gnl->total_pairs;
                const size_t kept_b = ngl_alloc_rounded_bytes(na_p1 * sizeof(int64_t));
                const size_t mask_b = ngl_alloc_rounded_bytes((size_t)old_total);
                bool kept_ok = (g_ngl_scratch_pool.trim_kept && g_ngl_scratch_pool.trim_kept_cap >= na_p1);
                bool mask_ok = (g_ngl_scratch_pool.trim_keep && g_ngl_scratch_pool.trim_keep_cap >= (size_t)old_total);
                /* Preflight both required trim_kept and optional trim_keep BEFORE engaging
                 * trim_pool_guard so an idle undersized trim_keep/trim_kept never blocks its own
                 * replacement under HBM pressure; recompute both after reclamation. */
                bool admit_kept = kept_ok;
                bool admit_mask = mask_ok;
                const size_t need_both_b = (kept_ok ? 0 : kept_b) + (mask_ok ? 0 : mask_b);
                if(need_both_b > 0) {
                    if(gizmo_device_has_room(need_both_b, 0.25)) {
                        kept_ok = (g_ngl_scratch_pool.trim_kept && g_ngl_scratch_pool.trim_kept_cap >= na_p1);
                        mask_ok = (g_ngl_scratch_pool.trim_keep && g_ngl_scratch_pool.trim_keep_cap >= (size_t)old_total);
                        const size_t post_both_b = (kept_ok ? 0 : kept_b) + (mask_ok ? 0 : mask_b);
                        if(post_both_b <= need_both_b || gizmo_device_has_room(post_both_b, 0.25)) {
                            admit_kept = true;
                            admit_mask = true;
                        } else {
                            admit_kept = kept_ok || (gizmo_device_has_room(kept_b, 0.25) != 0);
                            admit_mask = mask_ok;
                        }
                    } else {
                        kept_ok = (g_ngl_scratch_pool.trim_kept && g_ngl_scratch_pool.trim_kept_cap >= na_p1);
                        mask_ok = (g_ngl_scratch_pool.trim_keep && g_ngl_scratch_pool.trim_keep_cap >= (size_t)old_total);
                        admit_kept = kept_ok || (gizmo_device_has_room(kept_b, 0.25) != 0);
                        admit_mask = mask_ok;
                    }
                }
                if(admit_kept) {
                    trim_pool_guard.engage();
                    kept_ok = (g_ngl_scratch_pool.trim_kept && g_ngl_scratch_pool.trim_kept_cap >= na_p1);
                    if(!kept_ok) {
                        NglScopedDevFree nk_g;
                        nk_g.ptr = gizmo_gpu_alloc_device(na_p1 * sizeof(int64_t), "ngl_trim_kept");
                        if(nk_g.ptr) {
                            if(g_ngl_scratch_pool.trim_kept) {
                                dt_ex.fence("ngl_trim_kept_grow");
                                gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.trim_kept);
                            }
                            g_ngl_scratch_pool.trim_kept = (int64_t *) nk_g.release();
                            g_ngl_scratch_pool.trim_kept_cap = na_p1;
                            kept_ok = true;
                        }
                    }
                }
                if(kept_ok) {
                    unsigned char *d_keep_mask = nullptr;
                    if(g_ngl_scratch_pool.trim_keep && g_ngl_scratch_pool.trim_keep_cap >= (size_t)old_total) {
                        d_keep_mask = g_ngl_scratch_pool.trim_keep;
                    } else if(admit_mask) {
                        NglScopedDevFree nm_g;
                        nm_g.ptr = gizmo_gpu_alloc_device((size_t)old_total, "ngl_trim_keep");
                        if(nm_g.ptr) {
                            if(g_ngl_scratch_pool.trim_keep) {
                                dt_ex.fence("ngl_trim_keep_grow");
                                gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.trim_keep);
                            }
                            unsigned char *nm = (unsigned char *) nm_g.release();
                            g_ngl_scratch_pool.trim_keep = nm;
                            g_ngl_scratch_pool.trim_keep_cap = (size_t)old_total;
                            d_keep_mask = nm;
                        }
                    }
                    int64_t *d_kept = g_ngl_scratch_pool.trim_kept;
                    int64_t *old_off = gnl->offsets;
                    const int *old_ngb = gnl->neighbors;
                    const double *radii_t = d_radii;
                    const double *src_pos_t = d_source_pos;
                    const int *d_act_t = gnl->d_active;
                    const double rfac_t = search_radius_factor;
                    const int smode_t = search_mode;
                    const int tbm_t = type_bitmask;
                    const mode_b_radius_policy_t pol_t = radius_policy;
                    const double jscale_t = j_kernel_radius_scale;
                    const int first_ex = walk_ghosts ? ghost_base : num_total;
                    const int na_t = num_active;
                    const int lanes_t = ngl_walk_lanes_per_query(num_active);
                    const int rows_t = (lanes_t > 1) ? ((128 / lanes_t > 1) ? 128 / lanes_t : 1) : 1;

                    if(lanes_t > 1) {
                        const int league_t = (num_active + rows_t - 1) / rows_t;
                        Kokkos::parallel_for("ngb_trim_count_team", Kokkos::TeamPolicy<>(dt_ex, league_t, rows_t, lanes_t),
                            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                const int aa = team.league_rank() * team.team_size() + team.team_rank();
                                if(aa >= na_t) return;
                                const int64_t lo = old_off[aa];
                                const int64_t hi = old_off[aa + 1];
                                const int len = (int)(hi - lo);
                                double R, qx, qy, qz;
                                if(radii_t && src_pos_t) {
                                    R = radii_t[aa] * rfac_t;
                                    qx = src_pos_t[aa*3+0]; qy = src_pos_t[aa*3+1]; qz = src_pos_t[aa*3+2];
                                } else {
                                    const int i = d_act_t[aa];
                                    R = (raw_query_kernel_radius ? (double)P_dev[i].KernelRadius : nlr_particle_symmetric_radius(P_dev[i], pol_t)) * rfac_t;
                                    qx = (double)P_dev[i].Pos[0]; qy = (double)P_dev[i].Pos[1]; qz = (double)P_dev[i].Pos[2];
                                }
                                int kept_cnt = 0;
                                Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(team, len),
                                    [&](const int s, int &l_cnt) {
                                        const int j = old_ngb[lo + s];
                                        int ok = 1;
                                        if(j < first_ex) {
                                            const struct particle_data &pj = P_dev[j];
                                            if(!((1 << pj.Type) & tbm_t)) {
                                                ok = 0;
                                            } else {
                                                const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                                 : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                                ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                                  qy - (double)pj.Pos[1],
                                                                                  qz - (double)pj.Pos[2],
                                                                                  R, h_j, smode_t) ? 1 : 0;
                                            }
                                        }
                                        if(d_keep_mask) d_keep_mask[lo + s] = (unsigned char)ok;
                                        l_cnt += ok;
                                    }, kept_cnt);
                                Kokkos::single(Kokkos::PerThread(team), [&]() { d_kept[aa] = (int64_t)kept_cnt; });
                            });
                    } else {
                        Kokkos::parallel_for("ngb_trim_count_gpu", Kokkos::RangePolicy<>(dt_ex, 0, num_active),
                            KOKKOS_LAMBDA(int aa) {
                                const int64_t lo = old_off[aa];
                                const int64_t hi = old_off[aa + 1];
                                double R, qx, qy, qz;
                                if(radii_t && src_pos_t) {
                                    R = radii_t[aa] * rfac_t;
                                    qx = src_pos_t[aa*3+0]; qy = src_pos_t[aa*3+1]; qz = src_pos_t[aa*3+2];
                                } else {
                                    const int i = d_act_t[aa];
                                    R = (raw_query_kernel_radius ? (double)P_dev[i].KernelRadius : nlr_particle_symmetric_radius(P_dev[i], pol_t)) * rfac_t;
                                    qx = (double)P_dev[i].Pos[0]; qy = (double)P_dev[i].Pos[1]; qz = (double)P_dev[i].Pos[2];
                                }
                                int64_t kept_cnt = 0;
                                for(int64_t n = lo; n < hi; n++) {
                                    const int j = old_ngb[n];
                                    int ok = 1;
                                    if(j < first_ex) {
                                        const struct particle_data &pj = P_dev[j];
                                        if(!((1 << pj.Type) & tbm_t)) {
                                            ok = 0;
                                        } else {
                                            const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                             : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                            ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                              qy - (double)pj.Pos[1],
                                                                              qz - (double)pj.Pos[2],
                                                                              R, h_j, smode_t) ? 1 : 0;
                                        }
                                    }
                                    if(d_keep_mask) d_keep_mask[n] = (unsigned char)ok;
                                    kept_cnt += ok;
                                }
                                d_kept[aa] = kept_cnt;
                            });
                    }
                    int64_t new_total = 0;
                    Kokkos::parallel_scan("ngb_trim_scan_gpu", Kokkos::RangePolicy<>(dt_ex, 0, num_active),
                        KOKKOS_LAMBDA(int aa, int64_t &update, const bool final) {
                            const int64_t v = d_kept[aa];
                            if(final) d_kept[aa] = update;
                            update += v;
                        }, new_total);
                    if(gizmo_gpu_check_last_error("ngb_trim_count_scan", num_active, 0) == 0) {
                        if(new_total == old_total) {
                            /* 0-copy fast path: every pair survived exact trim! */
                            trim_done_on_gpu = true;
                        } else if(new_total == 0) {
                            for(int aa = 0; aa <= num_active; aa++) old_off[aa] = 0;
                            gnl->total_pairs = 0;
                            trim_done_on_gpu = true;
                        } else {
                            auto &pool = g_ngl_scratch_pool;
                            const bool reuse_trim = recycle_csr && pool.trim_spare_cap >= new_total;
                            const int64_t new_capacity = reuse_trim ? pool.trim_spare_cap : new_total;
                            if(!reuse_trim) {
                                new_ngb_guard.ptr = (int *)ngl_alloc_device((size_t)new_total * sizeof(int), "ngl_pairs_trimmed");
                            }
                            if(!reuse_trim && !new_ngb_guard.ptr && pool.trim_keep) {
                                /* Release optional keep mask (already idle after ngb_trim_scan_gpu)
                                 * and retry compaction using the predicate-recompute fallback. */
                                gizmo_gpu_free_device_unfenced(g_ngl_scratch_pool.trim_keep);
                                g_ngl_scratch_pool.trim_keep = nullptr;
                                g_ngl_scratch_pool.trim_keep_cap = 0;
                                d_keep_mask = nullptr;
                                new_ngb_guard.ptr = (int *) ngl_alloc_device((size_t)new_total * sizeof(int), "ngl_pairs_trimmed");
                            }
                            int *new_ngb = reuse_trim ? pool.trim_spare : new_ngb_guard.ptr;
                            if(new_ngb) {
                                if(lanes_t > 1) {
                                    const int league_t = (num_active + rows_t - 1) / rows_t;
                                    Kokkos::parallel_for("ngb_trim_compact_team", Kokkos::TeamPolicy<>(dt_ex, league_t, rows_t, lanes_t),
                                        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                                            const int aa = team.league_rank() * team.team_size() + team.team_rank();
                                            if(aa >= na_t) return;
                                            const int64_t lo = old_off[aa];
                                            const int64_t hi = old_off[aa + 1];
                                            const int len = (int)(hi - lo);
                                            const int64_t dst = d_kept[aa];
                                            double R = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
                                            if(!d_keep_mask) {
                                                if(radii_t && src_pos_t) {
                                                    R = radii_t[aa] * rfac_t;
                                                    qx = src_pos_t[aa*3+0]; qy = src_pos_t[aa*3+1]; qz = src_pos_t[aa*3+2];
                                                } else {
                                                    const int i = d_act_t[aa];
                                                    R = (raw_query_kernel_radius ? (double)P_dev[i].KernelRadius : nlr_particle_symmetric_radius(P_dev[i], pol_t)) * rfac_t;
                                                    qx = (double)P_dev[i].Pos[0]; qy = (double)P_dev[i].Pos[1]; qz = (double)P_dev[i].Pos[2];
                                                }
                                            }
                                            (void)ngl_vector_ballot_compact(team, len, lanes_t, 0,
                                                [&](const int s) {
                                                    const int j = old_ngb[lo + s];
                                                    int ok = 1;
                                                    if(d_keep_mask) {
                                                        ok = d_keep_mask[lo + s] ? 1 : 0;
                                                    } else if(j < first_ex) {
                                                        const struct particle_data &pj = P_dev[j];
                                                        if(!((1 << pj.Type) & tbm_t)) {
                                                            ok = 0;
                                                        } else {
                                                            const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                                             : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                                            ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                                              qy - (double)pj.Pos[1],
                                                                                              qz - (double)pj.Pos[2],
                                                                                              R, h_j, smode_t) ? 1 : 0;
                                                        }
                                                    }
                                                    return ok ? j : -1;
                                                },
                                                [&](const int j, const int pos) {
                                                    new_ngb[dst + (int64_t)pos] = j;
                                                });
                                        });
                                } else {
                                    Kokkos::parallel_for("ngb_trim_compact_gpu", Kokkos::RangePolicy<>(dt_ex, 0, num_active),
                                        KOKKOS_LAMBDA(int aa) {
                                            const int64_t lo = old_off[aa];
                                            const int64_t hi = old_off[aa + 1];
                                            int64_t w = d_kept[aa];
                                            double R = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
                                            if(!d_keep_mask) {
                                                if(radii_t && src_pos_t) {
                                                    R = radii_t[aa] * rfac_t;
                                                    qx = src_pos_t[aa*3+0]; qy = src_pos_t[aa*3+1]; qz = src_pos_t[aa*3+2];
                                                } else {
                                                    const int i = d_act_t[aa];
                                                    R = (raw_query_kernel_radius ? (double)P_dev[i].KernelRadius : nlr_particle_symmetric_radius(P_dev[i], pol_t)) * rfac_t;
                                                    qx = (double)P_dev[i].Pos[0]; qy = (double)P_dev[i].Pos[1]; qz = (double)P_dev[i].Pos[2];
                                                }
                                            }
                                            for(int64_t n = lo; n < hi; n++) {
                                                const int j = old_ngb[n];
                                                int ok = 1;
                                                if(d_keep_mask) {
                                                    ok = d_keep_mask[n] ? 1 : 0;
                                                } else if(j < first_ex) {
                                                    const struct particle_data &pj = P_dev[j];
                                                    if(!((1 << pj.Type) & tbm_t)) {
                                                        ok = 0;
                                                    } else {
                                                        const double h_j = (smode_t == NGB_SEARCH_ONEWAY) ? 0.0
                                                                         : nlr_particle_symmetric_radius(pj, pol_t) * jscale_t;
                                                        ok = gx_pair_accept_wrap_and_test(qx - (double)pj.Pos[0],
                                                                                          qy - (double)pj.Pos[1],
                                                                                          qz - (double)pj.Pos[2],
                                                                                          R, h_j, smode_t) ? 1 : 0;
                                                    }
                                                }
                                                if(ok) new_ngb[w++] = j;
                                            }
                                        });
                                }
                                /* Transactional 1-fence commit: stage d_kept offsets into pinned host memory
                                 * (plus drift_cnt if async_ngb_drift_used) BEFORE one single fence, verify
                                 * gizmo_gpu_check_last_error, and only then memcpy into live old_off.
                                 * On compaction failure old_off stays intact for CPU fallback. */
                                if(g_ngl_scratch_pool.trim_off_pin_cap < (size_t)num_active) {
                                    const size_t next_p = std::max<size_t>((size_t)num_active, g_ngl_scratch_pool.trim_kept_cap);
                                    struct ScopedPinI64 {
                                        int64_t *ptr = nullptr;
                                        ~ScopedPinI64() {if(ptr) {gizmo_gpu_free_pinned_host(ptr);}}
                                        int64_t *release() {int64_t *p = ptr; ptr = nullptr; return p;}
                                    } pin_off_g;
                                    pin_off_g.ptr = (int64_t *)gizmo_gpu_alloc_pinned_host(next_p * sizeof(int64_t), "ngl_trim_off_pin");
                                    if(pin_off_g.ptr) {
                                        if(g_ngl_scratch_pool.trim_off_pin) {
                                            dt_ex.fence("ngl_trim_off_pin_grow");
                                            gizmo_gpu_free_pinned_host(g_ngl_scratch_pool.trim_off_pin);
                                        }
                                        g_ngl_scratch_pool.trim_off_pin = pin_off_g.release();
                                        g_ngl_scratch_pool.trim_off_pin_cap = next_p;
                                    }
                                }
                                if(async_ngb_drift_used && !g_ngl_scratch_pool.drift_cnt_pin) {
                                    g_ngl_scratch_pool.drift_cnt_pin = (int *)gizmo_gpu_alloc_pinned_host(2u * sizeof(int), "ngl_drift_cnt_pin");
                                }
                                const bool staged_off_pin = (g_ngl_scratch_pool.trim_off_pin != nullptr
                                                             && g_ngl_scratch_pool.trim_off_pin_cap >= (size_t)num_active);
                                const bool piggypack_drift = (async_ngb_drift_used && g_ngl_scratch_pool.drift_cnt
                                                              && g_ngl_scratch_pool.drift_cnt_pin != nullptr);
                                if(staged_off_pin) {
                                    Kokkos::deep_copy(dt_ex,
                                        Kokkos::View<int64_t*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                            g_ngl_scratch_pool.trim_off_pin, (size_t)num_active),
                                        Kokkos::View<const int64_t*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                            d_kept, (size_t)num_active));
                                }
                                if(piggypack_drift) {
                                    Kokkos::deep_copy(dt_ex,
                                        Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                            g_ngl_scratch_pool.drift_cnt_pin, 2),
                                        Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                            g_ngl_scratch_pool.drift_cnt, 2));
                                }
                                dt_ex.fence("ngb_trim_compact_done");
                                if(piggypack_drift) {
                                    ngb_cnt_ext[0] = g_ngl_scratch_pool.drift_cnt_pin[0];
                                    ngb_cnt_ext[1] = g_ngl_scratch_pool.drift_cnt_pin[1];
                                    drift_cnt_drained = true;
                                }
                                if(gizmo_gpu_check_last_error("ngb_trim_compact_gpu", num_active, 0) == 0) {
                                    bool off_ok = false;
                                    if(staged_off_pin) {
                                        memcpy(old_off, g_ngl_scratch_pool.trim_off_pin, (size_t)num_active * sizeof(int64_t));
                                        off_ok = true;
                                    } else {
                                        Kokkos::deep_copy(dt_ex,
                                            Kokkos::View<int64_t*, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(old_off, (size_t)num_active),
                                            Kokkos::View<const int64_t*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_kept, (size_t)num_active));
                                        dt_ex.fence("ngb_trim_off_done");
                                        off_ok = (gizmo_gpu_check_last_error("ngb_trim_off_d2h", num_active, 0) == 0);
                                    }
                                    if(off_ok) {
                                        old_off[num_active] = new_total;
                                        if(reuse_trim) {
                                            std::swap(pool.trim_spare, gnl->neighbors);
                                            std::swap(pool.trim_spare_cap, gnl->pair_capacity);
                                            const int64_t spare_limit = (32LL * 1024 * 1024) / (int64_t)sizeof(int);
                                            if(pool.trim_spare_cap > spare_limit) {
                                                gizmo_gpu_free_device_unfenced(pool.trim_spare);
                                                pool.trim_spare = nullptr;
                                                pool.trim_spare_cap = 0;
                                            }
                                        } else {
                                            const int64_t spare_limit = (32LL * 1024 * 1024) / sizeof(int);
                                            if(recycle_csr && gnl->pair_capacity > pool.trim_spare_cap
                                               && gnl->pair_capacity <= spare_limit) {
                                                if(pool.trim_spare) {gizmo_gpu_free_device_unfenced(pool.trim_spare);}
                                                pool.trim_spare = gnl->neighbors;
                                                pool.trim_spare_cap = gnl->pair_capacity;
                                            } else {
                                                ngl_ngb_pool_release(gnl->neighbors, true);
                                            }
                                            gnl->neighbors = new_ngb_guard.release();
                                            if(recycle_csr) {gnl->pair_capacity = new_capacity;}
                                        }
                                        gnl->total_pairs = new_total;
                                        trim_done_on_gpu = true;
                                    } else {
                                        if(gizmo_controlled_stop_local_reason() == NULL) {
                                            gizmo_request_controlled_stop(90009001, "ngb_trim_off_d2h: offset commit failed",
                                                                          __FILE__, __LINE__, __FUNCTION__);
                                        }
                                        for(int aa = 0; aa <= num_active; aa++) {old_off[aa] = 0;}
                                        gnl->total_pairs = 0;
                                        trim_done_on_gpu = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if(async_ngb_drift_used && g_ngl_scratch_pool.drift_cnt) {
                /* Drain async drift + publish count & DomainExtentOutgrownLocal before releasing
                 * drift_pool_guard (skipped when already piggybacked on ngb_trim_compact_done). */
                if(!drift_cnt_drained) {
                    if(!g_ngl_scratch_pool.drift_cnt_pin) {
                        g_ngl_scratch_pool.drift_cnt_pin = (int *)gizmo_gpu_alloc_pinned_host(2u * sizeof(int), "ngl_drift_cnt_pin");
                    }
                    if(g_ngl_scratch_pool.drift_cnt_pin) {
                        Kokkos::deep_copy(dt_ex,
                            Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_ngl_scratch_pool.drift_cnt_pin, 2),
                            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_ngl_scratch_pool.drift_cnt, 2));
                        dt_ex.fence("ngb_drift_outside");
                        ngb_cnt_ext[0] = g_ngl_scratch_pool.drift_cnt_pin[0];
                        ngb_cnt_ext[1] = g_ngl_scratch_pool.drift_cnt_pin[1];
                    } else {
                        Kokkos::deep_copy(dt_ex,
                            Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ngb_cnt_ext, 2),
                            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_ngl_scratch_pool.drift_cnt, 2));
                        dt_ex.fence("ngb_drift_outside");
                    }
                }
                drift_pool_guard.release();
                if(ngb_cnt_ext[0] > 0) {
                    if(!gizmo_gpu_memory_is_host_coherent()) {host_walk_shadow_mark_dirty_epoch();}
                    gizmo_note_device_geometry_write();
                    nlr_mode_b_sym_step_cache_invalidate();
                }
                if(ngb_cnt_ext[1]) {DomainExtentOutgrownLocal = 1;}
                if(gizmo_gpu_check_last_error("ngb_drift_unique_async", num_active, 0) != 0
                   || gpu_drift_check_device_error("ngb_drift_unique_async", num_active) != 0) {
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009001, "ngb_collect_behind_gpu: async device drift failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    if(gnl->offsets) {
                        for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}
                    }
                    gnl->total_pairs = 0;
                    trim_done_on_gpu = true;
                }
            }
            } catch(...) {
                try { Kokkos::fence("ngb_drift_trim_gpu_recover"); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "ngl_build_impl: GPU drift/trim recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                if(async_ngb_drift_used) {
                    if(!gizmo_gpu_memory_is_host_coherent()) {host_walk_shadow_mark_dirty_epoch();}
                    gizmo_note_device_geometry_write();
                    nlr_mode_b_sym_step_cache_invalidate();
                    DomainExtentOutgrownLocal = 1;
                }
                if(gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(90009001, "ngl_build_impl: GPU drift/trim failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                if(gnl->offsets) {
                    for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}
                }
                gnl->total_pairs = 0;
                drift_done_on_gpu = true;
                trim_done_on_gpu  = true;
            }
        }
        if(!drift_done_on_gpu || !trim_done_on_gpu) {
        std::vector<int> ngb_host;
        const int *ngb_read = NULL;
        bool host_copy_ok = true;
        if(gizmo_gpu_default_space_is_host() && trim_done_on_gpu) {
            ngb_read = gnl->neighbors;
        } else {
            try {
                ngb_host.resize((size_t)gnl->total_pairs);
                gpu_ngb_copy_neighbors_to_host(gnl, ngb_host.data());
                ngb_read = ngb_host.data();
            } catch(const std::bad_alloc &) {
                host_copy_ok = false;
                if(gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(90009001,
                        "gpu_ngb_list_build: host OOM copying neighbor list for lazy-drift/trim fallback",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                if(gnl->offsets) {
                    for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}
                }
                gnl->total_pairs = 0;
                drift_done_on_gpu = true;
                trim_done_on_gpu  = true;
            }
        }
        if(host_copy_ok && !drift_done_on_gpu) {
            /* Ghosts imported for this step were advanced to the current time by
             * their owners before being packed, so the whole imported segment is
             * already current and there is nothing to confirm per ghost. The pool's
             * stamp is compared against the time THIS call needs rather than trusted
             * on its own, so a pool carried over from an earlier time still gets
             * checked particle by particle.  The imported particles start at
             * ghost_base whatever count the caller passed. */
            /* Collect the distinct members that are behind, then advance them in one
             * threaded pass, rather than calling drift_particle once per visit.
             *
             * The drift is real per-particle work -- it runs the implicit
             * thermochemistry solve through set_eos_pressure -- so it must not be
             * strictly serial. A member appears once per PAIR, and two threads
             * testing one particle's Ti_current before either writes would advance
             * it twice, so the distinct set is established first. The stamp is
             * generation-counted and never needs clearing between calls.
             *
             * MEASURED on a production run: this leaves the loop's own rank skew at
             * a tenth of what the per-visit form generated, and that skew was being
             * absorbed by the convergence barrier downstream. */
            static std::vector<unsigned int> pool_seen;
            static unsigned int pool_seen_gen = 0;
            static std::vector<int> pool_behind;
            pool_behind.clear();
            /* Keep sparse tiny-N lazy-drift strictly O(total_pairs) instead of zero-initializing
             * an O(num_total) host stamp table on first use or growth. */
            const bool sparse_host_dedup = (gnl->total_pairs * 8 < (int64_t)num_total);
            if(sparse_host_dedup) {
                bool sparse_ok = false;
                try {
                    for(int64_t idx_n = 0; idx_n < gnl->total_pairs; idx_n++) {
                        int j = ngb_read[idx_n];
                        if(j < 0 || j >= num_total) continue;
                        if(ghosts_current && j >= ghost_base) continue;
                        if(P[j].Ti_current != time1) {pool_behind.push_back(j);}
                    }
                    /* Deterministic worst-case O(B) 4-pass 8-bit LSD radix deduplication
                     * on non-negative particle indices (B <= total_pairs). */
                    const size_t n_raw_b = pool_behind.size();
                    if(n_raw_b > 1) {
                        std::vector<int> tmp_b(n_raw_b);
                        int *src_b = pool_behind.data();
                        int *dst_b = tmp_b.data();
                        for(int pass = 0; pass < 4; pass++) {
                            const int shift = pass * 8;
                            size_t cnt[256] = {};
                            for(size_t k = 0; k < n_raw_b; k++) {cnt[((unsigned int)src_b[k] >> shift) & 0xFFu]++;}
                            size_t sum = 0;
                            for(int b = 0; b < 256; b++) {const size_t c = cnt[b]; cnt[b] = sum; sum += c;}
                            for(size_t k = 0; k < n_raw_b; k++) {
                                const int v = src_b[k];
                                dst_b[cnt[((unsigned int)v >> shift) & 0xFFu]++] = v;
                            }
                            int *sw = src_b; src_b = dst_b; dst_b = sw;
                        }
                        /* 4 passes leave sorted output in pool_behind.data(). */
                        size_t w = 1;
                        for(size_t k = 1; k < n_raw_b; k++) {
                            if(pool_behind[k] != pool_behind[w - 1]) {pool_behind[w++] = pool_behind[k];}
                        }
                        pool_behind.resize(w);
                    }
                    sparse_ok = true;
                } catch(const std::bad_alloc &) {
                    pool_behind.clear();
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009001,
                            "gpu_ngb_list_build: host OOM during sparse lazy-drift dedup",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    if(gnl->offsets) {
                        for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}
                    }
                    gnl->total_pairs = 0;
                    trim_done_on_gpu = true;
                }
                if(!sparse_ok) {pool_behind.clear();}
            } else {
                try {
                    if((int)pool_seen.size() < num_total) {pool_seen.assign((size_t)num_total, 0u);}
                    if(++pool_seen_gen == 0u) {std::fill(pool_seen.begin(), pool_seen.end(), 0u); pool_seen_gen = 1u;}
                    for(int64_t idx_n = 0; idx_n < gnl->total_pairs; idx_n++) {
                        int j = ngb_read[idx_n];
                        if(j < 0 || j >= num_total) continue;
                        if(ghosts_current && j >= ghost_base) continue;
                        if(pool_seen[(size_t)j] == pool_seen_gen) continue;
                        pool_seen[(size_t)j] = pool_seen_gen;
                        if(P[j].Ti_current != time1) {pool_behind.push_back(j);}
                    }
                } catch(const std::bad_alloc &) {
                    pool_behind.clear();
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009001,
                            "gpu_ngb_list_build: host OOM during dense lazy-drift dedup",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    if(gnl->offsets) {
                        for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}
                    }
                    gnl->total_pairs = 0;
                    trim_done_on_gpu = true;
                }
            }
            {
                const int n_behind = (int)pool_behind.size();
                const int *behind_idx = pool_behind.data();
                if(n_behind > 0 && drift_particles_batch(behind_idx, n_behind, time1) != 0) {
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009001, "ngl_build_impl: host lazy-drift drift_particles_batch failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    if(gnl->offsets) {
                        for(int aa = 0; aa <= num_active; aa++) {gnl->offsets[aa] = 0;}
                    }
                    gnl->total_pairs = 0;
                    trim_done_on_gpu = true;
                } else {
                    /* The drift moved the KernelRadius of exactly the members it advanced, so
                     * those are the radii to mark dirty; a member it left alone kept its own. */
                    gizmo_mark_lazy_drift_dirty_indices(pool_behind.data(), n_behind);
                    /* Move detector baseline past the lazy drift's Ti_current/Pos updates
                     * — those are predicted-state setup, not kernel writes that need
                     * writeback. Subsequent kernel-side writes to ghost particles will
                     * still be flagged by ghost_write_detector_end(). No-op when
                     * GIZMO_GPU_ARENA_DEBUG is undefined or detector is inactive. */
                    ghost_write_detector_resnapshot_after_lazy_drift();
                }
            }
        }
        if(!trim_done_on_gpu) {
            std::vector<double> trim_r_host, trim_sp_host;
            const double *trim_r = d_radii, *trim_sp = d_source_pos;
            if(canonical_query_rows) {
                trim_r_host.resize((size_t)num_active);
                trim_sp_host.resize((size_t)num_active * 3);
                if(!gizmo_gpu_copy_from_device_staged(trim_r_host.data(), d_radii, radii_bytes) ||
                   !gizmo_gpu_copy_from_device_staged(trim_sp_host.data(), d_source_pos, srcpos_bytes)) {
                    ngl_stop_empty(gnl, num_active, 7743, __LINE__, "NGL query staging for exact trim failed");
                    return;
                }
                trim_r = trim_r_host.data();
                trim_sp = trim_sp_host.data();
            }
            ngl_trim_rows_to_exact(gnl, ngb_host, num_active, trim_sp, trim_r, search_radius_factor,
                                   search_mode, type_bitmask, radius_policy, j_kernel_radius_scale, P_shared,
                                   walk_ghosts ? ghost_base : num_total);
        }
        }
    }
    query_lease.release();

    /* Release this call's own index now, so its fence and frees are charged to this
     * build (the release at scope exit then finds nothing to do). */
    gpu_spatial_index_free(&local_idx);

    /* Charge list-build wall, less any kernel time already charged inside it,
     * so the two rows never overlap. */
    cpu_charge_child(CPU_NGB_BUILD, cpu_minus_children(timediff(t_entry, my_second()), cpu_rows_child0));
}


void gpu_ngb_list_free(gpu_neighbor_list_t *gnl)
{
    if(gnl->host_only_empty_offsets && gnl->num_active == 0 && gnl->total_pairs == 0
       && gnl->offsets && !gnl->neighbors && !gnl->d_active && !gnl->d_radii) {
        gpu_ngb_list_free_unfenced(*gnl);
        return;
    }
    if(gnl->neighbors || gnl->offsets || gnl->d_active) {Kokkos::fence("gpu_ngb_list_free");}
    if(gnl->row_capacity > 0 && gnl->pair_capacity > 0 && gpu_ngb_list_storage_bytes(*gnl) <= NGL_CSR_RETAIN_CAP) {
        const std::lock_guard<std::mutex> lock(g_ngl_idle_csr_mutex);
        gpu_ngb_list_free_unfenced(g_ngl_idle_csr);
        g_ngl_idle_csr = *gnl;
        *gnl = {};
    } else {
        gpu_ngb_list_free_unfenced(*gnl);
    }
}

/* Copy gnl->neighbors (DEVICE_SPACE) into a host buffer. Caller owns host_dest.
   For host-side per-source loops (radfb_local, merge_split, density.cc:868
   HYDRO_VOLUME_CORRECTIONS path, turb_powerspectra, twopoint) that index
   neighbors[] from CPU code. */
void gpu_ngb_copy_neighbors_to_host(const gpu_neighbor_list_t *gnl, int *host_dest)
{
    if(!host_dest || !gnl || gnl->total_pairs <= 0 || !gnl->neighbors) {return;}
    Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        h(host_dest, (size_t)gnl->total_pairs);
    Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        d(gnl->neighbors, (size_t)gnl->total_pairs);
    Kokkos::deep_copy(h, d);
}

#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
namespace {
template<typename T>
using HiiDeviceBuffer = Kokkos::View<T*, GIZMO_KOKKOS_DEVICE_SPACE>;

template<typename T, typename Space>
using HiiBufferSpan = Kokkos::View<T*, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

struct {
    HiiDeviceBuffer<double> src_pos, src_r2;
    HiiDeviceBuffer<int64_t> counts, out_offsets;
    HiiDeviceBuffer<uint8_t> kept_mask;
    HiiDeviceBuffer<gpu_hii_cand_t> out_cands;
    HiiDeviceBuffer<signed char> row_status;
    HiiDeviceBuffer<int> host_candidate_indices;
    Kokkos::View<HIIHostCandData*, GIZMO_KOKKOS_PINNED_HOST_SPACE> host_candidates;
    Kokkos::View<int64_t*, GIZMO_KOKKOS_PINNED_HOST_SPACE> host_offsets;
    Kokkos::View<gpu_hii_cand_t*, GIZMO_KOKKOS_PINNED_HOST_SPACE> host_cands;
    Kokkos::View<signed char*, GIZMO_KOKKOS_PINNED_HOST_SPACE> host_row_status;
    std::vector<double> host_r2;
} hii_buffers;
bool hii_buffers_in_use = false;

int gpu_ngb_filter_hii_trim_if_idle_(void)
{
    if(hii_buffers_in_use) {return 0;}
    const bool has_any = hii_buffers.src_pos.extent(0) > 0 || hii_buffers.src_r2.extent(0) > 0 ||
                         hii_buffers.counts.extent(0) > 0 || hii_buffers.out_offsets.extent(0) > 0 ||
                         hii_buffers.kept_mask.extent(0) > 0 || hii_buffers.out_cands.extent(0) > 0 ||
                         hii_buffers.row_status.extent(0) > 0 ||
                         hii_buffers.host_candidate_indices.extent(0) > 0 || hii_buffers.host_candidates.extent(0) > 0 ||
                         hii_buffers.host_offsets.extent(0) > 0 || hii_buffers.host_cands.extent(0) > 0 ||
                         hii_buffers.host_row_status.extent(0) > 0 || !hii_buffers.host_r2.empty();
    if(!has_any) {return 0;}
    Kokkos::fence("gpu_ngb_filter_hii_trim");
    hii_buffers = {};
    return 1;
}

template<typename T>
HiiBufferSpan<T, GIZMO_KOKKOS_DEVICE_SPACE>
hii_buffer_span(HiiDeviceBuffer<T>& buffer, size_t count, const char *label)
{
    if(buffer.extent(0) < count) {
        buffer = HiiDeviceBuffer<T>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), count);
    }
    return HiiBufferSpan<T, GIZMO_KOKKOS_DEVICE_SPACE>(buffer.data(), count);
}
}

HIIHostCandData *gpu_ngb_gather_hii_host_candidates(const int *indices, int n)
{
    using Exec = Kokkos::DefaultExecutionSpace;
    if constexpr (Kokkos::SpaceAccessibility<Exec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible) {
        if(!indices || n <= 0 || !gizmo_particle_storage_is_device_resident() ||
           !gizmo_gpu_memory_is_host_coherent() || gizmo_gpu_default_space_is_host()) {return nullptr;}
        if(hii_buffers.host_candidate_indices.extent(0) < (size_t)n &&
           !gizmo_device_has_room((size_t)n * sizeof(int), 0.5)) {return nullptr;}
        hii_buffers_in_use = true;
        HIIHostCandData *result = nullptr;
        try {
            auto d_indices = hii_buffer_span(hii_buffers.host_candidate_indices, n, "hii_host_candidate_indices");
            if(hii_buffers.host_candidates.extent(0) < (size_t)n) {
                hii_buffers.host_candidates = decltype(hii_buffers.host_candidates)(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "hii_host_candidates"), n);
            }
            HIIHostCandData *dst = hii_buffers.host_candidates.data();
            const particle_data *particles = P;
            const gas_cell_data *cells = CellP;
            Kokkos::deep_copy(d_indices, HiiBufferSpan<const int, Kokkos::HostSpace>(indices, n));
            Kokkos::parallel_for("hii_host_candidate_gather", Kokkos::RangePolicy<Exec, Kokkos::IndexType<int>>(0, n),
                KOKKOS_LAMBDA(int k) {
                    const int j = d_indices(k);
                    const auto& p = particles[j];
                    auto& out = dst[k];
                    out.Type = p.Type;
                    if(p.Type != 0) {return;}
                    out.Mass = p.Mass;
                    if(p.Mass <= 0) {return;}
                    out.Pos = p.Pos;
#ifdef HYDRO_MULTIFLUID_DM
                    out.FluidType = p.FluidType;
#endif
                    const auto& gas = cells[j];
                    out.Density = gas.Density;
                    out.DelayTimeHII = gas.DelayTimeHII;
#ifndef CHIMES_HII_REGIONS
                    out.InternalEnergy = gas.InternalEnergy;
                    out.InternalEnergyPred = gas.InternalEnergyPred;
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
                    out.Ne = gas.Ne;
#endif
#endif
                });
            Kokkos::fence("hii_host_candidate_gather");
            if(gizmo_gpu_check_last_error("hii_host_candidate_gather", n, 0) == 0) {result = dst;}
        } catch(const std::exception &) {
            try {Kokkos::fence("hii_host_candidate_gather_recover");}
            catch(const std::exception &) {}
        }
        hii_buffers_in_use = false;
        return result;
    }
    return nullptr;
}

void gpu_ngb_filter_hii_release(void)
{
    hii_buffers = {};
}

void gpu_ngb_filter_hii_free(gpu_hii_filtered_cands_t *out)
{
    if(!out) {return;}
    if(out->borrowed_pool) {
        hii_buffers_in_use = false;
    } else {
        std::free(out->offsets);
        std::free(out->cands);
        std::free(out->row_status);
    }
    *out = {};
}

int gpu_ngb_filter_hii_candidates(const gpu_neighbor_list_t *gnl,
                                 const struct particle_data *P_shared,
                                 const struct gas_cell_data *CellP_shared,
                                 int local_count,
                                 const double *src_pos_host,
                                 const double *src_radii_host,
                                 int num_src,
                                 double uion,
                                 gpu_hii_filtered_cands_t *out)
{
    if(!out) {return 0;}
    *out = {};
    const int64_t hii_filter_floor = step_discrete_particle_storage() ? 64 : 4096;
    if(!gnl || !gnl->offsets || !gnl->neighbors || gnl->total_pairs < hii_filter_floor ||
       num_src <= 0 || num_src != gnl->num_active || !P_shared || !CellP_shared ||
       !src_pos_host || !src_radii_host || gizmo_gpu_default_space_is_host() ||
       (!gizmo_particle_storage_is_device_resident() && !gizmo_gpu_memory_is_host_coherent()) ||
       hii_buffers_in_use) {return 0;}

    auto fallback = [&]() {
        gpu_ngb_filter_hii_free(out);
        hii_buffers_in_use = false;
        gpu_ngb_filter_hii_release();
        return 0;
    };
    const size_t nsrc = (size_t)num_src, npairs = (size_t)gnl->total_pairs;
    const size_t growth_bytes =
        (hii_buffers.src_pos.extent(0) < 3 * nsrc ? 3 * nsrc * sizeof(double) : 0) +
        (hii_buffers.src_r2.extent(0) < nsrc ? nsrc * sizeof(double) : 0) +
        (hii_buffers.counts.extent(0) < nsrc ? nsrc * sizeof(int64_t) : 0) +
        (hii_buffers.out_offsets.extent(0) < nsrc + 1 ? (nsrc + 1) * sizeof(int64_t) : 0) +
        (hii_buffers.row_status.extent(0) < nsrc ? nsrc * sizeof(signed char) : 0) +
        (hii_buffers.kept_mask.extent(0) < npairs ? npairs * sizeof(uint8_t) : 0);
    if(growth_bytes && !gizmo_device_has_room(growth_bytes, 0.5)) {return fallback();}

    struct HiiBusyGuard {
        bool& flag;
        bool release_on_exit = true;
        explicit HiiBusyGuard(bool& f) : flag(f) {flag = true;}
        ~HiiBusyGuard() {if(release_on_exit) {flag = false;}}
    } busy_guard(hii_buffers_in_use);

    const Kokkos::DefaultExecutionSpace exec;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        using Host = Kokkos::HostSpace;
        auto d_src_pos = hii_buffer_span(hii_buffers.src_pos, 3 * nsrc, "hii_src_pos");
        auto d_src_r2 = hii_buffer_span(hii_buffers.src_r2, nsrc, "hii_src_r2");
        auto d_counts = hii_buffer_span(hii_buffers.counts, nsrc, "hii_counts");
        auto d_kept_mask = hii_buffer_span(hii_buffers.kept_mask, npairs, "hii_kept_mask");
        if(hii_buffers.host_r2.size() < nsrc) {hii_buffers.host_r2.resize(nsrc);}
        for(size_t aa = 0; aa < nsrc; ++aa) {
            const double r = src_radii_host[aa];
            hii_buffers.host_r2[aa] = r * r;
        }
        Kokkos::deep_copy(exec, d_src_pos, HiiBufferSpan<const double, Host>(src_pos_host, 3 * nsrc));
        Kokkos::deep_copy(exec, d_src_r2, HiiBufferSpan<const double, Host>(hii_buffers.host_r2.data(), nsrc));

        const int64_t *offsets = gnl->offsets;
        const int *neighbors = gnl->neighbors;
        using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
        using Member = TeamPolicy::member_type;
        /* A row length fits in an int. Reserve the high bits of the reduction for
         * exceptional input that must go through the original host CSR. */
        constexpr int64_t invalid_input = int64_t{1} << 32;
        Kokkos::parallel_for("hii_filter_pack", TeamPolicy(exec, num_src, Kokkos::AUTO()),
            KOKKOS_LAMBDA(const Member& team) {
                const int aa = team.league_rank();
                const int64_t begin = offsets[aa];
                const int count = (int)(offsets[aa + 1] - begin);
                const Vec3<double> pos{d_src_pos(3 * (size_t)aa), d_src_pos(3 * (size_t)aa + 1),
                                       d_src_pos(3 * (size_t)aa + 2)};
                const double r2_exact = d_src_r2(aa);
                const double r2_check = r2_exact * (1.0 + 1.0e-12);
                int64_t kept = 0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, count),
                    [&](int k, int64_t& sum) {
                        const int64_t slot = begin + k;
                        d_kept_mask(slot) = 0;
                        const int j = neighbors[slot];
                        if(j < 0 || j >= local_count || P_shared[j].Type != 0) {return;}
                        const double mass = P_shared[j].Mass;
                        if(mass <= 0) {return;}
                        Vec3<double> dr = pos - P_shared[j].Pos;
                        nearest_xyz(dr, 1);
                        const double r2 = hii_distance_squared(dr);
                        if(!isfinite(r2)) {sum += invalid_input; return;}
                        if(r2 > r2_check) {return;}
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
                        /* The raw per-iteration sort checks even ineligible gas for non-finite density. */
                        const double rho = CellP_shared[j].Density;
                        if(!isfinite(rho)) {sum += invalid_input; return;}
#endif
                        if(r2 > r2_exact) {return;}
                        if(!hii_cell_is_eligible_and_un_ionized_impl(j, uion, P_shared, CellP_shared, mass)) {return;}
                        d_kept_mask(slot) = 1;
                        ++sum;
                    }, kept);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {d_counts(aa) = kept;});
            });

        if(hii_buffers.host_offsets.extent(0) < nsrc + 1) {
            hii_buffers.host_offsets = decltype(hii_buffers.host_offsets)(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "hii_host_offsets"), nsrc + 1);
        }
        if(hii_buffers.host_row_status.extent(0) < nsrc) {
            hii_buffers.host_row_status = decltype(hii_buffers.host_row_status)(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "hii_host_row_status"), nsrc);
        }
        auto h_counts = HiiBufferSpan<int64_t, Host>(hii_buffers.host_offsets.data(), nsrc);
        Kokkos::deep_copy(exec, h_counts, d_counts);
        exec.fence("hii_filter_counts");
        if(gizmo_gpu_check_last_error("hii_filter_pack", num_src, 0) != 0) {return fallback();}
        for(size_t aa = 0; aa < nsrc; ++aa) {
            if(h_counts(aa) >= invalid_input) {return fallback();}
        }

        int64_t total = 0;
        for(size_t aa = 0; aa < nsrc; ++aa) {
            const int64_t c = h_counts(aa);
            hii_buffers.host_offsets(aa) = total;
            total += c;
        }
        hii_buffers.host_offsets(nsrc) = total;
        out->offsets = hii_buffers.host_offsets.data();
        out->row_status = hii_buffers.host_row_status.data();
        out->borrowed_pool = 1;
        if(total == 0) {
            for(size_t aa = 0; aa < nsrc; ++aa) {out->row_status[aa] = 1;}
            busy_guard.release_on_exit = false;
            return 1;
        }

        if(hii_buffers.out_cands.extent(0) < (size_t)total &&
           !gizmo_device_has_room((size_t)total * sizeof(gpu_hii_cand_t), 0.5)) {return fallback();}
        if(hii_buffers.host_cands.extent(0) < (size_t)total) {
            hii_buffers.host_cands = decltype(hii_buffers.host_cands)(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "hii_host_cands"), (size_t)total);
        }
        out->cands = hii_buffers.host_cands.data();
        auto d_out_offsets = hii_buffer_span(hii_buffers.out_offsets, nsrc + 1, "hii_out_offsets");
        auto d_out_cands = hii_buffer_span(hii_buffers.out_cands, (size_t)total, "hii_out_cands");
        auto d_row_status = hii_buffer_span(hii_buffers.row_status, nsrc, "hii_row_status");
        Kokkos::deep_copy(exec, d_out_offsets, HiiBufferSpan<const int64_t, Host>(out->offsets, nsrc + 1));
        constexpr int HII_GPU_SORT_MAX_ROW = 512;
        Kokkos::parallel_for("hii_filter_compact", TeamPolicy(exec, num_src, Kokkos::AUTO()),
            KOKKOS_LAMBDA(const Member& team) {
                const int aa = team.league_rank();
                const int n_kept = (int)d_counts(aa);
                if(n_kept <= 0) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {d_row_status(aa) = 1;});
                    return;
                }
                const int64_t begin = offsets[aa], base = d_out_offsets(aa);
                const int count = (int)(offsets[aa + 1] - begin);
                const Vec3<double> pos{d_src_pos(3 * (size_t)aa), d_src_pos(3 * (size_t)aa + 1),
                                       d_src_pos(3 * (size_t)aa + 2)};
                Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, count),
                    [&](int k, int& prefix, bool final_pass) {
                        const int64_t slot = begin + k;
                        if(d_kept_mask(slot)) {
                            if(final_pass) {
                                const int j = neighbors[slot];
                                Vec3<double> dr = pos - P_shared[j].Pos;
                                nearest_xyz(dr, 1);
                                d_out_cands(base + prefix) = {hii_distance_squared(dr),
                                                              (double)CellP_shared[j].Density,
                                                              (double)P_shared[j].Mass, j, 0};
                            }
                            ++prefix;
                        }
                    });
                team.team_barrier();
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
                if(n_kept == 1) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {d_row_status(aa) = 1;});
                } else if(n_kept <= HII_GPU_SORT_MAX_ROW) {
                    /* Batcher odd-even mergesort (ascending compare-exchange only: exact for any n_kept). */
                    for(int p = 1; p < n_kept; p <<= 1) {
                        for(int k = p; k >= 1; k >>= 1) {
                            const int j0 = k % p;
                            const int two_k = k << 1;
                            const int two_p = p << 1;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_kept),
                                [&](int a) {
                                    if(a < j0) {return;}
                                    const int rel = a - j0;
                                    const int blk = rel / two_k;
                                    if(rel - blk * two_k >= k) {return;}
                                    const int b = a + k;
                                    if(b < n_kept && (a / two_p) == (b / two_p)) {
                                        const gpu_hii_cand_t ca = d_out_cands(base + a);
                                        const gpu_hii_cand_t cb = d_out_cands(base + b);
                                        if(ca.rho > cb.rho) {
                                            d_out_cands(base + a) = cb;
                                            d_out_cands(base + b) = ca;
                                        }
                                    }
                                });
                            team.team_barrier();
                        }
                    }
                    int has_tie = 0;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_kept - 1),
                        [&](int k, int& acc) {
                            if(d_out_cands(base + k).rho == d_out_cands(base + k + 1).rho) {acc = 1;}
                        }, Kokkos::Max<int>(has_tie));
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        d_row_status(aa) = (has_tie > 0) ? (signed char)-1 : (signed char)1;
                    });
                } else {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {d_row_status(aa) = 0;});
                }
#else
                Kokkos::single(Kokkos::PerTeam(team), [&]() {d_row_status(aa) = 1;});
#endif
            });
        Kokkos::deep_copy(exec, HiiBufferSpan<gpu_hii_cand_t, Host>(out->cands, (size_t)total), d_out_cands);
        Kokkos::deep_copy(exec, HiiBufferSpan<signed char, Host>(out->row_status, nsrc), d_row_status);
        exec.fence("hii_filter_compact_d2h");
        if(gizmo_gpu_check_last_error("hii_filter_compact", num_src, 0) != 0) {return fallback();}
        out->total_cands = total;
        busy_guard.release_on_exit = false;
        return 1;
    } catch(const std::exception &) {
        try {
            exec.fence("hii_filter_recover");
        } catch(const std::exception &) {
            gizmo_fatal_hard_exit_reviewed(90001012,
                "gpu_ngb_filter_hii_candidates: recovery fence failed; terminating without freeing in-flight buffers",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return fallback();
    }
}

#endif


bool gpu_sym_filter_active_gas(const int *ids, int count, const int **gas_ids, int *gas_count, bool *all_eligible)
{
    *gas_ids = nullptr;
    *gas_count = 0;
    *all_eligible = true;
    if(count == 0) {return true;}
    auto &pool = g_ngl_scratch_pool;
    if(!ids || pool.closed || pool.active_gas_in_use) {return false;}
    if((size_t)count > pool.active_gas_cap) {
        const size_t bytes = (size_t)count * sizeof(int);
        if(!gizmo_device_has_room(bytes, 0.35)) {return false;}
        auto *fresh = (int *)gizmo_gpu_alloc_device(bytes, "sym_active_gas");
        if(!fresh) {return false;}
        if(pool.active_gas) {gizmo_gpu_free_device_unfenced(pool.active_gas);}
        pool.active_gas = fresh;
        pool.active_gas_cap = count;
    }
    GIZMO_GPU_ENSURE_ALL_FRESH();
    using namespace particle_arena;
    auto phase = device_begin(fields(FG_GEOM), 0, "sym_filter_active_gas");
    const auto *particles = phase.p;
    int *out = pool.active_gas;
    uint64_t selected = 0;
    try {
        Kokkos::parallel_scan("sym_filter_active_gas", Kokkos::RangePolicy<>(0, count),
            KOKKOS_LAMBDA(int k, uint64_t &sum, bool final) {
                const int i = ids[k];
                if(particles[i].Type != 0) {return;}
                volatile int eligible = particles[i].Mass > 0;
                if(final && eligible) {out[(uint32_t)sum] = i;}
                sum += eligible ? 1ULL : (1ULL << 32);
            }, selected);
    } catch(...) {
        Kokkos::DefaultExecutionSpace().fence("sym_filter_active_gas_recover");
        device_end(phase);
        return false;
    }
    device_end(phase);
    if(gizmo_gpu_check_last_error("sym_filter_active_gas", count) || (uint32_t)selected > (uint32_t)count) {return false;}
    pool.active_gas_in_use = 1;
    *gas_ids = out;
    *gas_count = (int)(uint32_t)selected;
    *all_eligible = (selected >> 32) == 0;
    return true;
}

void gpu_sym_release_active_gas()
{
    g_ngl_scratch_pool.active_gas_in_use = 0;
}

/* Build a symmetric neighbor list on GPU and return it in the mymalloc-based
   neighbor_list_t format expected by gradient/hydro (declared in gpu_neighbor_list.h).
   search_radius_factor: multiplier on KernelRadius (default 1.0; >1 for TURB_DIFF_DYNAMIC).
   With try_heap, the host copy goes on the plain heap (out->on_heap = 1) instead of the
   working pool, so it can outlive the pool's last-in-first-out scope -- but only when every node
   can hold it (gizmo_node_headroom_admits) and every rank's allocation succeeds; otherwise every
   rank uses the pool, as without it.  Collective when try_heap is set. */
void gpu_build_symmetric_neighbor_list(struct particle_data *P_host, int num_total,
                                       int *active_indices, int num_active,
                                       neighbor_list_t *out,
                                       double search_radius_factor, int try_heap,
                                       gpu_neighbor_list_t *keep_device,
                                       int copy_host_neighbors, double *raw_radii_out, const int *device_active_indices)
{
    /* Use the per-step particle arena instead of a dedicated full-NumPart memcpy.
     * The arena's fast path is a no-op when valid (e.g. when gradient/hydro
     * already populated it earlier in the step), avoiding ~2.3s of redundant
     * P-copy on small-N symlist invocations.  Pass the global CellP so the
     * arena's "valid" state remains consistent across mixed P/CellP consumers. */
    gpu_particles_arena_set_site("gpu_build_symmetric_neighbor_list");
    gpu_particles_arena_acquire(num_total, P_host, CellP);
    struct particle_data *P_shared = gpu_particles_arena_P();

    /* Build GPU CSR — share gas-only SIDX with density via the step-persistent cache.
     *
     * search_radius_factor is applied to BOTH the i-side query radius and the
     * j-side kernel radius — a genuinely symmetric scaled search. This repairs
     * the j-side under-search in the shared symlist (hydro-gradient Velocity_hat
     * wide filter under TURB_DIFF_DYNAMIC).
     *
     * The query uses raw P[i].KernelRadius, matching the runner's explicit
     * fac*raw radii. The cached index keeps its original member radius policy. */
    const bool device_only = !copy_host_neighbors && keep_device && !gizmo_gpu_default_space_is_host();
    const bool canonical_query_rows = device_active_indices
        || (device_only && gizmo_particle_storage_device_reads_in_place());
    GIZMO_GPU_ENSURE_ALL_FRESH();
    gpu_neighbor_list_t gpu_nl;
    ngl_build_impl(P_shared, num_total, active_indices, num_active,
                   NGB_SEARCH_SYMMETRIC, 1, &gpu_nl, gpu_step_sidx_ptr(),
                   search_radius_factor, nullptr, nullptr, "symlist",
                   search_radius_factor, MODE_B_RADIUS_DEFAULT, -1, nullptr, keep_device != nullptr,
                   canonical_query_rows, device_active_indices, nullptr, true,
                   device_only && keep_device == &gizmo_sym_neighbor_list_device);
    if(raw_radii_out && (!canonical_query_rows || !gpu_nl.d_radii || search_radius_factor != 1.0)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, num_active))
#endif
        for(int aa = 0; aa < num_active; aa++) {
            raw_radii_out[aa] = (double)P_shared[active_indices[aa]].KernelRadius;
        }
    }


    out->num_active = num_active;
    out->total_pairs = gpu_nl.total_pairs;
    out->on_heap = 0;
    out->offsets = NULL;
    out->neighbors = NULL;
    if(device_only) {
        gpu_ngb_list_free(keep_device);
        *keep_device = gpu_nl;
        return;
    }
    const size_t offsets_bytes = (size_t)(num_active + 1) * sizeof(int64_t);
    const size_t neighbors_bytes = (size_t)(gpu_nl.total_pairs > 0 ? gpu_nl.total_pairs : 1) * sizeof(int);
    /* What keeping costs in all: this list plus the active-index array that is kept with it. */
    const long long kept_bytes = (long long)(offsets_bytes + neighbors_bytes) + (long long)(num_active > 0 ? num_active : 1) * (long long)sizeof(int);
    if(try_heap && gizmo_node_headroom_admits(kept_bytes)) {
        out->offsets = (int64_t *) malloc(offsets_bytes);
        out->neighbors = (int *) malloc(neighbors_bytes);
        int got = (out->offsets && out->neighbors) ? 1 : 0, all_got = 0;
        MPI_Allreduce(&got, &all_got, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(all_got) {out->on_heap = 1; gizmo_kept_list_grow((long long)(offsets_bytes + neighbors_bytes)); gizmo_kept_list_note_refused(0);}
        else {free(out->offsets); free(out->neighbors); out->offsets = NULL; out->neighbors = NULL; gizmo_kept_list_note_refused(kept_bytes);}
    } else if(try_heap) {gizmo_kept_list_note_refused(kept_bytes);}
    if(!out->on_heap) {
        out->offsets = (int64_t *) mymalloc("ngb_offsets", offsets_bytes);
        out->neighbors = (int *) mymalloc("ngb_neighbors", neighbors_bytes);
    }
    /* gpu_nl.offsets is SharedSpace (UVM) → host memcpy is fine.
     * gpu_nl.neighbors is DEVICE_SPACE (CudaSpace/HIPSpace) → must use staged D2H copy. */
    memcpy(out->offsets, gpu_nl.offsets, (size_t)(num_active + 1) * sizeof(int64_t));
    if(gpu_nl.total_pairs > 0) {
        if(!gizmo_gpu_copy_from_device_staged(out->neighbors, gpu_nl.neighbors,
                                              (size_t)gpu_nl.total_pairs * sizeof(int))) {
            /* Staged D2H already drained the stream and requested controlled stop 90009001;
             * release the heap neighbors block with zero fallback allocation and debit its full
             * kept-list ledger charge immediately (free_neighbor_list skips debit when NULL). */
            if(out->on_heap) {
                free(out->neighbors);
                out->neighbors = NULL;
                gizmo_kept_list_grow(-(long long)neighbors_bytes);
            }
            memset(out->offsets, 0, (size_t)(num_active + 1) * sizeof(int64_t));
            out->total_pairs = 0;
            gpu_ngb_list_free(&gpu_nl);
            if(keep_device) {gpu_ngb_list_free(keep_device);}
            return;
        }
    }


    /* Keep the device list for the caller, or free it (the kept gas index is not the list's).
     * Arena is intentionally not released — subsequent gradient/hydro callers
     * benefit from the fast-path skip. */
    if(keep_device) {
        gpu_ngb_list_free(keep_device);
        *keep_device = gpu_nl;
    } else {
        gpu_ngb_list_free(&gpu_nl);
    }

}


/* Cross-type variant: i-side is the caller's active_indices (any type), j-side
   is filtered by j_type_bitmask. Caller supplies per-active search radii (so
   e.g. KernelRadiusDM or AGS_Hsml can be used instead of P[i].KernelRadius).
   Returns a neighbor_list_t in the mymalloc format, same as the symmetric
   variant — consumers look identical. */
void gpu_build_cross_type_neighbor_list(struct particle_data *P_host, int num_total,
                                        int *i_active_indices, int num_active,
                                        const double *i_search_radii_host,
                                        int j_type_bitmask, int search_mode,
                                        neighbor_list_t *out)
{
    gpu_build_cross_type_neighbor_list(P_host, num_total, i_active_indices, num_active, i_search_radii_host,
                                       j_type_bitmask, search_mode, out, NULL, -1, NULL);
}

void gpu_build_cross_type_neighbor_list(struct particle_data *P_host, int num_total,
                                        int *i_active_indices, int num_active,
                                        const double *i_search_radii_host,
                                        int j_type_bitmask, int search_mode,
                                        neighbor_list_t *out,
                                        gpu_spatial_index_t *cached_idx,
                                        int64_t max_pairs,
                                        int *fit_sources)
{
    /* The caller's own array (group finding), searched where its particles stand; the particle arena describes
     * the particle storage and is left pointing there. */
    gpu_neighbor_list_t gpu_nl;
    ngl_build_impl(P_host, num_total, i_active_indices, num_active,
                   search_mode, j_type_bitmask, &gpu_nl, cached_idx,
                   1.0 /* search_radius_factor */, i_search_radii_host, NULL, "xtype",
                   1.0,
                   (search_mode == NGB_SEARCH_SYMMETRIC) ? MODE_B_RADIUS_LEGACY_KERNEL_ALLTYPES : MODE_B_RADIUS_DEFAULT,
                   max_pairs, fit_sources);

    /* Copy CSR into mymalloc neighbor_list_t */
    out->num_active = num_active;
    out->total_pairs = gpu_nl.total_pairs;
    out->on_heap = 0;
    out->offsets = (int64_t *) mymalloc("ngb_offsets", (size_t)(num_active + 1) * sizeof(int64_t));
    out->neighbors = (int *) mymalloc("ngb_neighbors", (size_t)(gpu_nl.total_pairs > 0 ? gpu_nl.total_pairs : 1) * sizeof(int));
    /* See gpu_build_symmetric_neighbor_list for why neighbors needs deep_copy. */
    memcpy(out->offsets, gpu_nl.offsets, (size_t)(num_active + 1) * sizeof(int64_t));
    if(gpu_nl.total_pairs > 0) {
        if(!gizmo_gpu_copy_from_device_staged(out->neighbors, gpu_nl.neighbors,
                                              (size_t)gpu_nl.total_pairs * sizeof(int))) {
            memset(out->offsets, 0, (size_t)(num_active + 1) * sizeof(int64_t));
            out->total_pairs = 0;
            gpu_ngb_list_free(&gpu_nl);
            return;
        }
    }

    /* Free GPU temporaries. */
    gpu_ngb_list_free(&gpu_nl);
}


/* ===================================================================== */
/* Device receiver traversal for request-driven ghost discovery.          */
/* ===================================================================== */
/* The supply-rank half: each received envelope carries a peer's query plus the
 * start nodes that peer's walk reached in THIS rank's tree, and the answer is
 * the set of local particles the query admits.  This is the device form of
 * mode_b_walk_from_start_nodes: it finds the particles that may be neighbours once
 * drifted, and both backends hand those to the same accept
 * (gx_send_set_accept_rows), which drifts them and keeps the exact set.
 *
 * The one-way walk uses the certified-current SoA geometry. The symmetric
 * walk gathers the current or predicted box length and per-mask radius band
 * from the canonical nodes once, then uses the SoA's centres and links. Both
 * walks stage compact leaf records before starting the batched traversal. */

/* Per-leaf staged record.  `type` is negative for a particle the receiver can never
 * send -- no mass, or not in the supply pool -- so the kernel tests one integer where
 * the host tests three conditions across two arrays.  `pos` is where the particle is
 * once drifted to the current time, and `half_width` how far from there it can be
 * along any axis (particle_motion_envelope). `motion` distinguishes a current
 * point, a bounded stale position, and an unbounded one. */
struct gx_recv_leaf_t {
    double pos[3];
    double half_width;
    double h;               /* policy radius, or its after-drift bound */
    int    type;
    int    motion;
};

struct GxRecvNodeBounds {
    MyFloat len;
    MyFloat hmax;           /* max per-type band over the supply mask, before scaling */
};

/* The same read-only node prediction as mode_b_predict_node_bounds. The
 * canonical length, clock and bands are read together, including host lazy
 * drifts that may not have published a new SoA length. */
KOKKOS_INLINE_FUNCTION
static GxRecvNodeBounds gx_recv_predict_node(const struct NODE &node, const struct extNODE &ext,
                                             unsigned int supply_mask, integertime ti_now,
                                             const struct DriftKickTableView &tables, double max_kr)
{
    const bool stale = node.Ti_current != ti_now;
    const double dt = stale ? get_drift_factor_impl(node.Ti_current, ti_now, 1.0, &tables) : 0.0;
    GxRecvNodeBounds bounds{node.len, 0};
    if(stale) {bounds.len = (MyFloat)((double)node.len + TREE_NODE_WIDENING_DELTA((double)ext.vmax, dt));}
    int invalid = 0;
    for(int t = 0; t < 6; t++) {
        if(!(supply_mask & (1u << t))) {continue;}
        MyFloat h = ext.hmax_per_type[t];
        if(stale) {
            if(!(h >= 0)) {invalid = 1; h = (MyFloat)max_kr;}
#ifdef GENERAL_RELATIVITY
            else if(t == 0 && h > 0) {h = (MyFloat)max_kr;}
#endif
            else if(h > 0) {h = (MyFloat)aggregate_radius_bound((double)h, (double)ext.divVmax, dt, max_kr, &invalid);}
        }
        if(h > bounds.hmax) {bounds.hmax = h;}
    }
    if(invalid) {bounds.hmax = -1;}
    return bounds;
}

/* The leaf half of the receiver walk: record a locally-owned particle that may be a
 * neighbour of the query once drifted to the current time: kept if the box round the
 * position the drift will give it reaches the query sphere; one whose motion cannot be bounded is kept.  This is
 * discovery only -- the candidates go to gx_send_set_accept_rows, which drifts them
 * and makes the exact decision -- so the walk may over-include but never decides.
 *
 * Candidates past `cap` are counted but not written, so the caller can re-run the
 * row against a buffer sized to the true count. */
/* File-scope SoA node-bound provider for gx_recv_node_bounds_soa (NVCC sm_100 hygiene). */
struct GxRecvSoaNodeProvider {
    const MyFloat     *len_soa;
    const integertime *ti_soa;
    const MyGravFloat *vmax_soa;
    const MyGravFloat *hmax_soa;
    const MyGravFloat *divv_soa;
    integertime        ti_now;
    struct DriftKickTableView tables;
    double             max_kr;
    bool               pad_fp32;

    KOKKOS_INLINE_FUNCTION GxRecvNodeBounds get(int kn) const {
        const integertime nti = ti_soa[kn];
        const bool stale = (nti != ti_now);
        const double dt = stale ? get_drift_factor_impl(nti, ti_now, 1.0, &tables) : 0.0;
        return eval(kn, stale, dt);
    }

    KOKKOS_INLINE_FUNCTION GxRecvNodeBounds get_cached(int kn, integertime &last_ti, double &last_dt) const {
        const integertime nti = ti_soa[kn];
        const bool stale = (nti != ti_now);
        double dt = 0.0;
        if(stale) {
            if(nti != last_ti) {
                last_dt = get_drift_factor_impl(nti, ti_now, 1.0, &tables);
                last_ti = nti;
            }
            dt = last_dt;
        }
        return eval(kn, stale, dt);
    }

    KOKKOS_INLINE_FUNCTION GxRecvNodeBounds eval(int kn, bool stale, double dt) const {
        GxRecvNodeBounds bounds{len_soa[kn], 0};
        if(stale) {bounds.len = (MyFloat)((double)len_soa[kn] + TREE_NODE_WIDENING_DELTA((double)vmax_soa[kn], dt));}
        double h = (double)hmax_soa[kn];
        if(pad_fp32 && h > 0.0) {h *= (1.0 + 1.0e-6);}
        int invalid = 0;
        if(stale) {
            if(!(h >= 0.0)) {invalid = 1; h = max_kr;}
            else if(h > 0.0) {h = aggregate_radius_bound(h, (double)divv_soa[kn], dt, max_kr, &invalid);}
        }
        bounds.hmax = invalid ? (MyFloat)-1 : (MyFloat)h;
        return bounds;
    }
};

KOKKOS_INLINE_FUNCTION
static struct gx_recv_leaf_t gx_recv_symmetric_leaf(int j, const struct particle_data *pp, const struct gas_cell_data *cell,
                                                    unsigned int supply_mask, integertime ti_now,
                                                    const struct DriftKickTableView &tables,
                                                    mode_b_radius_policy_t radius_policy,
                                                    double j_radius_scale, double safety_factor,
                                                    double growth, double min_kr);

struct GxRecvLazySoa {
    bool enabled = false;
    GxRecvSoaNodeProvider np_soa{};
    const struct particle_data *pp = nullptr;
    const struct gas_cell_data *cell = nullptr;
    mode_b_radius_policy_t radius_policy = MODE_B_RADIUS_DEFAULT;
    double j_radius_scale = 1.0;
    double safety_factor = 1.0;
    double growth = 1.0;
    double min_kr = 0.0;

    KOKKOS_INLINE_FUNCTION
    struct gx_recv_leaf_t get_leaf(int j, unsigned int supply_mask) const {
        return gx_recv_symmetric_leaf(j, pp, cell, supply_mask, np_soa.ti_now, np_soa.tables, radius_policy,
                                      j_radius_scale, safety_factor, growth, min_kr);
    }
};

struct GxRecvCandidates {
    const struct gx_recv_leaf_t *leaves;
    unsigned int supply_mask;
    bool symmetric;
    int         *out;
    int          cap;
    int          n_found;
    int         *has_undrifted;
    GxRecvLazySoa lazy;

    KOKKOS_INLINE_FUNCTION
    void visit(int j, double qx, double qy, double qz, double reach)
    {
        const struct gx_recv_leaf_t lf = leaves ? leaves[j] : lazy.get_leaf(j, supply_mask);
        if(lf.type < 0) {return;}
        if(!(supply_mask & (1u << lf.type))) {return;}
        int keep = 1;
        if(symmetric && lf.h > reach) {reach = lf.h;}
        if(symmetric && lf.motion == PARTICLE_MOTION_CURRENT) {
            const double q[3] = {qx, qy, qz};
            /* Keep boundary candidates when device and host round the distance differently. */
            const double reach_with_slack = reach + motion_envelope_test_slack(lf.pos, q, reach);
            double dx = lf.pos[0] - qx, dy = lf.pos[1] - qy, dz = lf.pos[2] - qz;
            NEAREST_XYZ(dx, dy, dz, 1);
            keep = dx*dx + dy*dy + dz*dz < reach_with_slack * reach_with_slack;
        } else if(lf.motion != PARTICLE_MOTION_UNBOUNDED) {
            const double q[3] = {qx, qy, qz};
            const double hw = lf.half_width + motion_envelope_test_slack(lf.pos, q, reach);
            keep = gx_boxpair_overlap_wrap_and_test(lf.pos[0] - qx, lf.pos[1] - qy, lf.pos[2] - qz,
                                                    hw, hw, hw, reach, reach * reach);
        }
        if(keep) {
            if(has_undrifted && lf.motion != PARTICLE_MOTION_CURRENT) {
                Kokkos::atomic_store(has_undrifted, 1);
            }
            if(n_found < cap) {out[n_found] = j;}
            n_found++;
        }
    }
};

/* The shared traversal takes one opening radius for the whole row. Symmetric
 * resume uses a separate opening radius at every node and the query radius
 * again at the leaf. The index classes and start-node checks are the same as
 * gx_device_tree_walk and the host resume walk. */
KOKKOS_INLINE_FUNCTION
static void gx_recv_walk_symmetric(const struct gx_export_envelope_t &env, const GxDeviceTreeView &tree,
                                   const GxRecvNodeBounds *node_bounds, int n_local_nodes, int n_topleaves,
                                   double j_reach_scale, GxRecvCandidates &emit, int *anomaly)
{
    integertime last_node_ti = emit.lazy.np_soa.ti_now;
    double last_dt_widen = 0.0;
    for(int k = 0; k < env.n_nodes; k++) {
        const int start = env.nodes[k];
        const GxStartNode cls = gx_classify_start_node(start, tree);
        if(cls == GxStartNode::EndOfList) {break;}
        if(cls == GxStartNode::Skip) {continue;}
        if(cls == GxStartNode::Malformed || start - tree.node_base >= n_local_nodes) {
            Kokkos::atomic_store(anomaly, GX_WALK_ANOMALY_MALFORMED_TREE);
            return;
        }
        int no = tree.node_nextnode[start - tree.node_base];
        while(no >= 0) {
            if(no < tree.particle_slots) {
                if(no < tree.local_particle_slots) {emit.visit(no, env.pos[0], env.pos[1], env.pos[2], env.h);}
                no = tree.nextnode_aux[no];
                continue;
            }
            if(no >= tree.pseudo_start && no - tree.pseudo_start < n_topleaves) {
                no = tree.nextnode_aux[tree.particle_slots + (no - tree.pseudo_start)];
                continue;
            }
            const int kn = no - tree.node_base;
            /* Foreign children are skipped below. Any other route into foreign slots is malformed. */
            if(kn < 0 || kn >= n_local_nodes) {
                Kokkos::atomic_store(anomaly, GX_WALK_ANOMALY_MALFORMED_TREE);
                return;
            }
            const unsigned int bits = tree.node_bitflags[kn];
            if(bits & (1u << BITFLAG_TOPLEVEL)) {break;}
            const int sibling = tree.node_sibling[kn];
            if(emit.supply_mask && tree.type_mask_trusted && !(NODE_TYPE_PRESENCE(bits) & emit.supply_mask)) {
                no = sibling;
                continue;
            }
            const GxRecvNodeBounds bounds = node_bounds
                ? node_bounds[kn]
                : emit.lazy.np_soa.get_cached(kn, last_node_ti, last_dt_widen);
            if(bounds.hmax < 0) {
                Kokkos::atomic_store(anomaly, GX_WALK_ANOMALY_MALFORMED_TREE);
                return;
            }
            const double node_h = (double)bounds.hmax * j_reach_scale;
            const double reach = (node_h > env.h) ? node_h : env.h;
            const double hw = 0.5 * (double)bounds.len;
            const Vec3<MyFloat> &center = tree.node_center[kn];
            const int child = tree.node_nextnode[kn];
            const bool foreign_child = child >= tree.foreign_base && child < tree.pseudo_start;
            const int do_open = gx_extended_overlap_wrap_and_test((double)center[0] - env.pos[0],
                                   (double)center[1] - env.pos[1], (double)center[2] - env.pos[2], hw, hw, hw, reach);
            no = (do_open && !foreign_child) ? child : sibling;
        }
    }
}

/* One envelope's traversal.  Returns the number of candidates, writing the first
 * `cap` of them to `out` (the caller re-runs with the true count when a row
 * overflows its scratch slot).  Mirrors mode_b_walk_impl's three index classes
 * exactly; see mesh/mode_b_local_walker.cc for the host original.
 *
 * `anomaly` reports malformed tree data, such as an index in the gap between
 * the particle slots and the node base. The caller stops the run instead of
 * accepting a truncated envelope. */
KOKKOS_INLINE_FUNCTION
static int gx_recv_walk_one(const struct gx_export_envelope_t &env,
                            const GxDeviceTreeView &tree, unsigned int supply_mask,
                            const GxRecvNodeBounds *node_bounds, int n_local_nodes, int n_topleaves,
                            double j_reach_scale,
                            const struct gx_recv_leaf_t *leaves,
                            int *anomaly, int *has_undrifted, int *out, int cap,
                            const GxRecvLazySoa &lazy = GxRecvLazySoa{})
{
    const bool is_sym = (node_bounds != nullptr) || lazy.enabled;
    GxRecvCandidates emit{leaves, supply_mask, is_sym, out, cap, 0, has_undrifted, lazy};
    if(is_sym) {
        gx_recv_walk_symmetric(env, tree, node_bounds, n_local_nodes, n_topleaves, j_reach_scale, emit, anomaly);
    }
    else {gx_device_tree_walk(env, tree, emit, anomaly, supply_mask);}
    return emit.n_found;
}

/* Envelopes are processed in fixed-size batches, and each batch's accepted pairs
 * are emitted through one buffer of a fixed size, so neither the scratch nor the
 * output footprint is set by however many envelopes arrived or how many pairs
 * they admit.  Rows are independent and the answer is a set, so splitting
 * changes nothing about the result. */
static const long GX_RECV_BATCH  = 65536;  /* envelopes per walk launch */
static const int  GX_RECV_STRIDE = 512;    /* per-row scratch slots before a re-walk */

/* Persistent grow-only device workspace for gx_device_receiver_walk (eliminates per-call
 * hipMalloc/hipFree across symmetric corridor & oneway receiver discovery; trimmed at reclaim/shutdown). */
struct GxRecvDevicePool {
    struct gx_recv_leaf_t       *leaf_d        = nullptr;
    size_t                       leaf_cap      = 0;
    GxRecvNodeBounds            *node_bounds_d = nullptr;
    size_t                       node_cap      = 0;
    int                         *j_to_pool_d   = nullptr;
    size_t                       j2p_cap       = 0;
    uint64_t                     j2p_epoch     = 0;
    const int                   *j2p_host_ptr  = nullptr;
    int                          j2p_num_local = 0;
    int                          j2p_num_pool  = 0;
    struct gx_export_envelope_t *env_d         = nullptr;
    int                         *env_peer_d    = nullptr;
    int                         *scratch_d     = nullptr;
    int                         *counts_d      = nullptr;
    int64_t                     *offsets_d     = nullptr;
    size_t                       batch_cap     = 0;
    int                         *pairs_d       = nullptr;
    uint64_t                    *keys_d        = nullptr;
    uint64_t                    *uniq_keys_d   = nullptr;
    size_t                       pair_cap      = 0;
    uint64_t                    *resident_keys_d = nullptr;
    size_t                       resident_keys_cap = 0;
    int64_t                     *subpass_d     = nullptr;
    int                         *env_displs_d  = nullptr;
    int                         *env_displs_pin = nullptr;
    size_t                       env_displs_cap = 0;
    int                         *behind_pin    = nullptr;
    size_t                       behind_pin_cap = 0;
    uint64_t                    *fast_status_d = nullptr;   /* [0]=anom,[1]=undr,[2]=emit_cnt,[3]=emit_ovf */
    uint64_t                    *fast_status_pin = nullptr; /* [0..3] pinned readback */
    uint64_t                    *emit_hash_d   = nullptr;   /* 4-probe L2 open-address dedup filter for resident_keys */
    uint32_t                     emit_hash_gen = 0;         /* 16-bit generation tag [1..65535]; 0 forces full clear */
    uint32_t                    *behind_seen_d = nullptr;   /* generation-stamped capture-time behind dedup */
    size_t                       behind_seen_cap = 0;
    uint32_t                     behind_seen_gen = 0;
    int                         *behind_cnt_pin = nullptr;  /* 1-int pinned readback for behind_uniq_cnt */
    int                         *send_slots_d[2] = {nullptr, nullptr};
    size_t                       send_slots_cap[2] = {0, 0};
    bool                         send_slots_busy[2] = {false, false};
    int                         *flags_d       = nullptr; /* [0]=anomaly, [1]=has_undrifted, [2]=unmapped, [3]=outside_extent, [4]=behind_uniq_cnt */
    bool                         in_use        = false;
    bool                         growing       = false;

    static constexpr size_t kFastStatusWords = 4u;
    static constexpr size_t kSendSlotsPoolMaxElems = 4ULL * 1024ULL * 1024ULL; /* 16 MiB per ping-pong slot */
    static constexpr size_t kEmitHashSize = 32768u; /* 256 KiB open-address L2 dedup table (power of 2) */
    static constexpr size_t kRetainBytes = 512ULL * 1024ULL * 1024ULL;

    size_t device_bytes() const {
        return leaf_cap * sizeof(struct gx_recv_leaf_t)
             + node_cap * sizeof(GxRecvNodeBounds)
             + j2p_cap * sizeof(int)
             + batch_cap * (sizeof(struct gx_export_envelope_t) + sizeof(int) * (2u + (size_t)GX_RECV_STRIDE) + sizeof(int64_t))
             + pair_cap * (sizeof(int) + 2u * sizeof(uint64_t))
             + resident_keys_cap * sizeof(uint64_t)
             + env_displs_cap * sizeof(int)
             + (fast_status_d ? kFastStatusWords * sizeof(uint64_t) : 0u)
             + (emit_hash_d ? kEmitHashSize * sizeof(uint64_t) : 0u)
             + behind_seen_cap * sizeof(uint32_t)
             + (send_slots_cap[0] + send_slots_cap[1]) * sizeof(int)
             + (subpass_d ? 3u * sizeof(int64_t) : 0u)
             + (flags_d ? 5u * sizeof(int) : 0u);
    }

    int *acquire_send_slots(size_t need) {
        if(need == 0) {need = 1;}
        if(need <= kSendSlotsPoolMaxElems) {
            for(int s = 0; s < 2; ++s) {
                if(send_slots_busy[s]) {continue;}
                if(send_slots_cap[s] < need) {
                    const size_t grow = std::min(kSendSlotsPoolMaxElems, std::max<size_t>(need + (need >> 2), 2048u));
                    if(send_slots_d[s]) {
                        Kokkos::fence("gx_recv_send_slots_grow");
                        gizmo_gpu_free_device_unfenced(send_slots_d[s]);
                        send_slots_d[s] = nullptr;
                        send_slots_cap[s] = 0;
                    }
                    send_slots_d[s] = (int *)gizmo_gpu_alloc_device(grow * sizeof(int), "gx_resident_send_slots_pool");
                    if(!send_slots_d[s]) {return nullptr;}
                    send_slots_cap[s] = grow;
                }
                send_slots_busy[s] = true;
                return send_slots_d[s];
            }
        }
        return (int *)gizmo_gpu_alloc_device(need * sizeof(int), "gx_resident_send_slots");
    }

    void release_send_slots(int *ptr) {
        if(!ptr) {return;}
        for(int s = 0; s < 2; ++s) {
            if(send_slots_d[s] == ptr) {
                send_slots_busy[s] = false;
                return;
            }
        }
        gizmo_gpu_free_device_unfenced(ptr);
    }

    void release() {
        const bool free_s0 = (send_slots_d[0] && !send_slots_busy[0]);
        const bool free_s1 = (send_slots_d[1] && !send_slots_busy[1]);
        if(leaf_d || node_bounds_d || j_to_pool_d || env_d || env_peer_d || scratch_d || counts_d || offsets_d ||
           pairs_d || keys_d || uniq_keys_d || resident_keys_d || subpass_d || env_displs_d || flags_d ||
           fast_status_d || emit_hash_d || behind_seen_d || free_s0 || free_s1) {
            Kokkos::fence("gx_recv_pool_release");
        }
        if(leaf_d)          {gizmo_gpu_free_device_unfenced(leaf_d);          leaf_d = nullptr;}
        if(node_bounds_d)   {gizmo_gpu_free_device_unfenced(node_bounds_d);   node_bounds_d = nullptr;}
        if(j_to_pool_d)     {gizmo_gpu_free_device_unfenced(j_to_pool_d);     j_to_pool_d = nullptr;}
        if(env_d)           {gizmo_gpu_free_device_unfenced(env_d);           env_d = nullptr;}
        if(env_peer_d)      {gizmo_gpu_free_device_unfenced(env_peer_d);      env_peer_d = nullptr;}
        if(scratch_d)       {gizmo_gpu_free_device_unfenced(scratch_d);       scratch_d = nullptr;}
        if(counts_d)        {gizmo_gpu_free_device_unfenced(counts_d);        counts_d = nullptr;}
        if(offsets_d)       {gizmo_gpu_free_device_unfenced(offsets_d);       offsets_d = nullptr;}
        if(pairs_d)         {gizmo_gpu_free_device_unfenced(pairs_d);         pairs_d = nullptr;}
        if(keys_d)          {gizmo_gpu_free_device_unfenced(keys_d);          keys_d = nullptr;}
        if(uniq_keys_d)     {gizmo_gpu_free_device_unfenced(uniq_keys_d);     uniq_keys_d = nullptr;}
        if(resident_keys_d) {gizmo_gpu_free_device_unfenced(resident_keys_d); resident_keys_d = nullptr;}
        if(subpass_d)       {gizmo_gpu_free_device_unfenced(subpass_d);       subpass_d = nullptr;}
        if(env_displs_d)    {gizmo_gpu_free_device_unfenced(env_displs_d);    env_displs_d = nullptr;}
        if(env_displs_pin)  {gizmo_gpu_free_pinned_host(env_displs_pin);      env_displs_pin = nullptr;}
        if(behind_pin)      {gizmo_gpu_free_pinned_host(behind_pin);          behind_pin = nullptr; behind_pin_cap = 0;}
        if(fast_status_d)   {gizmo_gpu_free_device_unfenced(fast_status_d);   fast_status_d = nullptr;}
        if(fast_status_pin) {gizmo_gpu_free_pinned_host(fast_status_pin);     fast_status_pin = nullptr;}
        if(emit_hash_d)     {gizmo_gpu_free_device_unfenced(emit_hash_d);     emit_hash_d = nullptr; emit_hash_gen = 0;}
        if(behind_seen_d)   {gizmo_gpu_free_device_unfenced(behind_seen_d);   behind_seen_d = nullptr; behind_seen_cap = 0; behind_seen_gen = 0;}
        if(behind_cnt_pin)  {gizmo_gpu_free_pinned_host(behind_cnt_pin);      behind_cnt_pin = nullptr;}
        if(flags_d)         {gizmo_gpu_free_device_unfenced(flags_d);         flags_d = nullptr;}
        if(free_s0)         {gizmo_gpu_free_device_unfenced(send_slots_d[0]); send_slots_d[0] = nullptr; send_slots_cap[0] = 0;}
        if(free_s1)         {gizmo_gpu_free_device_unfenced(send_slots_d[1]); send_slots_d[1] = nullptr; send_slots_cap[1] = 0;}
        leaf_cap = node_cap = j2p_cap = batch_cap = pair_cap = resident_keys_cap = env_displs_cap = 0;
        j2p_epoch = 0; j2p_host_ptr = nullptr; j2p_num_local = 0; j2p_num_pool = 0;
    }

    bool ensure_fast_status() {
        struct RecvGrowGuard {
            bool &flag;
            explicit RecvGrowGuard(bool &f) : flag(f) {flag = true;}
            ~RecvGrowGuard() {flag = false;}
        } grow_guard(growing);
        if(!fast_status_d) {
            fast_status_d = (uint64_t *) gizmo_gpu_alloc_device(kFastStatusWords * sizeof(uint64_t), "gx_recv_fast_status");
            if(!fast_status_d) {return false;}
        }
        if(!fast_status_pin) {
            fast_status_pin = (uint64_t *) gizmo_gpu_alloc_pinned_host(4u * sizeof(uint64_t), "gx_recv_fast_status_pin");
            if(!fast_status_pin) {return false;}
        }
        if(!behind_cnt_pin) {
            behind_cnt_pin = (int *) gizmo_gpu_alloc_pinned_host(sizeof(int), "gx_recv_behind_cnt_pin");
        }
        if(!emit_hash_d && device_bytes() + kEmitHashSize * sizeof(uint64_t) <= kRetainBytes
           && gizmo_device_has_room(kEmitHashSize * sizeof(uint64_t), 0.25)) {
            emit_hash_d = (uint64_t *) gizmo_gpu_alloc_device(kEmitHashSize * sizeof(uint64_t), "gx_recv_emit_hash");
            emit_hash_gen = 0;
        }
        return true;
    }

    bool ensure_behind_seen(size_t need_seen, const Kokkos::DefaultExecutionSpace &exec) {
        if(need_seen == 0) {return false;}
        struct RecvGrowGuard {
            bool &flag;
            explicit RecvGrowGuard(bool &f) : flag(f) {flag = true;}
            ~RecvGrowGuard() {flag = false;}
        } grow_guard(growing);
        using UmDevU32 = Kokkos::View<uint32_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        if(!behind_seen_d || behind_seen_cap < need_seen) {
            const size_t grow = need_seen + (need_seen >> 3);
            const size_t add_bytes = grow * sizeof(uint32_t);
            const size_t proj_bytes = device_bytes() - behind_seen_cap * sizeof(uint32_t) + add_bytes;
            if(proj_bytes > kRetainBytes || !gizmo_device_has_room(add_bytes, 0.25)) {return false;}
            if(behind_seen_d) {
                Kokkos::fence("gx_recv_behind_seen_grow");
                gizmo_gpu_free_device_unfenced(behind_seen_d);
                behind_seen_d = nullptr;
                behind_seen_cap = 0;
                behind_seen_gen = 0;
            }
            behind_seen_d = (uint32_t *) gizmo_gpu_alloc_device(grow * sizeof(uint32_t), "gx_recv_behind_seen");
            if(!behind_seen_d) {return false;}
            behind_seen_cap = grow;
            Kokkos::deep_copy(exec, UmDevU32(behind_seen_d, behind_seen_cap), (uint32_t)0);
            behind_seen_gen = 0;
        }
        if(++behind_seen_gen == 0u) {
            Kokkos::deep_copy(exec, UmDevU32(behind_seen_d, behind_seen_cap), (uint32_t)0);
            behind_seen_gen = 1u;
        }
        return true;
    }

    bool ensure_resident(size_t need_rkeys, size_t need_tasks) {
        struct RecvGrowGuard {
            bool &flag;
            explicit RecvGrowGuard(bool &f) : flag(f) {flag = true;}
            ~RecvGrowGuard() {flag = false;}
        } grow_guard(growing);
        if(!subpass_d) {
            subpass_d = (int64_t *) gizmo_gpu_alloc_device(3u * sizeof(int64_t), "gx_recv_subpass");
            if(!subpass_d) {return false;}
        }
        if(resident_keys_cap < need_rkeys) {
            if(resident_keys_d) {
                Kokkos::fence("gx_recv_rkeys_grow");
                gizmo_gpu_free_device_unfenced(resident_keys_d);
                resident_keys_d = nullptr; resident_keys_cap = 0;
            }
            resident_keys_d = (uint64_t *) gizmo_gpu_alloc_device(need_rkeys * sizeof(uint64_t), "gx_recv_resident_keys");
            if(!resident_keys_d) {return false;}
            resident_keys_cap = need_rkeys;
        }
        /* [0..n_tasks-1]=counts/displs, [nt]=anomaly, [nt+1]=n_unique (or -1 sentinel), [nt+2]=outside_extent,
         * [nt+3]=behind_uniq_cnt, [nt+4]=fast_emit, [nt+5]=ovf_flag. */
        const size_t need_words = need_tasks + 6u;
        if(env_displs_cap < need_words) {
            if(env_displs_d || env_displs_pin) {
                Kokkos::fence("gx_recv_displs_grow");
                if(env_displs_d)   {gizmo_gpu_free_device_unfenced(env_displs_d); env_displs_d = nullptr;}
                if(env_displs_pin) {gizmo_gpu_free_pinned_host(env_displs_pin);   env_displs_pin = nullptr;}
                env_displs_cap = 0;
            }
            env_displs_d   = (int *) gizmo_gpu_alloc_device(need_words * sizeof(int), "gx_recv_envelope_displs");
            env_displs_pin = env_displs_d ? (int *) gizmo_gpu_alloc_pinned_host(need_words * sizeof(int), "gx_recv_envelope_displs_pin") : nullptr;
            if(!env_displs_pin) {
                if(env_displs_d) {gizmo_gpu_free_device_unfenced(env_displs_d); env_displs_d = nullptr;}
                return false;
            }
            env_displs_cap = need_words;
        }
        if(behind_pin_cap < 2049u) {
            if(behind_pin) {
                Kokkos::fence("gx_recv_behind_pin_grow");
                gizmo_gpu_free_pinned_host(behind_pin);
                behind_pin = nullptr;
                behind_pin_cap = 0;
            }
            behind_pin = (int *) gizmo_gpu_alloc_pinned_host(2049u * sizeof(int), "gx_recv_behind_pin");
            if(!behind_pin) {return false;}
            behind_pin_cap = 2049u;
        }
        return true;
    }

    bool ensure(size_t need_leaf, size_t need_node, size_t need_j2p, size_t need_batch, size_t need_pair) {
        if(in_use || growing) {return false;}
        struct RecvGrowGuard {
            bool &flag;
            explicit RecvGrowGuard(bool &f) : flag(f) {flag = true;}
            ~RecvGrowGuard() {flag = false;}
        } grow_guard(growing);
        if(!flags_d) {
            flags_d = (int *) gizmo_gpu_alloc_device(5u * sizeof(int), "gx_recv_flags");
            if(!flags_d) {return false;}
        }
        const bool grow_leaf = need_leaf > 0 && leaf_cap < need_leaf;
        const bool grow_node = need_node > 0 && node_cap < need_node;
        const bool grow_j2p = need_j2p > 0 && j2p_cap < need_j2p;
        const bool grow_batch = batch_cap < need_batch;
        const bool grow_pair = pair_cap < need_pair;
        if((grow_leaf && leaf_d) || (grow_node && node_bounds_d) || (grow_j2p && j_to_pool_d) ||
           (grow_batch && env_d) || (grow_pair && pairs_d)) {Kokkos::fence("gx_recv_pool_grow");}
        if(need_leaf > 0 && leaf_cap < need_leaf) {
            if(leaf_d) {gizmo_gpu_free_device_unfenced(leaf_d); leaf_d = nullptr; leaf_cap = 0;}
            const size_t grow = need_leaf + (need_leaf >> 3);
            leaf_d = (struct gx_recv_leaf_t *) gizmo_gpu_alloc_device(grow * sizeof(struct gx_recv_leaf_t), "gx_recv_leaf");
            if(!leaf_d) {return false;}
            leaf_cap = grow;
        }
        if(need_node > 0 && node_cap < need_node) {
            if(node_bounds_d) {gizmo_gpu_free_device_unfenced(node_bounds_d); node_bounds_d = nullptr; node_cap = 0;}
            const size_t grow = need_node + (need_node >> 3);
            node_bounds_d = (GxRecvNodeBounds *) gizmo_gpu_alloc_device(grow * sizeof(GxRecvNodeBounds), "gx_recv_node_bounds");
            if(!node_bounds_d) {return false;}
            node_cap = grow;
        }
        if(need_j2p > 0 && j2p_cap < need_j2p) {
            if(j_to_pool_d) {gizmo_gpu_free_device_unfenced(j_to_pool_d); j_to_pool_d = nullptr; j2p_cap = 0;}
            j2p_epoch = 0; j2p_host_ptr = nullptr; j2p_num_local = 0; j2p_num_pool = 0;
            const size_t grow = need_j2p + (need_j2p >> 3);
            j_to_pool_d = (int *) gizmo_gpu_alloc_device(grow * sizeof(int), "gx_recv_j2p");
            if(!j_to_pool_d) {return false;}
            j2p_cap = grow;
        }
        if(batch_cap < need_batch) {
            if(env_d) {
                gizmo_gpu_free_device_unfenced(env_d); gizmo_gpu_free_device_unfenced(env_peer_d);
                gizmo_gpu_free_device_unfenced(scratch_d); gizmo_gpu_free_device_unfenced(counts_d); gizmo_gpu_free_device_unfenced(offsets_d);
                env_d = nullptr; env_peer_d = scratch_d = counts_d = nullptr; offsets_d = nullptr; batch_cap = 0;
            }
            env_d      = (struct gx_export_envelope_t *) gizmo_gpu_alloc_device(need_batch * sizeof(struct gx_export_envelope_t), "gx_recv_env");
            env_peer_d = env_d      ? (int *)     gizmo_gpu_alloc_device(need_batch * sizeof(int), "gx_recv_env_peer") : nullptr;
            scratch_d  = env_peer_d ? (int *)     gizmo_gpu_alloc_device(need_batch * (size_t)GX_RECV_STRIDE * sizeof(int), "gx_recv_scratch") : nullptr;
            counts_d   = scratch_d  ? (int *)     gizmo_gpu_alloc_device(need_batch * sizeof(int), "gx_recv_counts") : nullptr;
            offsets_d  = counts_d   ? (int64_t *) gizmo_gpu_alloc_device(need_batch * sizeof(int64_t), "gx_recv_offsets") : nullptr;
            if(!offsets_d) {
                if(counts_d)   {gizmo_gpu_free_device_unfenced(counts_d);   counts_d = nullptr;}
                if(scratch_d)  {gizmo_gpu_free_device_unfenced(scratch_d);  scratch_d = nullptr;}
                if(env_peer_d) {gizmo_gpu_free_device_unfenced(env_peer_d); env_peer_d = nullptr;}
                if(env_d)      {gizmo_gpu_free_device_unfenced(env_d);      env_d = nullptr;}
                return false;
            }
            batch_cap = need_batch;
        }
        if(pair_cap < need_pair) {
            if(pairs_d) {
                gizmo_gpu_free_device_unfenced(pairs_d); gizmo_gpu_free_device_unfenced(keys_d); gizmo_gpu_free_device_unfenced(uniq_keys_d);
                pairs_d = nullptr; keys_d = uniq_keys_d = nullptr; pair_cap = 0;
            }
            pairs_d     = (int *)      gizmo_gpu_alloc_device(need_pair * sizeof(int),      "gx_recv_pairs");
            keys_d      = pairs_d ? (uint64_t *) gizmo_gpu_alloc_device(need_pair * sizeof(uint64_t), "gx_recv_keys") : nullptr;
            uniq_keys_d = keys_d  ? (uint64_t *) gizmo_gpu_alloc_device(need_pair * sizeof(uint64_t), "gx_recv_uniq_keys") : nullptr;
            if(!uniq_keys_d) {
                if(keys_d)  {gizmo_gpu_free_device_unfenced(keys_d);  keys_d = nullptr;}
                if(pairs_d) {gizmo_gpu_free_device_unfenced(pairs_d); pairs_d = nullptr;}
                return false;
            }
            pair_cap = need_pair;
        }
        return true;
    }
};
static GxRecvDevicePool g_gx_recv_pool;
static constexpr size_t GX_RECV_POOL_RETAIN_BYTES = 512ULL * 1024ULL * 1024ULL;
static int g_gx_receiver_last_diag = GX_RECEIVER_DIAG_OTHER;
static long long g_gx_recv_chain_ok = 0;
static long long g_gx_recv_chain_sort_fb = 0;
static long long g_gx_recv_chain_ovf = 0;
static long long g_gx_recv_chain_non_chain = 0;

int gx_device_receiver_last_diag(void) { return g_gx_receiver_last_diag; }

void gx_device_receiver_chain_stats(long long *ok, long long *sort_fb, long long *ovf, long long *non_chain)
{
    if(ok) {*ok = g_gx_recv_chain_ok;}
    if(sort_fb) {*sort_fb = g_gx_recv_chain_sort_fb;}
    if(ovf) {*ovf = g_gx_recv_chain_ovf;}
    if(non_chain) {*non_chain = g_gx_recv_chain_non_chain;}
}

extern "C" int gx_device_receiver_pool_trim_if_idle(void)
{
    if(g_gx_recv_pool.in_use || g_gx_recv_pool.growing || g_gx_recv_pool.device_bytes() == 0) {return 0;}
    g_gx_recv_pool.release();
    return 1;
}

/* Describe this rank's tree to the device walk, or say why it cannot be
 * described.  Returns 0 with `out` filled, or 1 with `out` untouched.
 *
 * Every caller of the device traversal needs the same answer to the same two
 * questions -- is there a mirror, and does it cover everything a walk can reach
 * -- and the index arithmetic that separates the three index classes is the same
 * arithmetic in every case.  Written once, because a second copy would be a
 * second place for the class boundaries to be got wrong, and a walk that reads
 * one boundary wrong does not fail, it answers short.
 *
 * `local_particle_slots` is the CALLER's, and it is the one thing here that is
 * genuinely per-caller: a walk answering for this rank alone passes the owned
 * count, while one meant to see imported ghosts too passes the full slot count.
 * See mesh/device_tree_walk.h.
 *
 * What this does NOT decide is whether the geometry is CURRENT.  That is a
 * policy question -- who is expected to have drifted the nodes, and what to do
 * when nobody has -- and the answer differs by caller, so each one settles it at
 * its own site rather than inheriting a rule written for another. */
static int gx_device_tree_view_build_impl(struct GxDeviceTreeView *out, int local_particle_slots,
                                         const char *caller, bool widen_on_open)
{
    /* A tree mirror is required, and it exists whenever a tree does: the build
     * pipeline that fills it runs inside force_treebuild, which every
     * configuration performs because neighbour search needs the tree. */
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->center || !soa->len || !soa->sibling || !soa->nextnode ||
       !soa->bitflags || !soa->nextnode_aux ||
       All.TreeNodeIndexBase <= 0 || Numnodestree <= 0) {
        if(caller) {
            static int reported = 0;
            if(!reported) {
                reported = 1;
                printf("%s: task %d has no usable tree mirror; answering on the host\n",
                       caller, ThisTask);
                fflush(stdout);
            }
        }
        return 1;
    }

    const int tree_base     = All.TreeNodeIndexBase;
    const int tree_slots    = All.TreeParticleSlots;
    const int node_capacity = gpu_gravity_tree_capacity();
    const int foreign_base  = tree_base + MaxNodes;
    const int pseudo_start  = tree_base + MaxNodes + MaxForeignNodes;
    /* The walk may reach any foreign node that was installed, so the mirror has to
     * cover the foreign slots that have storage behind them -- AllocatedForeignNodes,
     * this rank's own reserved or imported extent, which is what the mirror is sized to.  NOT
     * MaxForeignNodes: that is the shared INDEX ceiling used above to place the
     * pseudo-particle region, it is the worst rank's import rather than this one's,
     * and no node is ever installed in the gap between the two, so nothing points
     * there.  Testing the ceiling would decline on every rank whose import is
     * smaller than the largest, which is nearly all of them.  A short mirror is a
     * precondition failure, not a malformed tree: decline, and the host answers --
     * but say so, because a run that quietly answered everything on the host would
     * otherwise look exactly like a run where the device did the work (passing a
     * null `caller` makes the decline silent for read-only peeks).  This says
     * nothing about whether the geometry is current; that is the caller's. */
    if(node_capacity < MaxNodes + AllocatedForeignNodes ||
       soa->nextnode_aux_size < tree_slots + NTopleaves) {
        if(caller) {
            static int reported = 0;
            if(!reported) {
                reported = 1;
                printf("%s: task %d tree mirror covers %d nodes and %d particle links, short of the %d nodes and %d links the walk can reach; answering on the host\n",
                       caller, ThisTask, node_capacity, soa->nextnode_aux_size,
                       MaxNodes + AllocatedForeignNodes, tree_slots + NTopleaves);
                fflush(stdout);
            }
        }
        return 1;
    }

    /* WIDEN-ON-OPEN inputs (landing 4). The walk re-bounds each node it opens from
       the pair (len, node_ti) plus vmax, instead of requiring a sweep to have
       advanced every node first. Left null if the mirror does not carry them, in
       which case the walk opens on the stored length alone. */
    out->node_vmax            = soa->vmax;
    out->node_ti              = soa->node_ti;
    out->ti_now               = All.Ti_Current;
    out->drift_tables_ok      = 0;
    if(widen_on_open) {
        gx_walk_drift_tables_refresh();
        out->drift_tables_ok = g_walk_drift_tables_ok;
        if(g_walk_drift_tables_ok) {out->drift_tables = g_walk_drift_tables;}
    }
    out->node_center          = soa->center;
    out->node_len             = soa->len;
    out->node_sibling         = soa->sibling;
    out->node_nextnode        = soa->nextnode;
    out->node_bitflags        = soa->bitflags;
    out->nextnode_aux         = soa->nextnode_aux;
    out->node_base            = tree_base;
    out->particle_slots       = tree_slots;
    out->local_particle_slots = local_particle_slots;
    out->node_capacity        = node_capacity;
    out->foreign_base         = foreign_base;
    out->pseudo_start         = pseudo_start;
    out->n_topleaves          = NTopleaves;
    out->type_mask_trusted    = TypePresenceMaskTrusted;
    return 0;
}

int gx_device_tree_view_build(struct GxDeviceTreeView *out, int local_particle_slots, const char *caller)
{
    return gx_device_tree_view_build_impl(out, local_particle_slots, caller, /*widen_on_open=*/true);
}

/* ---- The touched-set workspace ------------------------------------------
 *
 * Rank-local and persistent, so a call that reaches a thousand leaves pays for a
 * thousand rather than for the whole rank.  The contract is in the header; what
 * follows is the storage and the three operations that use it.
 *
 * The generation stamp is the same one the Mode A neighbour-list hook uses a few
 * hundred lines above (`pool_seen` / `pool_seen_gen`) -- allocated once, never
 * cleared, a wrap re-zeroing it -- moved onto the device because the recorder is
 * a kernel.  Nothing scans it: entries are touched only for leaves a walk
 * actually reaches, which is what keeps this inside the rule that a step with a
 * handful of active particles does no work proportional to the rank. */
static struct GxTouchedSet g_touched_set;

/* Lifecycle faults, counted per rank.  A caller that is permanently declining to its own safe
 * route, or a retire that found work nobody drained, is otherwise indistinguishable from the
 * mechanism simply working. */
static long long g_touched_refused_epochs  = 0;
static long long g_touched_retire_faults   = 0;
/* Whether this epoch's claims have already been waited for.  A consume fences; retire needs to
 * know so it does not fence a second time on every successful call. */
static int       g_touched_consumed_this_epoch = 0;

/* The mass verdicts (GX_MASS_VERDICT_NONE) live in device memory, beside the touched set and with
 * its lifetime, because every visit of a fused device walk may read one.  They are cleared only when
 * allocated and when the generation wraps; a new generation retires every verdict in O(1). */
static void touched_mass_verdict_clear(void)
{
    if(!g_touched_set.mass_verdict) {return;}
    unsigned int *verdict = g_touched_set.mass_verdict;
    Kokkos::parallel_for("touched_mass_verdict_clear", Kokkos::RangePolicy<>(0, g_touched_set.capacity),
                         KOKKOS_LAMBDA(int k) {verdict[k] = 0u;});
    Kokkos::fence();
}

static void touched_mass_verdict_free(void)
{
    if(g_touched_set.mass_verdict) {gizmo_gpu_free_device_unfenced(g_touched_set.mass_verdict);}
    g_touched_set.mass_verdict = nullptr;
}

int gx_touched_set_ensure(int local_particle_slots)
{
    if(local_particle_slots <= 0) {return 1;}
    if(g_touched_set.capacity >= local_particle_slots && g_touched_set.seen) {return 0;}
    /* Never free or reset the workspace while an epoch is actively held. */
    if(g_touched_set.owner != GX_TOUCHED_OWNER_NONE) {g_touched_refused_epochs++; return 1;}

    /* Reallocation is for capacity only: per-epoch generation advancement in
     * gx_touched_set_begin_epoch_owned() already invalidates older stamps across
     * spawns/re-indexing within existing capacity, while reallocation re-zeroes
     * the new storage and resets gen to 0. */
    /* Ordering, not cleanup -- the same rule gpu_spatial_index_free states above:
       kokkos_free does not synchronize, so releasing storage a kernel may still
       be reading is a use-after-free. The recording kernels are fenced by
       drift_and_mark before this is ever reached, but the fence belongs WITH the
       release so no future caller has to know that. Skipped when there is
       nothing to release. */
    if(g_touched_set.seen || g_touched_set.list || g_touched_set.counter || g_touched_set.mass_verdict) {Kokkos::fence();}
    if(g_touched_set.seen)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_touched_set.seen);}
    if(g_touched_set.list)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_touched_set.list);}
    if(g_touched_set.counter) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_touched_set.counter);}
    touched_mass_verdict_free();
    g_touched_set = GxTouchedSet{};

    /* Reserve small bounded spawn-growth headroom (capped at All.MaxPart and gated
     * against the dynamic HBM cap, falling back to exact local_particle_slots under
     * memory pressure) so modest post-producer sink/wind/star spawns do not immediately
     * force recorder reallocation or warm-call capacity refusal. */
    const int max_cap = (All.MaxPart > local_particle_slots) ? All.MaxPart : local_particle_slots;
    const int slack = (local_particle_slots / 64 > 256) ? (local_particle_slots / 64) : 256;
    int alloc_slots = (local_particle_slots <= max_cap - slack) ? (local_particle_slots + slack) : max_cap;
    if(alloc_slots > local_particle_slots) {
        /* Account for shared seen/list plus power-of-two allocator rounding on device mass_verdict. */
        const size_t pad_need = (size_t)alloc_slots * (sizeof(unsigned int) + sizeof(int) + 2u * sizeof(unsigned int))
                              + sizeof(int) + 64u;
        if(!gizmo_device_has_room(pad_need, 0.5)) {alloc_slots = local_particle_slots;}
    }

    auto alloc_touched_shared = [&](int slots, unsigned int *&s_out, int *&l_out, int *&c_out) -> bool {
        s_out = (unsigned int *) ngl_alloc_shared((size_t)slots * sizeof(unsigned int), "touched_set_seen");
        l_out = (int *)          ngl_alloc_shared((size_t)slots * sizeof(int),          "touched_set_list");
        c_out = (int *)          ngl_alloc_shared(sizeof(int),                          "touched_set_counter");
        if(s_out && l_out && c_out) {return true;}
        if(s_out) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_out); s_out = nullptr;}
        if(l_out) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(l_out); l_out = nullptr;}
        if(c_out) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(c_out); c_out = nullptr;}
        return false;
    };

    unsigned int *seen = nullptr;
    int *list = nullptr;
    int *counter = nullptr;
    if(!alloc_touched_shared(alloc_slots, seen, list, counter)) {
        if(alloc_slots == local_particle_slots || !alloc_touched_shared(local_particle_slots, seen, list, counter)) {
            return 1;
        }
        alloc_slots = local_particle_slots;
    }
    for(int k = 0; k < alloc_slots; k++) {seen[k] = 0u;}
    *counter = 0;

    g_touched_set.seen     = seen;
    g_touched_set.list     = list;
    g_touched_set.counter  = counter;
    g_touched_set.capacity = alloc_slots;
    g_touched_set.gen      = 0u;

    /* The verdicts only save reads, so a rank that cannot hold them answers the same without them and
     * nothing needs to decline.  Said once, because the walk is then slower on a host-linked GPU. */
    g_touched_set.mass_verdict = (unsigned int *) ngl_alloc_device((size_t)alloc_slots * sizeof(unsigned int), "ngl_mass_verdict");
    if(!g_touched_set.mass_verdict) {
        static int reported = 0;
        if(!reported) {
            reported = 1;
            printf("touched set: task %d could not hold the mass verdicts for %d local particles; fused walks read Mass from the particle records at every visit\n",
                   ThisTask, alloc_slots);
            fflush(stdout);
        }
    }
    touched_mass_verdict_clear();
    return 0;
}

/* Each fault owns its latch.  One shared latch let the first report -- typically the benign
 * "another phase still holds it" refusal -- silence the serious one for the rest of the run,
 * so a recorder retired with claims nobody consumed could pass unmentioned. */
static void touched_report_once_(int *latch, const char *what)
{
    if(!latch || *latch) {return;}
    *latch = 1;
    printf("touched set: task %d: %s\n", ThisTask, what);
    fflush(stdout);
}

/* Open an epoch for `owner`.  Returns 0 when the recorder is now this owner's, nonzero when it
 * could not be handed over -- and a refusal leaves the generation, the cursor and the owner
 * exactly as they were, because the whole point is not to disturb whoever still holds them.
 *
 * THE ADMISSION CONDITION IS THAT NOBODY HOLDS THE RECORDER, and nothing else.  The cursor
 * cannot serve: a consume resets it while the generation deliberately lives on across the
 * remaining passes of the same call, so a zero cursor mid-call means "this pass is drained",
 * never "the recorder is free".  Admitting on a zero cursor would let a second owner take the
 * generation between two passes of a live call, and the first owner's next claim would then
 * arrive out of phase -- which is why the holder, not the cursor, is the question.
 *
 * ⚠ A refusal is NOT self-healing.  The generation is deliberately not advanced, so the
 * previous epoch's stamps still stand and the particles carrying them can no longer re-enter
 * the list.  Every caller therefore has to ACT on a refusal -- the fused walk declines the
 * whole call collectively -- and none of them may
 * proceed as if the epoch had opened. */
int gx_touched_set_begin_epoch_owned(int owner)
{
    if(!g_touched_set.seen || !g_touched_set.list || !g_touched_set.counter) {
        g_touched_refused_epochs++;
        return 1;
    }
    if(g_touched_set.owner != GX_TOUCHED_OWNER_NONE) {
        g_touched_refused_epochs++;
        static int latch_busy = 0;
        touched_report_once_(&latch_busy,
                             "an epoch was requested while another phase still held the recorder; "
                             "the requester takes its own fallback");
        return 1;
    }
    /* Zero is the never-claimed value, so a wrap has to skip it AND clear the
     * stamps -- otherwise a slot still carrying the old maximum would read as
     * claimed by the new generation and its particle would silently go
     * undrifted.  The generation wraps below GX_MASS_VERDICT_NONE, the bit a
     * mass verdict uses to say "no mass", and the verdicts are cleared with the
     * rest for the same reason. */
    if(++g_touched_set.gen >= GX_MASS_VERDICT_NONE) {
        for(int k = 0; k < g_touched_set.capacity; k++) {g_touched_set.seen[k] = 0u;}
        touched_mass_verdict_clear();
        g_touched_set.gen = 1u;
    }
    *g_touched_set.counter = 0;
    g_touched_set.owner    = owner;
    g_touched_consumed_this_epoch = 0;
    Kokkos::memory_fence();   /* the epoch is open before any claim in it is visible */
    return 0;
}

/* The fused walk's entry point.  It holds the recorder for its whole call, across every
 * discovery pass, and retires at the end of that call.  It reports rather than swallows,
 * because its caller (the walk preparation) already has the collective decline that a
 * refusal needs. */
int gx_touched_set_begin_call(void)
{
    return gx_touched_set_begin_epoch_owned(GX_TOUCHED_OWNER_FUSED_WALK);
}

/* End an epoch.  MUST be called after the owner's last consume, which is also what fences the
 * recording kernel -- retiring with a kernel still in flight would leave claims arriving into
 * an epoch that no longer exists.
 *
 * Both faults are loud.  Retiring someone else's epoch means two phases disagree about who is
 * running, and returning quietly would leave the real holder's epoch closed underneath it.  A
 * nonzero cursor means claims were recorded and never drained, i.e. particles the walk reached
 * were never drifted -- the silent staleness this recorder exists to prevent, so it is
 * reported rather than cleared quietly. */
void gx_touched_set_retire(int owner)
{
    if(g_touched_set.owner != owner) {
        g_touched_retire_faults++;
        static int latch_wrong_owner = 0;
        touched_report_once_(&latch_wrong_owner, "a phase tried to retire a recorder epoch it does not hold");
        return;
    }
    /* Wait for the recording kernel before reading the cursor -- but only when nothing else
     * already has.  A consume fences, so after one the cursor is readable and a second wait
     * would be a host-side device synchronize on the critical path of every fused call.  It is
     * the path with NO consume that the check below exists for, and there nothing has waited,
     * so reading the cursor would report the epoch clean whenever the kernel's writes were
     * merely not visible yet -- blind in exactly the case it is for.  A full fence, not a
     * memory fence: the kernel may still be running, so ordering the accesses is not enough. */
    if(!g_touched_consumed_this_epoch) {Kokkos::fence();}
    if(g_touched_set.counter && *g_touched_set.counter != 0) {
        g_touched_retire_faults++;
        static int latch_undrained = 0;
        touched_report_once_(&latch_undrained,
                             "a recorder epoch retired with claims nobody consumed; "
                             "the particles they name were never drifted");
        *g_touched_set.counter = 0;
    }
    g_touched_set.owner = GX_TOUCHED_OWNER_NONE;
    Kokkos::memory_fence();   /* the epoch is closed before the next one can open */
}

long long gx_touched_set_refused_epochs(void) {return g_touched_refused_epochs;}
long long gx_touched_set_retire_faults(void)  {return g_touched_retire_faults;}

struct GxTouchedSet gx_touched_set_view(void) {return g_touched_set;}

/* Mode D's persistent pinned staging (see gpu_neighbor_list.h).  Pinning is paid once:
   page-locking is far too slow to repeat per call (about half a second for 3 GB on Frontier). */
static char *gx_mode_d_staging_base = NULL;
static int   gx_mode_d_staging_refused = 0;
/* The exchange's copy queue, made with the staging and kept with it: its own stream on a device backend, so staging copies
   proceed beside the evaluation's work; the default instance on a host backend. */
static Kokkos::DefaultExecutionSpace *gx_mode_d_copy_instance = NULL;
/* The exchange's evaluation queue, made with the copy queue, and the completion event of each evaluation buffer. */
static Kokkos::DefaultExecutionSpace *gx_mode_d_eval_instance = NULL;
static GizmoGpuEvent gx_mode_d_eval_events[MODE_D_EVAL_EVENTS];
static GizmoGpuEvent gx_mode_d_copy_events[MODE_D_COPY_EVENTS];
static size_t gx_mode_d_staging_slab_sz = 0;

void gx_mode_d_staging_init_slab_bytes(void)
{
    if(gx_mode_d_staging_slab_sz != 0) {return;}
#if defined(KOKKOS_ENABLE_HIP)
    const int local_coh = 1; /* Frontier schedules segments with 32 MiB slabs. */
#else
    const int local_coh = gizmo_gpu_memory_is_host_coherent() ? 1 : 0;
#endif
    int global_coh = local_coh;
    if(NTask > 1) {
        MPI_Allreduce(&local_coh, &global_coh, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    }
    gx_mode_d_staging_slab_sz = global_coh
        ? GX_MODE_D_STAGING_SLAB_BYTES_COHERENT
        : GX_MODE_D_STAGING_SLAB_BYTES_DISCRETE;
}

size_t gx_mode_d_staging_slab_bytes(void)
{
    if(gx_mode_d_staging_slab_sz == 0) {
#if defined(KOKKOS_ENABLE_HIP)
        return GX_MODE_D_STAGING_SLAB_BYTES_COHERENT;
#else
        return gizmo_gpu_memory_is_host_coherent()
            ? GX_MODE_D_STAGING_SLAB_BYTES_COHERENT
            : GX_MODE_D_STAGING_SLAB_BYTES_DISCRETE;
#endif
    }
    return gx_mode_d_staging_slab_sz;
}

size_t gx_mode_d_staging_bytes(void)
{
    return gx_mode_d_staging_slab_bytes() * (size_t) GX_MODE_D_STAGING_SLABS_PER_ROLE * (size_t) GX_MODE_D_STAGING_ROLES;
}

size_t gx_mode_d_staging_max_message_bytes(void)
{
    return gx_mode_d_staging_slab_bytes() / 4;
}

int gx_mode_d_staging_acquire(void)
{
    if(gx_mode_d_staging_base) {return 0;}
    if(gx_mode_d_staging_refused) {return 1;}
    const size_t slab_bytes = gx_mode_d_staging_slab_bytes();
    const size_t total_bytes = slab_bytes * (size_t) GX_MODE_D_STAGING_SLABS_PER_ROLE * (size_t) GX_MODE_D_STAGING_ROLES;
    const size_t alloc_bytes = total_bytes + 64;
    gx_mode_d_staging_base = (char *) gizmo_gpu_alloc_pinned_host(alloc_bytes, "ngl_moded_staging");
    if(!gx_mode_d_staging_base) {return 1;}
    gx_mode_d_staging_slab_sz = slab_bytes;
    gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, (long long) alloc_bytes);
    try {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        const auto instances = Kokkos::Experimental::partition_space(Kokkos::DefaultExecutionSpace(), 1, 1);
        gx_mode_d_copy_instance = new Kokkos::DefaultExecutionSpace(instances[0]);
        gx_mode_d_eval_instance = new Kokkos::DefaultExecutionSpace(instances[1]);
#else
        gx_mode_d_copy_instance = new Kokkos::DefaultExecutionSpace();
        gx_mode_d_eval_instance = new Kokkos::DefaultExecutionSpace();
#endif
    } catch(...) {delete gx_mode_d_copy_instance; gx_mode_d_copy_instance = NULL; gx_mode_d_eval_instance = NULL;}
    if(gx_mode_d_copy_instance && gx_mode_d_eval_instance) {
        timing_breakdown_register_instance(*gx_mode_d_copy_instance);
        timing_breakdown_register_instance(*gx_mode_d_eval_instance);
    }
    int events_made = 0, copy_events_made = 0;
    if(gx_mode_d_copy_instance && gx_mode_d_eval_instance) {
        for(; events_made < MODE_D_EVAL_EVENTS; events_made++) {if(gx_mode_d_eval_events[events_made].create() != 0) {break;}}
        if(events_made == MODE_D_EVAL_EVENTS) {
            for(; copy_events_made < MODE_D_COPY_EVENTS; copy_events_made++) {if(gx_mode_d_copy_events[copy_events_made].create() != 0) {break;}}
        }
    }
    if(events_made < MODE_D_EVAL_EVENTS || copy_events_made < MODE_D_COPY_EVENTS) {
        for(int k = 0; k < copy_events_made; k++) {gx_mode_d_copy_events[k].destroy();}
        for(int k = 0; k < events_made; k++) {gx_mode_d_eval_events[k].destroy();}
        delete gx_mode_d_copy_instance; gx_mode_d_copy_instance = NULL;
        delete gx_mode_d_eval_instance; gx_mode_d_eval_instance = NULL;
        gizmo_gpu_free_pinned_host(gx_mode_d_staging_base); gx_mode_d_staging_base = NULL;
        gx_mode_d_staging_slab_sz = 0;
        gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long) alloc_bytes); return 1;
    }
    *(int *)(gx_mode_d_staging_base + total_bytes) = 0;
    return 0;
}

const Kokkos::DefaultExecutionSpace &gx_mode_d_copy_space(void) {return *gx_mode_d_copy_instance;}
const Kokkos::DefaultExecutionSpace &gx_mode_d_eval_space(void) {return *gx_mode_d_eval_instance;}
GizmoGpuEvent &gx_mode_d_eval_event(int k) {return gx_mode_d_eval_events[k];}
GizmoGpuEvent &gx_mode_d_copy_event(int role, int slot) {return gx_mode_d_copy_events[role * GX_MODE_D_SLOTS_PER_ROLE + slot];}
GizmoGpuEvent &gx_mode_d_batch_fill_event(int batch) {return gx_mode_d_copy_events[GX_MODE_D_STAGING_ROLES * GX_MODE_D_SLOTS_PER_ROLE + batch];}
int *gx_mode_d_walk_word_host(void) {return gx_mode_d_staging_base ? (int *)(gx_mode_d_staging_base + gx_mode_d_staging_bytes()) : NULL;}

void gx_mode_d_staging_mark_unavailable(void)
{
    gx_mode_d_staging_release();
    gx_mode_d_staging_refused = 1;
}

int gx_mode_d_staging_unavailable(void) {return gx_mode_d_staging_refused;}

char *gx_mode_d_staging_slab(int role, int which)
{
    if(!gx_mode_d_staging_base) {return NULL;}
    return gx_mode_d_staging_base + ((size_t) role * GX_MODE_D_STAGING_SLABS_PER_ROLE + (size_t) which) * gx_mode_d_staging_slab_bytes();
}

void gx_mode_d_staging_release(void)
{
    if(!gx_mode_d_staging_base) {return;}
    const size_t alloc_bytes = gx_mode_d_staging_bytes() + 64;
    Kokkos::fence("gx_mode_d_staging_release");   /* copies from or into it may still be enqueued */
    for(int k = 0; k < MODE_D_COPY_EVENTS; k++) {gx_mode_d_copy_events[k].destroy();}
    for(int k = 0; k < MODE_D_EVAL_EVENTS; k++) {gx_mode_d_eval_events[k].destroy();}
    delete gx_mode_d_copy_instance; gx_mode_d_copy_instance = NULL;
    delete gx_mode_d_eval_instance; gx_mode_d_eval_instance = NULL;
    gizmo_gpu_free_pinned_host(gx_mode_d_staging_base);
    gx_mode_d_staging_base = NULL;
    gx_mode_d_staging_slab_sz = 0;
    gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long) alloc_bytes);
}

/* The top-leaf map (see gpu_neighbor_list.h): one device array per tree, built on first use after a build. */
static int *gx_top_leaf_map       = NULL;
static int  gx_top_leaf_map_cap   = 0;   /* entries allocated */
static int  gx_top_leaf_map_span  = 0;   /* entries describing the current tree */
static int  gx_top_leaf_map_built = 0;   /* describes the current tree */
static long gx_top_leaf_map_tree_gen = -1; /* treebuild generation that built gx_top_leaf_map */
static uint64_t gx_top_leaf_map_dni_seq = 0; /* monotonic DomainNodeIndex upload seq consumed by gx_top_leaf_map */
static int  gx_top_leaf_map_given_up = 0;   /* refused or discarded for the current tree */

void gx_top_leaf_map_release(void)
{
    if(gx_top_leaf_map) {Kokkos::fence("gx_top_leaf_map_release"); gizmo_gpu_free_device_unfenced(gx_top_leaf_map);}
    gx_top_leaf_map = NULL; gx_top_leaf_map_cap = 0; gx_top_leaf_map_span = 0; gx_top_leaf_map_built = 0;
    gx_top_leaf_map_tree_gen = -1;
    gx_top_leaf_map_dni_seq = 0;
}

void gx_top_leaf_map_tree_rebuilt(void)
{
    gx_top_leaf_map_built = 0;
    gx_top_leaf_map_tree_gen = -1;
    gx_top_leaf_map_dni_seq = 0;
    gx_top_leaf_map_given_up = 0;
}

void gx_top_leaf_map_discard_for_tree(void)
{
    gx_top_leaf_map_release();
    gx_top_leaf_map_given_up = 1;
}

static KOKKOS_INLINE_FUNCTION
int gx_top_leaf_valid_offset(int node, int owner, int node_base, int span, int ntask, const unsigned int *flags)
{
    if(node < node_base || node - node_base >= span || owner < 0 || owner >= ntask) {return -1;}
    const int off = node - node_base;
    const unsigned int bits = flags[off];
    return ((bits & (1u << BITFLAG_TOPLEVEL)) && !(bits & (1u << BITFLAG_INTERNAL_TOPLEVEL))) ? off : -1;
}

int gx_top_leaf_map_acquire(const struct GxDeviceTreeView *tree, struct GxTopLeafMapView *out)
{
    *out = GxTopLeafMapView{};
    if(gx_top_leaf_map_given_up) {return GX_TOP_LEAF_MAP_REFUSED;}
    const int *dni = gpu_peano_walk_domain_node_index(), *dtask = gpu_peano_walk_domain_task();
    const int n_leaves = NTopleaves;
    if(!dni || !dtask || n_leaves <= 0) {return GX_TOP_LEAF_MAP_MALFORMED;}
    if(!gx_top_leaf_map_built) {
        uint64_t dni_seq = 0;
        (void)gpu_peano_walk_domain_node_index_current(&dni_seq);
        const int node_base = tree->node_base, ntask = NTask;
        const unsigned int *flags = tree->node_bitflags;
        /* The top-tree skeleton occupies the first NTopnodes local slots, before
         * either builder inserts particles. Use its extent to clear the map and
         * check the device mirror's indices, flags and owners in the fill itself. */
        const int span = NTopnodes;
        if(span < n_leaves || span > tree->node_capacity) {return GX_TOP_LEAF_MAP_MALFORMED;}
        if(span > gx_top_leaf_map_cap) {
            gx_top_leaf_map_release();
            gx_top_leaf_map = (int *) gizmo_gpu_alloc_device((size_t) span * sizeof(int), "ngl_moded_top_leaf_map");
            if(!gx_top_leaf_map) {
                /* Malformed topology takes precedence over a storage refusal.
                 * On OOM, still check what the fill would have checked before inserting. */
                int malformed = 0;
                Kokkos::parallel_reduce("gx_top_leaf_map_validate_oom", Kokkos::RangePolicy<>(0, n_leaves),
                    KOKKOS_LAMBDA(int i, int &bad) {
                        if(gx_top_leaf_valid_offset(dni[i], dtask[i], node_base, span, ntask, flags) < 0) {bad = 1;}
                    }, Kokkos::Max<int>(malformed));
                if(malformed > 0) {return GX_TOP_LEAF_MAP_MALFORMED;}
                gx_top_leaf_map_given_up = 1;
                return GX_TOP_LEAF_MAP_REFUSED;
            }
            gx_top_leaf_map_cap = span;
        }
        gx_top_leaf_map_span = span;
        int *map = gx_top_leaf_map;
        Kokkos::parallel_for("gx_top_leaf_map_clear", Kokkos::RangePolicy<>(0, span), KOKKOS_LAMBDA(int k) {map[k] = -1;});
        int malformed = 0;
        Kokkos::parallel_reduce("gx_top_leaf_map_validate_fill", Kokkos::RangePolicy<>(0, n_leaves), KOKKOS_LAMBDA(int i, int &bad) {
            const int off = gx_top_leaf_valid_offset(dni[i], dtask[i], node_base, span, ntask, flags);
            if(off < 0 || Kokkos::atomic_compare_exchange(&map[off], -1, i) != -1) {bad = 1;}
        }, Kokkos::Max<int>(malformed));
        if(malformed > 0) {
            /* The blocking reduction already drained the only users of this map. */
            gizmo_gpu_free_device_unfenced(gx_top_leaf_map);
            gx_top_leaf_map = nullptr;
            gx_top_leaf_map_cap = gx_top_leaf_map_span = 0;
            gx_top_leaf_map_tree_gen = -1;
            gx_top_leaf_map_dni_seq = 0;
            return GX_TOP_LEAF_MAP_MALFORMED;
        }
        gx_top_leaf_map_built = 1;
        gx_top_leaf_map_tree_gen = force_treebuild_generation();
        gx_top_leaf_map_dni_seq = dni_seq;
    }
    out->leaf_of_node = gx_top_leaf_map; out->span = gx_top_leaf_map_span;
    out->domain_task = dtask; out->domain_node_index = dni; out->n_topleaves = n_leaves;
    return GX_TOP_LEAF_MAP_OK;
}

int gx_device_fused_walk_peek_current(struct GxDeviceTreeView *tree, struct GxTopLeafMapView *map)
{
    if(tree) {*tree = GxDeviceTreeView{}; tree->local_particle_slots = 0;}
    if(map)  {*map  = GxTopLeafMapView{};}
    if(!tree || !map) {return 1;}
    if(!gpu_gravity_tree_nodes_current_at(All.Ti_Current)) {return 1;}
    const int num_local = ghost_get_num_local();
    if(num_local <= 0) {return 1;}
    struct GxDeviceTreeView tview{};
    if(gx_device_tree_view_build_impl(&tview, num_local, nullptr, /*widen_on_open=*/false) != 0) {return 1;}
    if(Numnodestree <= 0 || tview.node_base >= tview.pseudo_start) {return 1;}
    if(NTask > 1) {
        if(gx_top_leaf_map_given_up || !gx_top_leaf_map_built || !gx_top_leaf_map) {return 1;}
        if(gx_top_leaf_map_tree_gen != force_treebuild_generation()) {return 1;}
        const int *dni = gpu_peano_walk_domain_node_index();
        const int *dtask = gpu_peano_walk_domain_task();
        const int n_leaves = NTopleaves;
        const int span = NTopnodes;
        if(!dni || !dtask || n_leaves <= 0 || span < n_leaves || span > tview.node_capacity
           || gx_top_leaf_map_span != span || gx_top_leaf_map_cap < span) {
            return 1;
        }
        map->leaf_of_node = gx_top_leaf_map;
        map->span = gx_top_leaf_map_span;
        map->domain_task = dtask;
        map->domain_node_index = dni;
        map->n_topleaves = n_leaves;
    }
    *tree = tview;
    return 0;
}

int gx_device_fused_walk_peek_oneway(struct GxDeviceTreeView *tree, struct GxTopLeafMapView *map,
                                     unsigned int *reason_bits_out)
{
    if(tree) {*tree = GxDeviceTreeView{}; tree->local_particle_slots = 0;}
    if(map)  {*map  = GxTopLeafMapView{};}
    if(reason_bits_out) {*reason_bits_out = 0u;}

    unsigned int reasons = 0u;

    /* 1. Pure device tree view and root check (no widening refresh). */
    const int num_local = ghost_get_num_local();
    struct GxDeviceTreeView tview{};
    const bool view_ok = (num_local > 0)
        && (gx_device_tree_view_build_impl(&tview, num_local, nullptr, /*widen_on_open=*/false) == 0)
        && (Numnodestree > 0) && (tview.node_base < tview.pseudo_start);
    if(!view_ok) {reasons |= GX_WALK_PEEK_FAIL_VIEW_OR_ROOT;}

    /* 2. Strict node currency vs guarded one-way widening safety (independent bits). */
    const integertime ti = All.Ti_Current;
    const bool strict_ok = (gpu_gravity_tree_nodes_current_at(ti) != 0);
    if(!strict_ok) {reasons |= GX_WALK_PEEK_FAIL_NODES_NOT_STRICT;}

    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const bool oneway_ok = (gpu_gravity_tree_oneway_safe_at(ti) != 0)
        && soa && soa->node_ti && soa->vmax;
    if(!oneway_ok) {reasons |= GX_WALK_PEEK_FAIL_ONEWAY_UNSAFE;}

    /* 3. Already-published cached g_walk_drift_tables currency check (zero refresh/alloc). */
    const int want_comoving = All.ComovingIntegrationOn ? 1 : 0;
    bool drift_tables_ready = (g_walk_drift_tables_ok != 0)
        && (g_walk_drift_tables.comoving == want_comoving)
        && (g_walk_drift_tables.timebase_interval == All.Timebase_interval);
    if(drift_tables_ready) {
        if(want_comoving) {
            drift_tables_ready = (g_walk_drift_storage != NULL)
                && (g_walk_drift_tables.drift == g_walk_drift_storage)
                && (g_walk_drift_tables.gravkick == g_walk_drift_storage + DRIFT_TABLE_LENGTH)
                && (g_walk_drift_tables.logTimeBegin == DriftTable_logTimeBegin)
                && (g_walk_drift_tables.logTimeMax == DriftTable_logTimeMax);
        } else {
            drift_tables_ready = (g_walk_drift_tables.drift == NULL)
                && (g_walk_drift_tables.gravkick == NULL);
        }
    }
    if(!drift_tables_ready) {reasons |= GX_WALK_PEEK_FAIL_DRIFT_TABLES;}

    /* 4. Independent top-leaf map + uploaded Peano DomainNodeIndex/DomainTask currency check. */
    struct GxTopLeafMapView mview{};
    bool map_ok = true;
    if(NTask > 1) {
        uint64_t cur_dni_seq = 0, cur_dtask_seq = 0;
        const bool dni_cur = (gpu_peano_walk_domain_node_index_current(&cur_dni_seq) != 0);
        const bool dtask_cur = (gpu_peano_walk_domain_task_current(&cur_dtask_seq) != 0);
        const int *dni = gpu_peano_walk_domain_node_index();
        const int *dtask = gpu_peano_walk_domain_task();
        const int n_leaves = NTopleaves;
        const int span = NTopnodes;
        const int cap_bound = view_ok ? tview.node_capacity : gpu_gravity_tree_capacity();
        map_ok = !gx_top_leaf_map_given_up && gx_top_leaf_map_built && (gx_top_leaf_map != NULL)
            && (gx_top_leaf_map_tree_gen == force_treebuild_generation())
            && dni_cur && dtask_cur
            && (cur_dni_seq != 0) && (gx_top_leaf_map_dni_seq == cur_dni_seq)
            && (cur_dtask_seq != 0)
            && (dni != NULL) && (dtask != NULL)
            && (n_leaves > 0) && (span >= n_leaves) && (span <= cap_bound)
            && (gx_top_leaf_map_span == span) && (gx_top_leaf_map_cap >= span);
        if(!map_ok) {
            reasons |= GX_WALK_PEEK_FAIL_TOP_LEAF_MAP;
        } else {
            mview.leaf_of_node = gx_top_leaf_map;
            mview.span = gx_top_leaf_map_span;
            mview.domain_task = dtask;
            mview.domain_node_index = dni;
            mview.n_topleaves = n_leaves;
        }
    }

    if(reason_bits_out) {*reason_bits_out = reasons;}
    if(!tree || !map || !view_ok || !map_ok) {return 1;}
    if(!strict_ok) {
        if(!oneway_ok || !drift_tables_ready) {return 1;}
        tview.drift_tables_ok = 1;
        tview.drift_tables = g_walk_drift_tables;
    }
    *tree = tview;
    if(NTask > 1) {*map = mview;}
    return 0;
}

/* Give the workspace back.  Called once, at shutdown, before Kokkos is
 * finalized -- Kokkos must not be torn down while an allocation it is tracking
 * is still owned.  Deliberately NOT hung off the tree epoch or the domain
 * decomposition: this storage is persistent on purpose, and freeing it there
 * would turn a once-per-run allocation into per-rebuild churn, which is the
 * cost the generation stamp exists to avoid. */
void gx_touched_set_release(void)
{
    /* Ordering, not cleanup (gpu_spatial_index_free states the rule): kokkos_free
       does not synchronize. This runs on the controlled-stop path as well as the
       normal one, where a kernel may well still be in flight, so incidental
       completion is not an ownership contract. Fence once if anything is held. */
    if(g_touched_set.seen || g_touched_set.list || g_touched_set.counter || g_touched_set.mass_verdict) {Kokkos::fence();}
    if(g_touched_set.seen)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_touched_set.seen);}
    if(g_touched_set.list)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_touched_set.list);}
    if(g_touched_set.counter) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_touched_set.counter);}
    touched_mass_verdict_free();
    g_touched_set = GxTouchedSet{};
    (void) gx_device_receiver_pool_trim_if_idle();
}

/* ============================================================================
 * The motion-target set and the raise it feeds (declared in gpu_neighbor_list.h).
 * ========================================================================== */
static struct GxMotionTargetSet g_motion_targets;
static int g_motion_targets_armed = 0;
static bool g_motion_targets_refresh_shadow = false;

int gx_motion_target_ensure(int local_particle_slots)
{
    if(local_particle_slots <= 0) {return 1;}
    if(g_motion_targets.capacity >= local_particle_slots && g_motion_targets.seen) {return 0;}
    gx_motion_target_release();
    unsigned int *seen    = (unsigned int *) ngl_alloc_shared((size_t)local_particle_slots * sizeof(unsigned int), "motion_target_seen");
    int          *list    = (int *)          ngl_alloc_shared((size_t)local_particle_slots * sizeof(int),          "motion_target_list");
    int          *counter = (int *)          ngl_alloc_shared(sizeof(int),                                         "motion_target_counter");
    if(!seen || !list || !counter) {
        if(seen)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(seen);}
        if(list)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(list);}
        if(counter) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(counter);}
        return 1;
    }
    for(int k = 0; k < local_particle_slots; k++) {seen[k] = 0u;}
    *counter = 0;
    g_motion_targets.seen = seen; g_motion_targets.list = list; g_motion_targets.counter = counter;
    g_motion_targets.capacity = local_particle_slots; g_motion_targets.gen = 0u;
    return 0;
}

void gx_motion_target_begin_call(bool refresh_shadow)
{
    g_motion_targets_refresh_shadow = refresh_shadow;
    if(++g_motion_targets.gen == 0u) {
        for(int k = 0; k < g_motion_targets.capacity; k++) {g_motion_targets.seen[k] = 0u;}
        g_motion_targets.gen = 1u;
    }
    if(g_motion_targets.counter) {*g_motion_targets.counter = 0;}
}

bool gx_motion_target_tracks_shadow(void) {return g_motion_targets_refresh_shadow;}

struct GxMotionTargetSet gx_motion_target_view(void) {return g_motion_targets;}

void gx_motion_target_mark_host(int j)
{
    /* Serial host callers only (the writeback apply loop, a host module's own
     * loop); the device mark is the atomic form. */
    struct GxMotionTargetSet &ts = g_motion_targets;
    if(!ts.seen || j < 0 || j >= ts.capacity) {return;}
    if(ts.seen[j] == ts.gen) {return;}
    ts.seen[j] = ts.gen;
    const int slot = (*ts.counter)++;
    if(slot < ts.capacity) {ts.list[slot] = j;}
}

void gx_motion_target_set_armed(int armed) {g_motion_targets_armed = armed;}
int  gx_motion_target_armed(void) {return g_motion_targets_armed;}

void gx_motion_target_consume(int need_device_fence, bool raise_motion)
{
    if(!g_motion_targets.counter || !g_motion_targets.list) {
        g_motion_targets_refresh_shadow = false;
        return;
    }
    /* Only device callers write through GPU atomics; host-only Mode B callers
     * pass need_device_fence = 0 so they skip an unnecessary device fence. */
    if(need_device_fence) {Kokkos::fence();}
    const int claimed = *g_motion_targets.counter;
    const int n = (claimed < g_motion_targets.capacity) ? claimed : g_motion_targets.capacity;
    if(g_motion_targets_refresh_shadow) {
        host_walk_shadow_update_indices(g_motion_targets.list, n);
        g_motion_targets_refresh_shadow = false;
    }
    if(n > 0 && raise_motion) {gizmo_motion_bound_raise(g_motion_targets.list, n);}
    *g_motion_targets.counter = 0;
}

void gx_motion_target_release(void)
{
    if(g_motion_targets.seen || g_motion_targets.list || g_motion_targets.counter) {Kokkos::fence();}
    if(g_motion_targets.seen)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_motion_targets.seen);}
    if(g_motion_targets.list)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_motion_targets.list);}
    if(g_motion_targets.counter) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_motion_targets.counter);}
    g_motion_targets = GxMotionTargetSet{};
    g_motion_targets_refresh_shadow = false;
}

void gizmo_motion_bound_raise(const int *idx, int n)
{
    if(n <= 0 || !idx) {return;}
    /* The tree records which top-level nodes changed, for the exchange after
     * the step's kick. */
    gravity_note_motion_bound(idx, n);
    /* The kept gas neighbour index follows the same velocities. */
    gpu_step_sidx_raise_motion(idx, n);
}

void gx_touched_set_drift_and_mark(integertime time1,
                                   void (*on_drifted)(const int *, int, void *),
                                   void *on_drifted_ctx)
{
    if(!g_touched_set.counter || !g_touched_set.list) {return;}

    /* The recorder is a device kernel writing into shared space, so its writes
     * are not visible to the loop below until it has finished.  Without this the
     * count reads as whatever was there when the launch returned. */
    Kokkos::fence();

    /* The cursor counts every claim, including any the list had no room for, so
     * it is what the append attempted rather than what the list holds.  The two
     * agree unless the generation stamp and the list disagree about how many
     * owned slots there are, which the ensure makes impossible -- but the
     * consequence of trusting the cursor if they ever did is a read past the
     * allocation, here, several kernel launches before the anomaly that records
     * the overflow is ever looked at.  So the allocation bounds the read, and the
     * anomaly stays the thing that reports it. */
    g_touched_consumed_this_epoch = 1;   /* the fence above has waited for this epoch's claims */
    const int claimed = *g_touched_set.counter;
    const int n = (claimed < g_touched_set.capacity) ? claimed : g_touched_set.capacity;
    /* First claims for THIS pass. Reported separately from the pass and call
       counts so a reduction factor is read rather than inferred from a quotient
       whose denominator has to be guessed. */
    if(n <= 0) {return;}

    /* Which of these are actually behind is drift_particles_batch's question and
     * it already answers it -- deciding it here as well would be a second place
     * owning the same test.  So it is asked to hand its compaction back, in
     * place: the recorded list becomes the advanced list, and `n_drifted` is how
     * much of it is live.  The status it returns says only that a controlled stop
     * is pending somewhere, so nothing branches on it. */
    int n_drifted = 0;
    (void) drift_particles_batch(g_touched_set.list, n, time1,
                                 g_touched_set.list, &n_drifted);

    /* drift_particle rescales KernelRadius, so a particle it ADVANCED owes a
     * dirty mark -- and only those.  Marking everything the walk recorded would
     * mark the already-current majority too: measured on a mixed-timebin vehicle,
     * only 19.3% of recorded particles were behind, so that is several times the
     * cache invalidation the work actually justifies, and it can push the dirty
     * tracker over its promote-to-all threshold for nothing. */
    if(n_drifted > 0) {
#if !BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
        if(time1 == All.Ti_Current) {gizmo_mark_lazy_drift_dirty_indices(g_touched_set.list, n_drifted);}
        else
#endif
        {gizmo_mark_kernel_radius_dirty_indices(g_touched_set.list, n_drifted);}
        if(on_drifted) {on_drifted(g_touched_set.list, n_drifted, on_drifted_ctx);}
    }

#if BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
    /* A drift through an outflow face removes the particle (its Mass becomes 0), so the mass verdicts the
     * recording walk left for the particles just advanced may no longer hold: they are retired, and the next
     * visit reads Mass again.  Without such faces a drift cannot change whether a mass is positive. */
    if(n_drifted > 0 && g_touched_set.mass_verdict) {
        unsigned int *verdict = g_touched_set.mass_verdict;
        const int *advanced = g_touched_set.list;
        const int capacity = g_touched_set.capacity;
        Kokkos::parallel_for("touched_mass_verdict_retire", Kokkos::RangePolicy<>(0, n_drifted),
                             KOKKOS_LAMBDA(int k) {const int j = advanced[k]; if(j >= 0 && j < capacity) {verdict[j] = 0u;}});
        /* Finished before anything else runs: the next pass may walk on the host, which would
         * otherwise rewrite the list this kernel reads. */
        Kokkos::fence();
    }
#endif

    *g_touched_set.counter = 0;
}


static double gx_fused_prepare_repair_s = 0, gx_fused_prepare_sweep_s = 0;

void gx_device_fused_walk_prep_geometry_times(double &repair_s, double &sweep_s)
{
    repair_s = gx_fused_prepare_repair_s;
    sweep_s = gx_fused_prepare_sweep_s;
}

/* Put this rank into the state a fused device walk needs, and describe its tree.
 * Returns 0 with `out` filled, or 1 with the walk declined and the host to answer.
 *
 * A fused walk evaluates the pair kernel at the leaf it just reached, so unlike
 * a discovery walk it reads particle fields, and unlike the host walker it
 * cannot drift a stale one when it gets there -- that needs a lock.  So both the
 * particles and the node geometry have to be current BEFORE the launch, and this
 * is where that is arranged, once, ahead of any discovery round.
 *
 * The particle half is NOT arranged here.  It used to be a full-rank drift, on
 * the argument that discovering the reached set first would mean doing the walk
 * twice and buy nothing.  Both halves of that were wrong at small active counts:
 * a call below ten thousand actives reaches on the order of a thousand leaves
 * while the drift advanced essentially the entire local pool, and the second
 * traversal costs a small fraction of the drift it removes.  Discovery is now
 * what decides which particles are brought current, per pass, at the three
 * evaluation sites in mesh/neighbor_loop_runner.cc -- the two shapes this rank's
 * own self walk takes, and the queries its peers sent.
 *
 * What this preparation still owes the walk is everything that cannot be
 * discovered: the node geometry, which decides where the walk goes and so cannot
 * be repaired from what it reached.  It sweeps the whole tree when nothing else
 * has.  The receiver walk declines instead of sweeping when gravity is compiled
 * in, on the ground that it would drift the entire tree on behalf of a walk that
 * touches part of it; that reasoning applies here too, and the only thing
 * standing against it is that a fused walk cannot take the lock a host walk uses
 * to drift a node when it arrives.  Closing that gap is a separate piece of
 * work.  The one state a sweep cannot repair is a host lazy drift that has
 * already advanced nodes at this time: a sweep skips nodes that are current, so
 * their mirrors stay behind, and the host has to answer. */
int gx_device_fused_walk_prepare(struct GxDeviceTreeView *out, const char *caller)
{
    /* Binding the view and opening the recorder are host operations. The
     * repair/sweep helpers and the actual walks synchronize their own All mirrors. */
    const int num_local = ghost_get_num_local();
    if(num_local <= 0) {
        static int reported = 0;
        if(!reported) {
            reported = 1;
            printf("%s: task %d owns no local particles, so it cannot answer on the device; this call falls back for every rank\n",
                   caller, ThisTask);
            fflush(stdout);
        }
        return 1;
    }

    if(gx_device_tree_view_build(out, num_local, caller) != 0) {return 1;}

    /* A walk from the root dereferences the root node before it tests anything,
     * so an empty or half-built tree is not a walk that returns nothing -- it is
     * an unbounded read.  The node capacity cannot catch it, because that is the
     * mirror's allocation rather than the number of nodes actually built, so a
     * built count of zero passes every bound test in the traversal.  Test the
     * built count itself, here, where declining is still free. */
    if(Numnodestree <= 0 || out->node_base >= out->pseudo_start) {
        static int reported = 0;
        if(!reported) {
            reported = 1;
            printf("%s: task %d has %d built tree nodes; a walk from the root has nothing to enter, answering on the host\n",
                   caller, ThisTask, Numnodestree);
            fflush(stdout);
        }
        return 1;
    }

    /* ---- Everything above is a CAPABILITY question, answered from state that
     * already exists: does this rank own particles, is there a mirror, does it
     * cover what a walk can reach, is there a root to enter.  Everything below
     * REPAIRS state and is the expensive half.
     *
     * The order matters and is not incidental.  A rank that cannot describe its
     * tree declines, and under the collective vote that decision pulls the WHOLE
     * call off Mode D -- so any repair performed before the checks is work
     * paid for an answer that is then thrown away, on every rank.  Ask first,
     * repair second.
     *
     * Nothing below invalidates the view built above: the drift neither creates
     * nor destroys particles, and the node sweep writes through the mirror
     * arrays the view already points at rather than reallocating them. */

    /* The walk reads particle fields and cannot drift a stale one when it gets
     * there.  It does NOT follow that the whole rank has to be current: what the
     * walk reads is the leaves it reaches, and a call below ten thousand actives
     * reaches on the order of a thousand of them out of half a million.  So the
     * particles are brought current per discovery pass, against the set that pass
     * actually recorded, at mesh/neighbor_loop_runner.cc's three evaluation sites --
     * which is the same three-stage shape the host backend at those sites has
     * always had, and the same one move_particles, the neighbour-list hook, the
     * Mode B walker and the ghost send-list certify already use.
     *
     * Nothing is voted on here for the particles, and that is deliberate.  Every
     * rank carries the same obligation and discharges it the same way; the drift
     * enters no collective and its only failure report is that a controlled stop
     * is already pending, which is a property of the run rather than of this
     * rank.  A vote would create the divergence it was meant to prevent.
     *
     * The workspace the recording writes into IS a capability, and is arranged
     * here for exactly that reason: it can fail rank-locally, so it belongs where
     * declining is still collective. */
    if(gx_touched_set_ensure(out->local_particle_slots) != 0) {
        static int reported = 0;
        if(!reported) {
            reported = 1;
            printf("%s: task %d could not hold the touched-set workspace for %d local particles; this call falls back for every rank\n",
                   caller, ThisTask, out->local_particle_slots);
            fflush(stdout);
        }
        return 1;
    }
    /* The epoch is a capability too, and it is refused only when another phase still holds the
     * recorder.  Declining here routes it through the same collective vote as a workspace that
     * could not be allocated, so every rank falls back together -- and a refusal must never be
     * walked past, because it leaves the previous epoch's stamps standing. */
    if(gx_touched_set_begin_call() != 0) {
        static int reported = 0;
        if(!reported) {
            reported = 1;
            printf("%s: task %d could not open a touched-set epoch; this call falls back for every rank\n",
                   caller, ThisTask);
            fflush(stdout);
        }
        return 1;
    }
    /* From here the epoch is OPEN, and this function owns it until it reports success.  The
     * caller arms its own guard only once we return 0, so anything that leaves by another door
     * has to close the epoch itself -- otherwise the recorder stays held, every later call is
     * refused, and the run is pinned to its fallback while looking exactly like the mechanism
     * working.  That is the failure the caller's guard was added to prevent, and it reappears
     * here because opening and closing sat with different owners.  Holding it in a scope guard
     * puts both with whoever opened it, so a return added below cannot reintroduce it. */
    struct FusedPrepareEpoch {
        int held = 1;
        ~FusedPrepareEpoch() {if(held) {gx_touched_set_retire(GX_TOUCHED_OWNER_FUSED_WALK);}}
    } prepare_epoch;

    /* A certified mirror needs no repair. Otherwise widening handles stale
     * lengths, provided every node advanced by a host lazy drift is published.
     * If widening or dirty-set repair is unavailable, refresh all mirrors. */
    const integertime ti = All.Ti_Current;
    const bool widen_armed = out->drift_tables_ok && out->node_ti && out->node_vmax;
    const bool safe = widen_armed ? gpu_gravity_tree_oneway_safe_at(ti) : gpu_gravity_tree_nodes_current_at(ti);
    if(!safe) {
        bool need_sweep = true;
        if(widen_armed) {
            const double t0 = ThisTask == 0 ? MPI_Wtime() : 0.0;
            need_sweep = gpu_node_dirty_bring_gravity_current(ti) != 0;
            if(ThisTask == 0) {gx_fused_prepare_repair_s += MPI_Wtime() - t0;}
        }
        if(need_sweep) {
            const double t0 = ThisTask == 0 ? MPI_Wtime() : 0.0;
            const int rc = gpu_force_drift_nodes_ex(ti, /*refresh_mirrors_already_current=*/1);
            if(ThisTask == 0) {gx_fused_prepare_sweep_s += MPI_Wtime() - t0;}
            if(rc != 0) {
                static int reported = 0;
                if(!reported) {
                    reported = 1;
                    printf("%s: task %d could not sweep the node geometry current; this call falls back for every rank\n",
                           caller, ThisTask);
                    fflush(stdout);
                }
                return 1;
            }
        }
    }

    prepare_epoch.held = 0;   /* success: the epoch passes to the caller's guard, which retires it */
    return 0;
}

/* One symmetric receiver leaf: the staging pass and the re-stage after a device drift share it, so a
 * drifted particle is described exactly as a current one would have been at staging.  The reach is
 * (radius * j_radius_scale) * safety_factor in exactly the host accept's operation order
 * (gx_policy_scaled_h): the exact device accept compares against it with a strict test, and a
 * reassociated product can differ by an ulp and flip a boundary pair. */
KOKKOS_INLINE_FUNCTION
static struct gx_recv_leaf_t gx_recv_symmetric_leaf(int j, const struct particle_data *pp, const struct gas_cell_data *cell,
                                                    unsigned int supply_mask, integertime ti_now,
                                                    const struct DriftKickTableView &tables,
                                                    mode_b_radius_policy_t radius_policy,
                                                    double j_radius_scale, double safety_factor,
                                                    double growth, double min_kr)
{
    struct gx_recv_leaf_t rec{};
    rec.type = -1;
    const int type = (int)pp[j].Type;
    if(type >= 0 && type < 6 && (supply_mask & (1u << type)) && pp[j].Mass > 0) {
        rec.type = type;
        rec.motion = particle_motion_envelope(j, pp, cell, ti_now, &tables, rec.pos, &rec.half_width);
        if(rec.motion == PARTICLE_MOTION_CURRENT) {
            rec.h = (nlr_particle_symmetric_radius(pp[j], radius_policy) * j_radius_scale) * safety_factor;
        } else if(rec.motion == PARTICLE_MOTION_BOUNDED) {
            rec.h = (nlr_particle_symmetric_radius_after_drift_P(j, pp, growth, min_kr, radius_policy) * j_radius_scale)
                    * safety_factor;
        }
    }
    return rec;
}

KOKKOS_INLINE_FUNCTION
static int gx_recv_envelope_peer(const int *displs, int peers, int envelope)
{
    int lo = 0, hi = peers;
    while(lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        if(displs[mid] <= envelope) {lo = mid;}
        else {hi = mid;}
    }
    return lo;
}

KOKKOS_INLINE_FUNCTION
static uint64_t gx_recv_owner_key(int peer, int slot)
{
    return ((uint64_t)(uint32_t)peer << 32) | (uint32_t)slot;
}

struct GxRecvFastDedup {
    uint64_t *emit_hash       = nullptr;
    uint64_t  emit_gen_tag    = 0;
    uint32_t *behind_seen     = nullptr;
    size_t    behind_seen_cap = 0;
    uint32_t  behind_gen      = 0;
    int      *behind_uniq_ids = nullptr;
    uint64_t  behind_uniq_cap = 0;
    int      *behind_uniq_cnt = nullptr;
};

/* 4-probe open-addressed L2 hash filter for resident_keys (called strictly AFTER exact
 * gx_pair_accept_wrap_and_test passes). Uses 16-bit generation tagging in bits [63:48]
 * (caller guarantees NTask <= 65536 so peer < 65536 and key bits [63:48] == 0). Suppresses
 * duplicate (peer, j) emissions in-place without clearing 256 KiB every call; on probe
 * exhaustion returns true conservatively so downstream exact sort+dedup remains bit-exact. */
KOKKOS_FORCEINLINE_FUNCTION
static bool gx_recv_try_claim_key(uint64_t *table, uint64_t key, uint64_t gen_tag)
{
    uint64_t h = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    const uint64_t tkey = gen_tag | key;
    constexpr uint64_t mask = (uint64_t)(GxRecvDevicePool::kEmitHashSize - 1u);
    constexpr uint64_t kGenMask = 0xffff000000000000ULL;
    for(uint64_t p = 0; p < 4u; ++p) {
        const size_t idx = (size_t)((h + p) & mask);
        const uint64_t cur = Kokkos::atomic_load(&table[idx]);
        if(cur == tkey) {return false;}
        if((cur & kGenMask) != gen_tag) {
            const uint64_t old = Kokkos::atomic_compare_exchange(&table[idx], cur, tkey);
            if(old == cur) {return true;}
            if(old == tkey) {return false;}
        }
    }
    return true;
}

/* Single-pass direct-accept leaf evaluator for resident lazy-SoA symmetric receiver walks (OTH-06).
 * Evaluates BOTH the coarse reference discovery predicate (NEAREST_XYZ + reach_with_slack) AND the
 * exact gx_pair_accept_wrap_and_test predicate on the same loaded leaf (zero second leaf read,
 * reusing the exact same distance/wrap helpers as the 2-pass reference path). Undrifted candidates
 * are captured into behind_pairs (and deduplicated O(1) via behind_seen into behind_uniq_ids) so
 * they are drifted on-device and accepted in parallel without sorting or repeating the tree walk. */
KOKKOS_FORCEINLINE_FUNCTION
static void gx_recv_visit_direct_accept(int env_idx, int j, const struct gx_export_envelope_t &e, int peer, int me,
                                        unsigned int supply_mask, int smode, const GxRecvLazySoa &lazy,
                                        uint64_t *resident_keys, uint64_t emit_cap,
                                        uint64_t *behind_pairs, uint64_t *behind_ids_u64, uint64_t behind_cap,
                                        uint64_t *fast_status, const GxRecvFastDedup &dedup)
{
    if(Kokkos::atomic_load(&fast_status[3]) != 0) {return;}
    const struct gx_recv_leaf_t lf = lazy.get_leaf(j, supply_mask);
    if(lf.type < 0 || !(supply_mask & (1u << lf.type))) {return;}
    const double reach = (lf.h > e.h) ? lf.h : e.h;
    if(lf.motion == PARTICLE_MOTION_CURRENT) {
        const double q[3] = {e.pos[0], e.pos[1], e.pos[2]};
        const double reach_with_slack = reach + motion_envelope_test_slack(lf.pos, q, reach);
        double dx = lf.pos[0] - e.pos[0], dy = lf.pos[1] - e.pos[1], dz = lf.pos[2] - e.pos[2];
        NEAREST_XYZ(dx, dy, dz, 1);
        if(dx*dx + dy*dy + dz*dz < reach_with_slack * reach_with_slack) {
            if(peer >= 0 && peer != me
               && gx_pair_accept_wrap_and_test(e.pos[0] - lf.pos[0], e.pos[1] - lf.pos[1], e.pos[2] - lf.pos[2],
                                               e.h, lf.h, smode)) {
                const uint64_t key = gx_recv_owner_key(peer, j);
                if(!dedup.emit_hash || gx_recv_try_claim_key(dedup.emit_hash, key, dedup.emit_gen_tag)) {
                    const uint64_t pos = Kokkos::atomic_fetch_add(&fast_status[2], (uint64_t)1);
                    if(pos < emit_cap) {
                        resident_keys[pos] = key;
                    } else {
                        Kokkos::atomic_store(&fast_status[3], (uint64_t)1);
                    }
                }
            }
        }
    } else {
        int keep = 1;
        if(lf.motion != PARTICLE_MOTION_UNBOUNDED) {
            const double q[3] = {e.pos[0], e.pos[1], e.pos[2]};
            const double hw = lf.half_width + motion_envelope_test_slack(lf.pos, q, reach);
            keep = gx_boxpair_overlap_wrap_and_test(lf.pos[0] - e.pos[0], lf.pos[1] - e.pos[1], lf.pos[2] - e.pos[2],
                                                    hw, hw, hw, reach, reach * reach);
        }
        if(keep && peer >= 0 && peer != me) {
            /* Guard against ahead-of-time particles (UNBOUNDED motion): route to exact replay
             * rather than capturing an illegal backward-drift index into behind_uniq_ids. */
            if(lazy.pp[j].Ti_current > lazy.np_soa.ti_now) {
                Kokkos::atomic_store(&fast_status[3], (uint64_t)1);
                return;
            }
            const uint64_t bpos = Kokkos::atomic_fetch_add(&fast_status[1], (uint64_t)1);
            if(bpos < behind_cap) {
                behind_pairs[bpos] = ((uint64_t)(uint32_t)env_idx << 32) | (uint32_t)j;
                if(dedup.behind_seen && j >= 0 && (size_t)j < dedup.behind_seen_cap
                   && dedup.behind_uniq_ids && dedup.behind_uniq_cnt) {
                    if(Kokkos::atomic_exchange(&dedup.behind_seen[j], dedup.behind_gen) != dedup.behind_gen) {
                        const int u = Kokkos::atomic_fetch_add(dedup.behind_uniq_cnt, 1);
                        if(u >= 0 && (uint64_t)u < dedup.behind_uniq_cap) {
                            dedup.behind_uniq_ids[u] = j;
                        } else {
                            Kokkos::atomic_store(&fast_status[3], (uint64_t)1);
                        }
                    }
                } else {
                    behind_ids_u64[bpos] = (uint64_t)(uint32_t)j;
                }
            } else {
                Kokkos::atomic_store(&fast_status[3], (uint64_t)1);
            }
        }
    }
}

enum class GxRecvNodeAction : int { Skip = 0, Open = 1, BreakTopLevel = 2, Malformed = 3 };

/* SSOT internal-node classification & overlap test shared by gx_recv_walk_subtree_direct
 * and the 2-level team-parallel octree fanout kernel. */
KOKKOS_FORCEINLINE_FUNCTION
static GxRecvNodeAction gx_recv_eval_internal_node(int no, const struct gx_export_envelope_t &e,
                                                   const GxDeviceTreeView &tree, unsigned int supply_mask,
                                                   int n_local_nodes, double j_reach_scale,
                                                   const GxRecvLazySoa &lazy,
                                                   integertime &last_node_ti, double &last_dt_widen,
                                                   int &sibling_out, int &child_out)
{
    const int kn = no - tree.node_base;
    if(kn < 0 || kn >= n_local_nodes) {return GxRecvNodeAction::Malformed;}
    const unsigned int bits = tree.node_bitflags[kn];
    if(bits & (1u << BITFLAG_TOPLEVEL)) {return GxRecvNodeAction::BreakTopLevel;}
    sibling_out = tree.node_sibling[kn];
    if(supply_mask && tree.type_mask_trusted && !(NODE_TYPE_PRESENCE(bits) & supply_mask)) {
        return GxRecvNodeAction::Skip;
    }
    const GxRecvNodeBounds bounds = lazy.np_soa.get_cached(kn, last_node_ti, last_dt_widen);
    if(bounds.hmax < 0) {return GxRecvNodeAction::Malformed;}
    const double node_h = (double)bounds.hmax * j_reach_scale;
    const double reach = (node_h > e.h) ? node_h : e.h;
    const double hw = 0.5 * (double)bounds.len;
    const Vec3<MyFloat> &center = tree.node_center[kn];
    child_out = tree.node_nextnode[kn];
    const bool foreign_child = child_out >= tree.foreign_base && child_out < tree.pseudo_start;
    const int do_open = gx_extended_overlap_wrap_and_test((double)center[0] - e.pos[0],
                           (double)center[1] - e.pos[1], (double)center[2] - e.pos[2], hw, hw, hw, reach);
    return (do_open && !foreign_child) ? GxRecvNodeAction::Open : GxRecvNodeAction::Skip;
}

/* Bounded subtree DFS walker for single-pass direct-accept receiver discovery (OTH-06).
 * Walks from tree.node_nextnode[parent_no - node_base] until `no < 0`, `no == stop_no`, or a
 * BITFLAG_TOPLEVEL marker (`stop_no == -2` for top-level start nodes). Mirrors gx_recv_walk_symmetric
 * index checks exactly. */
KOKKOS_FORCEINLINE_FUNCTION
static void gx_recv_walk_subtree_direct(int env_idx, int parent_no, int stop_no,
                                        const struct gx_export_envelope_t *env_v, int peer, int me,
                                        const GxDeviceTreeView &tree, unsigned int supply_mask, int smode,
                                        int n_local_nodes, int n_topleaves, double j_reach_scale,
                                        const GxRecvLazySoa &lazy, uint64_t *resident_keys, uint64_t emit_cap,
                                        uint64_t *behind_pairs, uint64_t *behind_ids_u64, uint64_t behind_cap,
                                        uint64_t *fast_status, const GxRecvFastDedup &dedup)
{
    const struct gx_export_envelope_t &e = env_v[env_idx];
    integertime last_node_ti = lazy.np_soa.ti_now;
    double last_dt_widen = 0.0;
    int no = tree.node_nextnode[parent_no - tree.node_base];
    while(no >= 0 && no != stop_no) {
        if(no < tree.particle_slots) {
            if(no < tree.local_particle_slots) {
                gx_recv_visit_direct_accept(env_idx, no, e, peer, me, supply_mask, smode, lazy,
                                            resident_keys, emit_cap, behind_pairs, behind_ids_u64, behind_cap, fast_status, dedup);
            }
            no = tree.nextnode_aux[no];
            continue;
        }
        if(no >= tree.pseudo_start && no - tree.pseudo_start < n_topleaves) {
            no = tree.nextnode_aux[tree.particle_slots + (no - tree.pseudo_start)];
            continue;
        }
        int sibling = -1, child = -1;
        const GxRecvNodeAction act = gx_recv_eval_internal_node(no, e, tree, supply_mask, n_local_nodes,
                                                                j_reach_scale, lazy, last_node_ti, last_dt_widen,
                                                                sibling, child);
        if(act == GxRecvNodeAction::Malformed) {
            Kokkos::atomic_store(&fast_status[0], (uint64_t)GX_WALK_ANOMALY_MALFORMED_TREE);
            return;
        }
        if(act == GxRecvNodeAction::BreakTopLevel) {
            /* Inside a fanout sub-walk (stop_no != -2), hitting BITFLAG_TOPLEVEL before stop_no
             * would terminate only this work item instead of the whole start walk: flag malformed. */
            if(stop_no != -2) {Kokkos::atomic_store(&fast_status[0], (uint64_t)GX_WALK_ANOMALY_MALFORMED_TREE);}
            break;
        }
        no = (act == GxRecvNodeAction::Open) ? child : sibling;
    }
}

/* Find the last row boundary that fits in the pair buffer. Offsets describe
 * the device scan, including repeated boundaries for empty rows. */
KOKKOS_INLINE_FUNCTION
static int gx_recv_pair_subpass_end(const int64_t *offsets, int first, int end,
                                     int64_t total, int64_t capacity)
{
    if(total - offsets[first] <= capacity) {return end;}
    const int64_t limit = offsets[first] + capacity;
    int lo = first, hi = end;
    while(lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        if(offsets[mid] <= limit) {lo = mid;}
        else {hi = mid;}
    }
    return lo;
}

int gx_device_receiver_walk(const struct gx_export_envelope_t *envelopes, long n_env,
                            const int *envelope_peer,
                            unsigned int supply_mask, int search_mode,
                            mode_b_radius_policy_t radius_policy,
                            double j_radius_scale, double safety_factor,
                            const int *j_to_pool, int npart_bound,
                            int num_pool, struct ghost_send_set *send_set,
                            uint64_t supply_cache_epoch, const int *envelope_displs_host,
                            int **device_send_slots, int *device_send_counts, long *device_send_size,
                            const void *pinned_envelopes_host, void *pinned_h2d_dst)
{
    bool used_device_undrift = false;
    struct EmitHashGenGuard {
        uint32_t &gen;
        bool armed = false;
        explicit EmitHashGenGuard(uint32_t &g) : gen(g) {}
        ~EmitHashGenGuard() { if(armed) { gen = 0u; } }
    } emit_gen_guard(g_gx_recv_pool.emit_hash_gen);
    try {
    g_gx_receiver_last_diag = GX_RECEIVER_DIAG_OTHER;
    const bool resident = envelope_displs_host != nullptr;
    const bool symmetric = search_mode == NGB_SEARCH_SYMMETRIC;
    if(resident && (!symmetric || !device_send_slots || !device_send_counts || !device_send_size ||
                    NTask > (1 << 16))) {return GX_RECEIVER_DECLINED;}
    if(!symmetric && search_mode != NGB_SEARCH_ONEWAY) {return GX_RECEIVER_DECLINED;}
    if(n_env <= 0 || num_pool <= 0 || !send_set) {return GX_RECEIVER_DECLINED;}

    const int num_local = ghost_get_num_local();
    if(num_local <= 0) {return GX_RECEIVER_DECLINED;}

    constexpr long GX_RECV_ITEMS_PER_ENVELOPE = 32;
    constexpr long GX_RECV_SYMMETRIC_MIN_ENVELOPES = 32;
    const int n_local_nodes = Numnodestree;
    const bool hbm_discrete = gizmo_particle_storage_device_reads_in_place()
        && !gizmo_gpu_default_space_is_host()
        && !gizmo_gpu_memory_is_host_coherent();
    const long nstage = symmetric ? (long)num_local + n_local_nodes : num_local;
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const bool can_soa_gas_sym = symmetric
        && supply_mask == (1u << 0)
        && nlr_radius_policy_for_mask(radius_policy, supply_mask) == MODE_B_RADIUS_GAS_KERNEL
        && soa && soa->len && soa->node_ti && soa->vmax && soa->hmax && soa->divVmax
        && gpu_gravity_tree_capacity() >= n_local_nodes;
    const bool lazy_soa_candidate = hbm_discrete && resident && can_soa_gas_sym && n_env < GX_RECV_HBM_SOA_MIN_ENVELOPES;
    if(hbm_discrete) {
        /* Retained pool + cached j_to_pool_d handles large SoA gas walks; resident small/medium
         * discrete-HBM walks use on-the-fly lazy SoA evaluation (strictly O(n_env), zero O(N_local) prepass). */
        if(can_soa_gas_sym) {
            if(!lazy_soa_candidate && n_env < GX_RECV_HBM_SOA_MIN_ENVELOPES) {
                g_gx_receiver_last_diag = GX_RECEIVER_DIAG_SMALL;
                return GX_RECEIVER_DECLINED;
            }
        } else {
            if(n_env < (nstage + 47) / 48 || n_env < 32768) {g_gx_receiver_last_diag = GX_RECEIVER_DIAG_SMALL; return GX_RECEIVER_DECLINED;}
        }
    } else if(n_env < (nstage + GX_RECV_ITEMS_PER_ENVELOPE - 1) / GX_RECV_ITEMS_PER_ENVELOPE ||
       (symmetric && n_env < GX_RECV_SYMMETRIC_MIN_ENVELOPES)) {g_gx_receiver_last_diag = GX_RECEIVER_DIAG_SMALL; return GX_RECEIVER_DECLINED;}
    if(symmetric && (!Nodes_base || !Extnodes_base || !P || n_local_nodes <= 0 || n_local_nodes > MaxNodes)) {
        return GX_RECEIVER_DECLINED;
    }

    GIZMO_GPU_ENSURE_ALL_FRESH();
    struct GxDeviceTreeView tree_view;
    if(gx_device_tree_view_build_impl(&tree_view, num_local, "gx_device_receiver_walk", /*widen_on_open=*/false) != 0) {
        return GX_RECEIVER_DECLINED;
    }
    const int n_topleaves = NTopleaves;
    const double j_reach_scale = j_radius_scale * safety_factor;

    if(!symmetric && !gpu_gravity_tree_nodes_current_at(All.Ti_Current)) {
        if(force_host_lazy_drift_ti() == All.Ti_Current) {return GX_RECEIVER_DECLINED;}
#ifdef SELFGRAVITY_OFF
        if(gpu_force_drift_nodes(All.Ti_Current) != 0) {return GX_RECEIVER_DECLINED;}
#else
        return GX_RECEIVER_DECLINED;
#endif
    }
    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    if(symmetric) {
        gx_walk_drift_tables_refresh();
        if(!g_walk_drift_tables_ok) {return GX_RECEIVER_DECLINED;}
    }

    const integertime ti_now = All.Ti_Current;
    bool use_soa_node_bounds = false;
    if(can_soa_gas_sym) {
        if(gpu_gravity_tree_nodes_current_at(ti_now) || gpu_node_dirty_bring_gravity_current(ti_now) == 0) {
            use_soa_node_bounds = true;
        }
    }
    const bool lazy_soa = lazy_soa_candidate && use_soa_node_bounds;
    if(lazy_soa_candidate && !lazy_soa) {return GX_RECEIVER_DECLINED;}
    if(hbm_discrete && !use_soa_node_bounds
       && (n_env < (nstage + 47) / 48 || n_env < 32768)) {
        return GX_RECEIVER_DECLINED;
    }
    const bool stage_nodes_on_host = symmetric && !use_soa_node_bounds && !gpu_tree_node_arrays_on_device() && !gizmo_gpu_default_space_is_host();
    /* The AoS node-bound routes read the node arrays: lease them before any staging, and decline (a controlled
     * stop is then already requested) rather than read an unwritten tree. */
    if(symmetric && !use_soa_node_bounds && !gpu_gravity_tree_ensure_host_aos("gx_device_receiver_walk")) {return GX_RECEIVER_DECLINED;}

    /* Exact GPU accept + Kokkos::sort dedup requires j_to_pool covering [0..num_local),
     * except under lazy_soa+resident which outputs owned slots j directly with P[j].Mass > 0. */
    const bool use_j2p = (!lazy_soa) && (j_to_pool != nullptr && npart_bound >= num_local && num_pool > 0);
    const bool can_exact_gpu_accept = lazy_soa || use_j2p;
    if(resident && !can_exact_gpu_accept) {return GX_RECEIVER_DECLINED;}
    const long need_batch = (n_env < GX_RECV_BATCH) ? n_env : GX_RECV_BATCH;
    const long pair_target = (need_batch * 64L < 4194304L) ? (need_batch * 64L) : 4194304L;
    const long pair_cap = (pair_target > (long)num_local) ? pair_target : (long)num_local;

    std::unique_ptr<GxRecvNodeBounds[]> node_bounds_h;
    std::vector<struct gx_recv_leaf_t>     leaf_h;
    std::vector<struct gx_export_envelope_t> env_h;
    std::vector<int>      env_peer_h;
    std::vector<int>      counts_h;
    std::vector<int64_t>  offsets_h;
    std::vector<int>      pairs_h;
    std::vector<uint64_t> uniq_keys_h;
    std::vector<int>      peer_slots_h;
    std::vector<struct gx_candidate_row> rows_h;
    try {
        if(stage_nodes_on_host) {node_bounds_h.reset(new GxRecvNodeBounds[n_local_nodes]);}
        if(!symmetric) {leaf_h.resize((size_t)num_local);}
        if(!resident) {
            env_h.resize((size_t)need_batch);
            env_peer_h.resize((size_t)need_batch);
            rows_h.resize((size_t)need_batch);
            counts_h.resize((size_t)need_batch);
            offsets_h.resize((size_t)need_batch);
        }
    } catch(const std::bad_alloc &) {
        gx_device_receiver_release();
        printf("gx_device_receiver_walk: task %d could not reserve host staging for %d local leaves; answering on the host\n",
               ThisTask, num_local);
        fflush(stdout);
        return GX_RECEIVER_DECLINED;
    }

    if(!g_gx_recv_pool.ensure(lazy_soa ? 0u : (size_t)num_local,
                              (symmetric && !lazy_soa) ? (size_t)n_local_nodes : 0u,
                              use_j2p ? (size_t)num_local : 0u,
                              (size_t)need_batch,
                              (size_t)pair_cap)) {
        printf("gx_device_receiver_walk: task %d could not reserve device buffers for %d local leaves; answering on the host\n",
               ThisTask, num_local);
        fflush(stdout);
        return GX_RECEIVER_DECLINED;
    }
    g_gx_recv_pool.in_use = true;
    struct GxRecvPoolGuard {
        ~GxRecvPoolGuard() {
            g_gx_recv_pool.in_use = false;
            if(g_gx_recv_pool.device_bytes() > GX_RECV_POOL_RETAIN_BYTES) {
                g_gx_recv_pool.release();
            }
        }
    } pool_guard;

    struct gx_recv_leaf_t       *leaf_d        = lazy_soa ? nullptr : g_gx_recv_pool.leaf_d;
    GxRecvNodeBounds            *node_bounds_d = (symmetric && !lazy_soa) ? g_gx_recv_pool.node_bounds_d : nullptr;
    int                         *j_to_pool_d   = use_j2p ? g_gx_recv_pool.j_to_pool_d : nullptr;
    struct gx_export_envelope_t *env_d         = g_gx_recv_pool.env_d;
    int                         *env_peer_d    = g_gx_recv_pool.env_peer_d;
    int                         *scratch_d     = g_gx_recv_pool.scratch_d;
    int                         *counts_d      = g_gx_recv_pool.counts_d;
    int64_t                     *offsets_d     = g_gx_recv_pool.offsets_d;
    int                         *pairs_d       = g_gx_recv_pool.pairs_d;
    uint64_t                    *keys_d        = g_gx_recv_pool.keys_d;
    uint64_t                    *uniq_keys_d   = g_gx_recv_pool.uniq_keys_d;
    int                         *flags_d       = g_gx_recv_pool.flags_d;
    int                         *anomaly_d     = flags_d;
    int                         *undrifted_d   = flags_d + 1;
    int                         *unmapped_d    = flags_d + 2;
    int                         *outside_d     = flags_d + 3;

    using UmHostI   = Kokkos::View<int*,      Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using UmHostI64 = Kokkos::View<int64_t*,  Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using UmHostU64 = Kokkos::View<uint64_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using UmDevI    = Kokkos::View<int*,      DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using UmDevI64  = Kokkos::View<int64_t*,  DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using UmDevU64  = Kokkos::View<uint64_t*, DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    const Kokkos::DefaultExecutionSpace recv_exec;
    const bool defer_flags_clear = (lazy_soa && resident && n_env <= GX_RECV_BATCH);
    if(!defer_flags_clear) {
        /* clear anomaly, has_undrifted, unmapped, outside_extent, and behind_uniq_cnt asynchronously on recv_exec */
        Kokkos::deep_copy(recv_exec, UmDevI(flags_d, 5), 0);
    }

    if(use_j2p) {
        const bool j2p_hit = (supply_cache_epoch != 0
                              && g_gx_recv_pool.j2p_epoch == supply_cache_epoch
                              && g_gx_recv_pool.j2p_host_ptr == j_to_pool
                              && g_gx_recv_pool.j2p_num_local == num_local
                              && g_gx_recv_pool.j2p_num_pool == num_pool);
        if(!j2p_hit) {
            Kokkos::deep_copy(UmDevI(j_to_pool_d, (size_t)num_local),
                              Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(j_to_pool, (size_t)num_local));
            g_gx_recv_pool.j2p_epoch     = supply_cache_epoch;
            g_gx_recv_pool.j2p_host_ptr  = j_to_pool;
            g_gx_recv_pool.j2p_num_local = num_local;
            g_gx_recv_pool.j2p_num_pool  = num_pool;
        }
    }

    const double max_kr = (double)All.MaxKernelRadius;
    const double min_kr = (double)All.MinKernelRadius;
    const double growth = kernel_radius_drift_max_growth_factor();
    const struct DriftKickTableView tables = g_walk_drift_tables;
    const bool pad_fp32 = (sizeof(MyGravFloat) < sizeof(MyFloat));
    GxRecvLazySoa lazy_prov{};
    if(lazy_soa) {
        lazy_prov.enabled = true;
        lazy_prov.np_soa = GxRecvSoaNodeProvider{soa->len, soa->node_ti, soa->vmax, soa->hmax, soa->divVmax, ti_now, tables, max_kr, pad_fp32};
        lazy_prov.pp = P;
        lazy_prov.cell = CellP;
        lazy_prov.radius_policy = radius_policy;
        lazy_prov.j_radius_scale = j_radius_scale;
        lazy_prov.safety_factor = safety_factor;
        lazy_prov.growth = growth;
        lazy_prov.min_kr = min_kr;
    }

    int status_staging_failed = 0;
    if(symmetric && !lazy_soa) {
        const struct NODE *nodes = Nodes_base;
        const struct extNODE *ext = Extnodes_base;
        struct particle_data *pp = P;
        const struct gas_cell_data *cell = CellP;
        if(use_soa_node_bounds) {
            const GxRecvSoaNodeProvider np_soa{soa->len, soa->node_ti, soa->vmax, soa->hmax, soa->divVmax, ti_now, tables, max_kr, pad_fp32};
            Kokkos::parallel_for("gx_recv_node_bounds_soa", n_local_nodes, KOKKOS_LAMBDA(int k) {
                node_bounds_d[k] = np_soa.get(k);
            });
        } else if(stage_nodes_on_host) {
            /* Read the canonical nodes where they reside and upload only the compact bounds. */
            const struct DriftKickTableView host_tables = drift_kick_table_view_host();
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_local_nodes))
            for(int k = 0; k < n_local_nodes; k++) {
                node_bounds_h[k] = gx_recv_predict_node(nodes[k], ext[k], supply_mask, ti_now, host_tables, max_kr);
            }
            gizmo_gpu_copy_to_device(node_bounds_d, node_bounds_h.get(), (size_t)n_local_nodes * sizeof(GxRecvNodeBounds));
        } else {
            Kokkos::parallel_for("gx_recv_node_bounds", n_local_nodes, KOKKOS_LAMBDA(int k) {
                node_bounds_d[k] = gx_recv_predict_node(nodes[k], ext[k], supply_mask, ti_now, tables, max_kr);
            });
        }
        const int *j2p_v = j_to_pool_d;
        const int npool = num_pool;
        int *unmap_v = unmapped_d;
        Kokkos::parallel_for("gx_recv_leaf_bounds", num_local, KOKKOS_LAMBDA(int j) {
            if(pp[j].Mass > 0 && j2p_v) {
                const int ps = j2p_v[j];
                if(ps < 0 || ps >= npool) {Kokkos::atomic_inc(unmap_v);}
            }
            leaf_d[j] = gx_recv_symmetric_leaf(j, pp, cell, supply_mask, ti_now, tables, radius_policy,
                                               j_radius_scale, safety_factor, growth, min_kr);
        });
        Kokkos::fence();
        gizmo_gpu_check_last_error("gx_recv_symmetric_bounds", num_local);
        if(can_exact_gpu_accept) {
            int n_unmapped = 0;
            Kokkos::deep_copy(Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&n_unmapped),
                              Kokkos::View<const int, DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(unmapped_d));
            if(n_unmapped > 0) {
                printf("gx_device_receiver_walk: task %d has %d particles of positive mass with no supply-pool slot\n",
                       ThisTask, n_unmapped);
                fflush(stdout);
                gizmo_request_controlled_stop(7738, "gx_device_receiver_walk: supply map missing particles of positive mass",
                                              __FILE__, __LINE__, __FUNCTION__);
                status_staging_failed = 1;
            }
        }
    } else if(!symmetric) {
        /* The one-way path stages leaves on the host. */
        const struct DriftKickTableView drift_tables = drift_kick_table_view_host();
        long n_unmapped = 0;
#pragma omp parallel for schedule(static) reduction(+:n_unmapped)
        for(int j = 0; j < num_local; j++) {
            struct gx_recv_leaf_t rec{};
            int in_pool = 0;
            if(j_to_pool && j < npart_bound) {
                const int pp_s = j_to_pool[j];
                in_pool = (pp_s >= 0 && pp_s < num_pool);
            }
            if(P[j].Mass > 0 && !in_pool) {n_unmapped++;}
            rec.type = (P[j].Mass > 0 && in_pool) ? (int)P[j].Type : -1;
            rec.pos[0] = (double)P[j].Pos[0]; rec.pos[1] = (double)P[j].Pos[1]; rec.pos[2] = (double)P[j].Pos[2];
            rec.half_width = 0.0;
            if(rec.type >= 0) {
                rec.motion = particle_motion_envelope(j, P, CellP, ti_now, &drift_tables, rec.pos, &rec.half_width);
            }
            leaf_h[(size_t)j] = rec;
        }
        if(n_unmapped > 0) {
            printf("gx_device_receiver_walk: task %d has %ld particles of positive mass with no supply-pool slot\n",
                   ThisTask, n_unmapped);
            fflush(stdout);
            gizmo_request_controlled_stop(7738, "gx_device_receiver_walk: supply map missing particles of positive mass",
                                          __FILE__, __LINE__, __FUNCTION__);
            status_staging_failed = 1;
        }
        Kokkos::View<struct gx_recv_leaf_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            lh(leaf_h.data(), (size_t)num_local);
        Kokkos::View<struct gx_recv_leaf_t*, DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            ld(leaf_d, (size_t)num_local);
        Kokkos::deep_copy(ld, lh);
    }

    /* Exact resident output can write directly into this bounded pooled device run.
     * Sort once at finalization, compacting earlier only under capacity pressure. */
    constexpr int resident_key_cap = (8 << 20) / sizeof(uint64_t);
    const int n_tasks = NTask;
    int resident_used = 0;
    int64_t accepted_total = 0;
    bool resident_sorted = false;
    UmDevU64 resident_keys;
    UmDevI envelope_displs;
    Kokkos::View<int64_t[3], DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>> subpass;
    if(resident) {
        if(!g_gx_recv_pool.ensure_resident((size_t)resident_key_cap, (size_t)n_tasks)) {
            return GX_RECEIVER_DECLINED;
        }
        resident_keys = UmDevU64(g_gx_recv_pool.resident_keys_d, (size_t)resident_key_cap);
        subpass = Kokkos::View<int64_t[3], DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_gx_recv_pool.subpass_d);
        envelope_displs = UmDevI(g_gx_recv_pool.env_displs_d, (size_t)n_tasks);
        memcpy(g_gx_recv_pool.env_displs_pin, envelope_displs_host, (size_t)n_tasks * sizeof(int));
        Kokkos::deep_copy(recv_exec, envelope_displs,
                          Kokkos::View<const int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                              g_gx_recv_pool.env_displs_pin, (size_t)n_tasks));
    }

    int status = status_staging_failed ? GX_RECEIVER_FAILED : GX_RECEIVER_COMPLETED;
    const int me = ThisTask;
    struct GxRecvExtentGuard {
        bool pending;
        int *outside_dev;
        void arm() {pending = true;}
        void disarm() {pending = false;}
        ~GxRecvExtentGuard() {
            if(!pending) {return;}
            try {
                Kokkos::fence("gx_recv_extent_guard_recover");
                int flag = 0;
                if(outside_dev) {
                    Kokkos::deep_copy(
                        Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&flag),
                        Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(outside_dev));
                    if(flag) {DomainExtentOutgrownLocal = 1;}
                } else {
                    DomainExtentOutgrownLocal = 1;
                }
            } catch(...) {
                DomainExtentOutgrownLocal = 1;
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gx_device_receiver_walk: extent recovery fence failed with async drift in flight",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            pending = false;
        }
    } extent_guard{false, outside_d};

    bool fast_direct_done = false;
    bool fast_direct_use_fs2 = false;
    bool recv_chain_counted = false;
    static constexpr int kRecvLdsTeamCap = 256;
    const int epilogue_team_size = gizmo_gpu_default_space_is_host() ? 1 : kRecvLdsTeamCap;
    int lds_sort_max = 0;
    {
        using ExecSpace = Kokkos::DefaultExecutionSpace;
        using ScratchU64 = Kokkos::View<uint64_t *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using ScratchI = Kokkos::View<int *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        static std::once_flag s_lds_probe_once;
        static int s_lds_sort_max_cached = 0;
        std::call_once(s_lds_probe_once, [&]() {
            const size_t s_tcnt_b = ScratchI::shmem_size(epilogue_team_size);
            const Kokkos::TeamPolicy<ExecSpace> probe_pol(recv_exec, 1, epilogue_team_size);
            const size_t max_sh = (size_t)probe_pol.scratch_size_max(0);
            if(max_sh >= ScratchU64::shmem_size(4096) + s_tcnt_b) {
                s_lds_sort_max_cached = 4096;
            } else if(max_sh >= ScratchU64::shmem_size(2048) + s_tcnt_b) {
                s_lds_sort_max_cached = 2048;
            } else {
                s_lds_sort_max_cached = 0;
            }
        });
        lds_sort_max = s_lds_sort_max_cached;
    }
    for(long base = 0; base < n_env && status == GX_RECEIVER_COMPLETED; base += GX_RECV_BATCH) {
        const int nb = (int)((n_env - base < GX_RECV_BATCH) ? (n_env - base) : GX_RECV_BATCH);
        if(!resident) for(int b = 0; b < nb; b++) {
            const int t = envelope_peer[base + b];
            if(t < 0 || t >= NTask) {
                printf("gx_device_receiver_walk: task %d envelope %ld names sender %d, outside 0..%d\n",
                       ThisTask, base + b, t, NTask - 1);
                fflush(stdout);
                gizmo_request_controlled_stop(7737, "gx_device_receiver_walk: envelope with no valid sender",
                                              __FILE__, __LINE__, __FUNCTION__);
                status = GX_RECEIVER_FAILED;
                break;
            }
            env_h[(size_t)b] = envelopes[base + b];
            env_peer_h[(size_t)b] = t;
        }
        if(status != GX_RECEIVER_COMPLETED) {break;}
        const bool try_fast_direct = lazy_soa && resident && base == 0 && n_env <= GX_RECV_BATCH
            && g_gx_recv_pool.ensure_fast_status();
        if(defer_flags_clear && base == 0 && !try_fast_direct) {
            Kokkos::deep_copy(recv_exec, UmDevI(flags_d, 5), 0);
        }
        bool peer_materialized = false;
        auto ensure_env_peer = [&]() {
            if(!resident || peer_materialized) {return;}
            const int first = (int)base;
            Kokkos::parallel_for("gx_recv_envelope_peer", Kokkos::RangePolicy<>(recv_exec, 0, nb), KOKKOS_LAMBDA(int b) {
                env_peer_d[b] = gx_recv_envelope_peer(envelope_displs.data(), n_tasks, first + b);
            });
            peer_materialized = true;
        };
        {
            if(base == 0 && resident && pinned_envelopes_host && pinned_h2d_dst) {
                /* Enqueue async pinned-host -> device-window envelope upload AFTER all host
                 * managed-memory prologue work (drift tables, tree mirror, dirty drain, pool ensure)
                 * so CUDA concurrentManagedAccess==0 never races the copy, ordered strictly before
                 * the walk kernels on recv_exec with zero extra fence. */
                const size_t h2d_bytes = (size_t)n_env * sizeof(struct gx_export_envelope_t);
                Kokkos::deep_copy(recv_exec,
                    Kokkos::View<char *, DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        reinterpret_cast<char *>(pinned_h2d_dst), h2d_bytes),
                    Kokkos::View<const char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        reinterpret_cast<const char *>(pinned_envelopes_host), h2d_bytes));
            }
            if(base > 0) {
                Kokkos::deep_copy(recv_exec, Kokkos::View<int, DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(undrifted_d), 0);
            }
            if(resident) {
                if(!try_fast_direct) {ensure_env_peer();}
            } else {
                Kokkos::View<struct gx_export_envelope_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                    eh(env_h.data(), (size_t)nb);
                Kokkos::View<struct gx_export_envelope_t*, DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                    ed(env_d, (size_t)nb);
                Kokkos::deep_copy(ed, eh);
                if(can_exact_gpu_accept) {
                    Kokkos::deep_copy(UmDevI(env_peer_d, (size_t)nb), UmHostI(env_peer_h.data(), (size_t)nb));
                }
            }
        }
        const gx_export_envelope_t *const batch_env = resident ? envelopes + base : env_d;

        /* OTH-06 fast path for resident lazy-SoA symmetric walks (single batch, n_env <= GX_RECV_BATCH):
         * Single-launch per-(env,start) direct DFS fused with single-pass exact acceptance into
         * resident_keys, inline peer binary search (eliminating gx_recv_envelope_peer), and a
         * single-fence speculative chain (DFS -> indirect device behind-drift -> indirect behind-accept
         * -> dynamic-pow2 LDS sort+compact -> 1 D2H + 1 fence). All kernels execute on the default
         * Kokkos execution-space instance (`recv_exec`), matching drift_particles_device_unique_async
         * and particle_arena::device_end. Any large-emit (>LDS cap) flows straight to the general
         * Kokkos::sort epilogue without re-walking; any rare buffer overflow replays cleanly through
         * the exact 2-pass pipeline after lazy peer materialization. */
        if(try_fast_direct) {
            uint64_t *const fs = g_gx_recv_pool.fast_status_d;
            uint64_t *const rkeys = resident_keys.data();
            const uint64_t emit_cap = (uint64_t)resident_key_cap;
            uint64_t *const behind_pairs = keys_d;
            uint64_t *const behind_ids_u64 = uniq_keys_d;
            const uint64_t behind_cap = (uint64_t)pair_cap;
            const struct gx_export_envelope_t *const env_v = batch_env;
            const int *const env_displs_v = envelope_displs.data();
            const int smode = search_mode;
            GxRecvFastDedup dedup{};
            uint64_t *const hash_d = (g_gx_recv_pool.emit_hash_d && nb >= 16 && NTask <= 65536)
                ? g_gx_recv_pool.emit_hash_d : nullptr;
            bool need_clear_hash = false;
            uint32_t next_emit_gen = g_gx_recv_pool.emit_hash_gen;
            if(hash_d) {
                need_clear_hash = (g_gx_recv_pool.emit_hash_gen == 0u || g_gx_recv_pool.emit_hash_gen >= 65535u);
                next_emit_gen = need_clear_hash ? 1u : (g_gx_recv_pool.emit_hash_gen + 1u);
                dedup.emit_hash = hash_d;
                dedup.emit_gen_tag = (uint64_t)next_emit_gen << 48;
            }
            const size_t clear_n = (hash_d && need_clear_hash)
                ? GxRecvDevicePool::kEmitHashSize : std::max<size_t>(GxRecvDevicePool::kFastStatusWords, 5u);
            int *const fl_clr = flags_d;
            constexpr size_t kFsWords = GxRecvDevicePool::kFastStatusWords;
            Kokkos::parallel_for("gx_recv_clear_fast_state", Kokkos::RangePolicy<size_t>(recv_exec, 0, clear_n),
                KOKKOS_LAMBDA(const size_t k) {
                    if(hash_d && need_clear_hash) {hash_d[k] = (uint64_t)0;}
                    if(k < kFsWords) {fs[k] = (uint64_t)0;}
                    if(k < 5u) {fl_clr[k] = 0;}
                });
            if(hash_d) {
                g_gx_recv_pool.emit_hash_gen = next_emit_gen;
                if(need_clear_hash) {emit_gen_guard.armed = true;}
            }
            const size_t seen_bound = std::max<size_t>((size_t)num_local, (size_t)tree_view.local_particle_slots);
            const bool have_behind_seen = (g_gx_recv_pool.behind_cnt_pin != nullptr)
                && g_gx_recv_pool.ensure_behind_seen(seen_bound, recv_exec);
            if(have_behind_seen) {
                dedup.behind_seen = g_gx_recv_pool.behind_seen_d;
                dedup.behind_seen_cap = g_gx_recv_pool.behind_seen_cap;
                dedup.behind_gen = g_gx_recv_pool.behind_seen_gen;
                dedup.behind_uniq_ids = pairs_d;
                dedup.behind_uniq_cap = (uint64_t)pair_cap;
                dedup.behind_uniq_cnt = flags_d + 4;
            }

            bool dfs_fanout_launched = false;
            if(!gizmo_gpu_default_space_is_host() && nb <= 16384) {
                using ExecSpace = Kokkos::DefaultExecutionSpace;
#if defined(KOKKOS_ENABLE_HIP)
                using RecvFanoutPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<64, 2>>;
#else
                using RecvFanoutPolicy = Kokkos::TeamPolicy<ExecSpace>;
#endif
                using ScratchI = Kokkos::View<int *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                using TeamMember = typename RecvFanoutPolicy::member_type;
                constexpr int kRecvFanoutLdsInts = 213; /* 8+8 lvl1 + 64+64 work + 64 leaf + 5 meta */
                const size_t fanout_sh = ScratchI::shmem_size(kRecvFanoutLdsInts);
                const auto dfs_team_fn = KOKKOS_LAMBDA(const TeamMember &team) {
                    const int idx = team.league_rank();
                    const int b = idx / NODELISTLENGTH;
                    const int k = idx - b * NODELISTLENGTH;
                    const struct gx_export_envelope_t &e = env_v[b];
                    if(k >= e.n_nodes) {return;}
                    ScratchI s_buf(team.team_scratch(0), kRecvFanoutLdsInts);
                    int *lvl1_node = s_buf.data();
                    int *lvl1_stop = lvl1_node + 8;
                    int *work_node = lvl1_stop + 8;
                    int *work_stop = work_node + 64;
                    int *leaf_p    = work_stop + 64;
                    int *meta      = leaf_p + 64; /* [0]=valid, [1]=part_ok, [2]=n_leaf, [3]=n_work, [4]=peer */

                    /* Strictly side-effect-free 2-level partition on lane 0: any capacity miss
                     * (including >64 multi-particle bucket leaves) or inner BITFLAG_TOPLEVEL
                     * aborts cleanly BEFORE any emission and replays once via scalar walk. */
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        meta[0] = 0; meta[1] = 1; meta[2] = 0; meta[3] = 0; meta[4] = -1;
                        for(int prev = 0; prev < k; ++prev) {
                            if(gx_classify_start_node(e.nodes[prev], tree_view) == GxStartNode::EndOfList) {return;}
                        }
                        const int start = e.nodes[k];
                        const GxStartNode cls = gx_classify_start_node(start, tree_view);
                        if(cls == GxStartNode::EndOfList || cls == GxStartNode::Skip) {return;}
                        if(cls == GxStartNode::Malformed || start - tree_view.node_base >= n_local_nodes) {
                            Kokkos::atomic_store(&fs[0], (uint64_t)GX_WALK_ANOMALY_MALFORMED_TREE);
                            return;
                        }
                        meta[0] = 1;
                        meta[4] = gx_recv_envelope_peer(env_displs_v, n_tasks, b);
                        integertime last_node_ti = lazy_prov.np_soa.ti_now;
                        double last_dt_widen = 0.0;
                        int n_lvl1 = 0, n_work = 0, n_leaf = 0;
                        int part_ok = 1;
                        int no = tree_view.node_nextnode[start - tree_view.node_base];
                        while(no >= 0) {
                            if(no < tree_view.particle_slots) {
                                if(no < tree_view.local_particle_slots) {
                                    if(n_leaf < 64) {leaf_p[n_leaf++] = no;}
                                    else {part_ok = 0; break;}
                                }
                                no = tree_view.nextnode_aux[no];
                                continue;
                            }
                            if(no >= tree_view.pseudo_start && no - tree_view.pseudo_start < n_topleaves) {
                                no = tree_view.nextnode_aux[tree_view.particle_slots + (no - tree_view.pseudo_start)];
                                continue;
                            }
                            int sibling = -1, child = -1;
                            const GxRecvNodeAction act = gx_recv_eval_internal_node(no, e, tree_view, supply_mask,
                                                                                    n_local_nodes, j_reach_scale, lazy_prov,
                                                                                    last_node_ti, last_dt_widen, sibling, child);
                            if(act == GxRecvNodeAction::Malformed) {
                                Kokkos::atomic_store(&fs[0], (uint64_t)GX_WALK_ANOMALY_MALFORMED_TREE);
                                meta[0] = 0;
                                return;
                            }
                            if(act == GxRecvNodeAction::BreakTopLevel) {break;}
                            if(act == GxRecvNodeAction::Open) {
                                if(n_lvl1 < 8) {lvl1_node[n_lvl1] = no; lvl1_stop[n_lvl1] = sibling; ++n_lvl1;}
                                else {part_ok = 0; break;}
                            }
                            no = sibling;
                        }
                        for(int m = 0; m < n_lvl1 && part_ok; ++m) {
                            int cno = tree_view.node_nextnode[lvl1_node[m] - tree_view.node_base];
                            const int cstop = lvl1_stop[m];
                            while(cno >= 0 && cno != cstop) {
                                if(cno < tree_view.particle_slots) {
                                    if(cno < tree_view.local_particle_slots) {
                                        if(n_leaf < 64) {leaf_p[n_leaf++] = cno;}
                                        else {part_ok = 0; break;}
                                    }
                                    cno = tree_view.nextnode_aux[cno];
                                    continue;
                                }
                                if(cno >= tree_view.pseudo_start && cno - tree_view.pseudo_start < n_topleaves) {
                                    cno = tree_view.nextnode_aux[tree_view.particle_slots + (cno - tree_view.pseudo_start)];
                                    continue;
                                }
                                int sibling = -1, child = -1;
                                const GxRecvNodeAction act = gx_recv_eval_internal_node(cno, e, tree_view, supply_mask,
                                                                                        n_local_nodes, j_reach_scale, lazy_prov,
                                                                                        last_node_ti, last_dt_widen, sibling, child);
                                if(act == GxRecvNodeAction::Malformed) {
                                    Kokkos::atomic_store(&fs[0], (uint64_t)GX_WALK_ANOMALY_MALFORMED_TREE);
                                    meta[0] = 0;
                                    return;
                                }
                                if(act == GxRecvNodeAction::BreakTopLevel) {
                                    /* Inner TOPLEVEL before declared sibling would end scalar walk early: replay scalar. */
                                    part_ok = 0;
                                    break;
                                }
                                if(act == GxRecvNodeAction::Open) {
                                    if(n_work < 64) {work_node[n_work] = cno; work_stop[n_work] = sibling; ++n_work;}
                                    else {part_ok = 0; break;}
                                }
                                cno = sibling;
                            }
                        }
                        if(!part_ok) {
                            /* Replay once via the single TeamThreadRange call site below (no duplicate inline). */
                            work_node[0] = e.nodes[k];
                            work_stop[0] = -2;
                            n_leaf = 0;
                            n_work = 1;
                        }
                        meta[1] = part_ok;
                        meta[2] = n_leaf;
                        meta[3] = n_work;
                    });
                    team.team_barrier();
                    if(!meta[0]) {return;}
                    const int peer = meta[4];
                    const int n_leaf = meta[2];
                    const int n_work = meta[3];
                    if(n_leaf > 0) {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_leaf), [&](int li) {
                            gx_recv_visit_direct_accept(b, leaf_p[li], e, peer, me, supply_mask, smode, lazy_prov,
                                                        rkeys, emit_cap, behind_pairs, behind_ids_u64, behind_cap, fs, dedup);
                        });
                    }
                    if(n_work > 0) {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_work), [&](int w) {
                            gx_recv_walk_subtree_direct(b, work_node[w], work_stop[w], env_v, peer, me, tree_view, supply_mask, smode,
                                                        n_local_nodes, n_topleaves, j_reach_scale, lazy_prov,
                                                        rkeys, emit_cap, behind_pairs, behind_ids_u64, behind_cap, fs, dedup);
                        });
                    }
                };
                static int s_recv_fanout_team_max = -1;
                int fanout_max = s_recv_fanout_team_max;
                if(fanout_max < 0) {
                    try {
                        RecvFanoutPolicy ppol(recv_exec, 1, 64, 1);
                        if((size_t)ppol.scratch_size_max(0) >= fanout_sh) {
                            ppol.set_scratch_size(0, Kokkos::PerTeam(fanout_sh));
                            const int mt = ppol.team_size_max(dfs_team_fn, Kokkos::ParallelForTag());
                            fanout_max = (mt >= 32) ? mt : 0;
                        } else {
                            fanout_max = 0;
                        }
                        s_recv_fanout_team_max = fanout_max;
                    } catch(...) {
                        fanout_max = 0;
                        s_recv_fanout_team_max = 0;
                    }
                }
#if defined(KOKKOS_ENABLE_HIP)
                const int want_team = 64;
#else
                const int want_team = (nb <= 64) ? 64 : 32;
#endif
                const int use_team = (fanout_max >= want_team) ? want_team : (fanout_max >= 32 ? 32 : 0);
                if(use_team >= 32) {
                    RecvFanoutPolicy fpol(recv_exec, nb * NODELISTLENGTH, use_team, 1);
                    fpol.set_scratch_size(0, Kokkos::PerTeam(fanout_sh));
                    Kokkos::parallel_for("gx_recv_direct_dfs_team", fpol, dfs_team_fn);
                    dfs_fanout_launched = true;
                }
            }
            if(!dfs_fanout_launched) {
            Kokkos::parallel_for("gx_recv_direct_dfs", Kokkos::RangePolicy<>(recv_exec, 0, nb * NODELISTLENGTH),
                KOKKOS_LAMBDA(int idx) {
                    const int b = idx / NODELISTLENGTH;
                    const int k = idx % NODELISTLENGTH;
                    const struct gx_export_envelope_t &e = env_v[b];
                    if(k >= e.n_nodes) {return;}
                    for(int prev = 0; prev < k; ++prev) {
                        if(gx_classify_start_node(e.nodes[prev], tree_view) == GxStartNode::EndOfList) {return;}
                    }
                    const int start = e.nodes[k];
                    const GxStartNode cls = gx_classify_start_node(start, tree_view);
                    if(cls == GxStartNode::EndOfList || cls == GxStartNode::Skip) {return;}
                    if(cls == GxStartNode::Malformed || start - tree_view.node_base >= n_local_nodes) {
                        Kokkos::atomic_store(&fs[0], (uint64_t)GX_WALK_ANOMALY_MALFORMED_TREE);
                        return;
                    }
                    const int peer = gx_recv_envelope_peer(env_displs_v, n_tasks, b);
                    gx_recv_walk_subtree_direct(b, start, -2, env_v, peer, me, tree_view, supply_mask, smode,
                                                n_local_nodes, n_topleaves, j_reach_scale, lazy_prov,
                                                rkeys, emit_cap, behind_pairs, behind_ids_u64, behind_cap, fs, dedup);
                });
            }

            /* Speculative single-fence chain (discrete HBM): queues indirect drift + behind-accept +
             * dynamic-pow2 LDS epilogue behind ONE terminal fence (gx_recv_direct_chain_done). */
            bool single_fence_handled = false;
            const bool can_single_fence = !gizmo_gpu_default_space_is_host()
                && !gizmo_gpu_memory_is_host_coherent()
                && have_behind_seen
                && lds_sort_max > 0
                && All.GPUDriftOffloadMinCount != INT_MAX
                && gizmo_particle_storage_device_reads_in_place()
                && g_gx_recv_pool.env_displs_cap >= (size_t)n_tasks + 6u;
            if(can_single_fence) {
                using ExecSpace = Kokkos::DefaultExecutionSpace;
                using ScratchU64 = Kokkos::View<uint64_t *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                using ScratchI = Kokkos::View<int *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                using TeamMember = Kokkos::TeamPolicy<ExecSpace>::member_type;
                constexpr bool recv_pin_dev_ok = Kokkos::SpaceAccessibility<ExecSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
                UmDevI counts_ext(g_gx_recv_pool.env_displs_d, (size_t)n_tasks + 6u);
                int *const counts_pin_ptr = g_gx_recv_pool.env_displs_pin;
                const int *const out_ptr = outside_d;
                const int *const buniq_ptr = flags_d + 4;
                const int nt = n_tasks;
                auto make_chain_epilogue = [&](int *owners_ptr, int cap_keys) {
                    return KOKKOS_LAMBDA(const TeamMember &team) {
                        const int tid = team.team_rank();
                        const int tsize = team.team_size();
                        ScratchU64 s_keys(team.team_scratch(0), cap_keys);
                        ScratchI s_tcnt(team.team_scratch(0), tsize);
                        const uint64_t fast_anom   = fs[0];
                        const uint64_t fast_behind = fs[1];
                        const uint64_t fast_emit   = fs[2];
                        const uint64_t fast_ovf    = fs[3];
                        const bool ovf_cond = (fast_ovf != 0 || fast_behind > behind_cap || fast_emit > emit_cap);
                        const bool fail_fast = (fast_anom != 0 || ovf_cond || fast_emit > (uint64_t)cap_keys);
                        if(fail_fast) {
                            /* Must exit BEFORE zeroing counts_ext[0..nt-1] so env_displs_d[0..nt-1]
                             * stays completely intact for any 2-pass replay fallback. */
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                int *const meta_dst = recv_pin_dev_ok ? counts_pin_ptr : counts_ext.data();
                                meta_dst[nt]     = (int)fast_anom;
                                meta_dst[nt + 1] = -1;
                                meta_dst[nt + 2] = *out_ptr;
                                meta_dst[nt + 3] = *buniq_ptr;
                                meta_dst[nt + 4] = (fast_emit < (uint64_t)INT_MAX) ? (int)fast_emit : INT_MAX;
                                meta_dst[nt + 5] = ovf_cond ? 1 : 0;
                            });
                            return;
                        }
                        const int live_used = (int)fast_emit;
                        /* Accumulate peer histograms via device HBM atomics (portable across PCIe/xGMI),
                         * then publish plain coalesced stores into pinned host memory after team_barrier. */
                        for(int t = tid; t < nt; t += tsize) {
                            counts_ext(t) = 0;
                        }
                        int live_pow2 = 1;
                        while(live_pow2 < live_used) {live_pow2 <<= 1;}
                        for(int idx = tid; idx < live_pow2; idx += tsize) {
                            s_keys(idx) = (idx < live_used) ? rkeys[idx] : UINT64_MAX;
                        }
                        team.team_barrier();
                        if(live_pow2 > 1) {
                            for(int k = 2; k <= live_pow2; k <<= 1) {
                                for(int j = k >> 1; j > 0; j >>= 1) {
                                    for(int i = tid; i < live_pow2; i += tsize) {
                                        const int ixj = i ^ j;
                                        if(ixj > i) {
                                            const bool asc = ((i & k) == 0);
                                            const uint64_t a = s_keys(i);
                                            const uint64_t b = s_keys(ixj);
                                            if(asc ? (a > b) : (a < b)) {
                                                s_keys(i) = b;
                                                s_keys(ixj) = a;
                                            }
                                        }
                                    }
                                    team.team_barrier();
                                }
                            }
                        }
                        const int chunk = (live_used > 0) ? ((live_used + tsize - 1) / tsize) : 0;
                        const int lo = (chunk > 0 && tid * chunk < live_used) ? (tid * chunk) : live_used;
                        const int hi = (lo + chunk < live_used) ? (lo + chunk) : live_used;
                        int my_cnt = 0;
                        for(int k = lo; k < hi; ++k) {
                            const uint64_t key = s_keys(k);
                            if(key == UINT64_MAX) {break;}
                            if(k == 0 || key != s_keys(k - 1)) {++my_cnt;}
                        }
                        s_tcnt(tid) = my_cnt;
                        team.team_barrier();
                        int total_uniq = 0;
                        Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, tsize),
                            [&](const int i, int &upd, const bool final) {
                                const int v = s_tcnt(i);
                                if(final) {s_tcnt(i) = upd;}
                                upd += v;
                            }, total_uniq);
                        team.team_barrier();
                        int dst = s_tcnt(tid);
                        for(int k = lo; k < hi; ++k) {
                            const uint64_t key = s_keys(k);
                            if(key == UINT64_MAX) {break;}
                            if(k == 0 || key != s_keys(k - 1)) {
                                owners_ptr[dst++] = (int)(uint32_t)key;
                                Kokkos::atomic_inc(&counts_ext((int)(key >> 32)));
                            }
                        }
                        team.team_barrier();
                        if constexpr (recv_pin_dev_ok) {
                            for(int t = tid; t < nt; t += tsize) {
                                counts_pin_ptr[t] = counts_ext(t);
                            }
                        }
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            int *const meta_dst = recv_pin_dev_ok ? counts_pin_ptr : counts_ext.data();
                            meta_dst[nt]     = 0;
                            meta_dst[nt + 1] = total_uniq;
                            meta_dst[nt + 2] = *out_ptr;
                            meta_dst[nt + 3] = *buniq_ptr;
                            meta_dst[nt + 4] = live_used;
                            meta_dst[nt + 5] = 0;
                        });
                    };
                };

                /* Cache the actual chain functor launch limit once per process (preserving 4096->2048
                 * retry and call-local lds_sort_max, only latching on non-exception outcome). */
                static bool s_chain_probe_cached = false;
                static int  s_chain_probe_cap = 0;
                static int  s_chain_probe_team = 0;
                static bool s_chain_probe_ok = false;
                int chain_lds_cap = lds_sort_max;
                int use_team = epilogue_team_size;
                bool chain_ep_ok = false;
                if(s_chain_probe_cached && lds_sort_max >= s_chain_probe_cap) {
                    chain_ep_ok = s_chain_probe_ok;
                    chain_lds_cap = s_chain_probe_cap;
                    use_team = s_chain_probe_team;
                } else {
                    bool had_exception = false;
                    auto probe_cap = [&](int try_cap, int &out_team) -> bool {
                        try {
                            auto f_probe = make_chain_epilogue(nullptr, try_cap);
                            Kokkos::TeamPolicy<ExecSpace> ppol(recv_exec, 1, epilogue_team_size, 1);
                            const size_t sh = ScratchU64::shmem_size(try_cap) + ScratchI::shmem_size(epilogue_team_size);
                            if((size_t)ppol.scratch_size_max(0) < sh) {return false;}
                            ppol.set_scratch_size(0, Kokkos::PerTeam(sh));
                            const int mt = ppol.team_size_max(f_probe, Kokkos::ParallelForTag());
                            if(mt <= 0) {return false;}
                            out_team = (epilogue_team_size < mt) ? epilogue_team_size : mt;
                            return true;
                        } catch(...) {
                            had_exception = true;
                            return false;
                        }
                    };
                    chain_ep_ok = probe_cap(chain_lds_cap, use_team);
                    if(!chain_ep_ok && chain_lds_cap > 2048) {
                        chain_lds_cap = 2048;
                        chain_ep_ok = probe_cap(chain_lds_cap, use_team);
                    }
                    if(!had_exception) {
                        s_chain_probe_ok = chain_ep_ok;
                        s_chain_probe_cap = chain_lds_cap;
                        s_chain_probe_team = use_team;
                        s_chain_probe_cached = true;
                    }
                }
                if(chain_ep_ok) {
                    /* Declare slot_lease BEFORE drift_guard so LIFO unwind always fences + conservatively
                     * invalidates particle state before releasing pooled send_slots. */
                    struct ChainSlotLease {
                        int *ptr = nullptr;
                        void release() {
                            if(ptr) {g_gx_recv_pool.release_send_slots(ptr); ptr = nullptr;}
                        }
                        int *detach() {int *p = ptr; ptr = nullptr; return p;}
                        ~ChainSlotLease() {release();}
                    } slot_lease;
                    struct ChainDriftGuard {
                        bool armed = false;
                        void invalidate_conservative() {
                            host_walk_shadow_mark_dirty_epoch();
                            gizmo_note_device_geometry_write();
                            nlr_mode_b_sym_step_cache_invalidate();
                            DomainExtentOutgrownLocal = 1;
                        }
                        ~ChainDriftGuard() {
                            if(!armed) {return;}
                            try {
                                Kokkos::DefaultExecutionSpace().fence("gx_recv_chain_unwind");
                            } catch(...) {
                                invalidate_conservative();
                                gizmo_fatal_hard_exit_reviewed(90009003,
                                    "gx_device_receiver_walk: single-fence chain recovery fence failed with writes in flight",
                                    __FILE__, __LINE__, __FUNCTION__);
                            }
                            invalidate_conservative();
                            armed = false;
                        }
                    } drift_guard;

                    slot_lease.ptr = g_gx_recv_pool.acquire_send_slots((size_t)chain_lds_cap);
                    if(slot_lease.ptr) {
                        const int chain_hint = (int)std::max<int64_t>(256,
                            std::min<int64_t>(16384, (int64_t)nb * 16));
                        const int drift_hint = (int)std::max<int64_t>(256,
                            std::min<int64_t>(16384, (int64_t)nb * 2));
                        bool chain_refused = false;
                        try {
                            drift_guard.armed = true;
                            const int rc_ch = drift_particles_device_unique_async(
                                pairs_d, (int)pair_cap, ti_now, outside_d, /*mark_dirty_spatial=*/true,
                                /*count_dev=*/flags_d + 4, /*defer_shadow_dirty=*/true, /*launch_hint=*/drift_hint);
                            if(rc_ch < 0) {
                                drift_guard.armed = false;
                                slot_lease.release();
                                if(gizmo_controlled_stop_local_reason() != NULL) {
                                    recv_exec.fence("gx_recv_chain_drift_stop");
                                    extent_guard.disarm();
                                    return GX_RECEIVER_FAILED;
                                }
                                chain_refused = true;
                            } else if(rc_ch > 0) {
                                recv_exec.fence("gx_recv_chain_drift_fail");
                                drift_guard.invalidate_conservative();
                                drift_guard.armed = false;
                                extent_guard.disarm();
                                slot_lease.release();
                                return GX_RECEIVER_FAILED;
                            } else {
                                extent_guard.arm();
                                uint64_t *const emit_hash_v = dedup.emit_hash;
                                const uint64_t emit_gen_tag_v = dedup.emit_gen_tag;
                                Kokkos::parallel_for("gx_recv_fast_accept_behind_chain",
                                    Kokkos::RangePolicy<>(recv_exec, 0, chain_hint),
                                    KOKKOS_LAMBDA(int tid) {
                                        if(fs[0] != 0 || Kokkos::atomic_load(&fs[3]) != 0) {return;}
                                        const uint64_t nb_pairs = fs[1];
                                        if(nb_pairs == 0 || nb_pairs > behind_cap) {return;}
                                        for(uint64_t k = (uint64_t)tid; k < nb_pairs; k += (uint64_t)chain_hint) {
                                            const uint64_t packed = behind_pairs[k];
                                            const int b = (int)(packed >> 32);
                                            const int j = (int)(uint32_t)packed;
                                            const struct gx_export_envelope_t &e = env_v[b];
                                            const int peer = gx_recv_envelope_peer(env_displs_v, n_tasks, b);
                                            if(peer >= 0 && peer != me) {
                                                const struct gx_recv_leaf_t lf = lazy_prov.get_leaf(j, supply_mask);
                                                if(lf.type >= 0 && (supply_mask & (1u << lf.type))
                                                   && gx_pair_accept_wrap_and_test(e.pos[0] - lf.pos[0], e.pos[1] - lf.pos[1], e.pos[2] - lf.pos[2],
                                                                                   e.h, lf.h, smode)) {
                                                    const uint64_t key = gx_recv_owner_key(peer, j);
                                                    if(!emit_hash_v || gx_recv_try_claim_key(emit_hash_v, key, emit_gen_tag_v)) {
                                                        const uint64_t pos = Kokkos::atomic_fetch_add(&fs[2], (uint64_t)1);
                                                        if(pos < emit_cap) {
                                                            rkeys[pos] = key;
                                                        } else {
                                                            Kokkos::atomic_store(&fs[3], (uint64_t)1);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    });
                                auto chain_ep = make_chain_epilogue(slot_lease.ptr, chain_lds_cap);
                                Kokkos::TeamPolicy<ExecSpace> cpol(recv_exec, 1, use_team, 1);
                                cpol.set_scratch_size(0, Kokkos::PerTeam(
                                    ScratchU64::shmem_size(chain_lds_cap) + ScratchI::shmem_size(use_team)));
                                Kokkos::parallel_for("gx_recv_resident_sort_unique_chain", cpol, chain_ep);
                                if constexpr (!recv_pin_dev_ok) {
                                    Kokkos::deep_copy(recv_exec,
                                        Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                            g_gx_recv_pool.env_displs_pin, (size_t)n_tasks + 6u),
                                        counts_ext);
                                }
                                recv_exec.fence("gx_recv_direct_chain_done");

                                const int err_ngb = gizmo_gpu_check_last_error("gx_recv_direct_chain", nb);
                                const int err_drf = gpu_drift_check_device_error("gx_recv_direct_chain_drift", nb);
                                if(err_ngb != 0 || err_drf != 0) {
                                    drift_guard.invalidate_conservative();
                                    drift_guard.armed = false;
                                    extent_guard.disarm();
                                    slot_lease.release();
                                    return GX_RECEIVER_FAILED;
                                }

                                const int ch_anom   = g_gx_recv_pool.env_displs_pin[n_tasks];
                                const int ch_nuniq  = g_gx_recv_pool.env_displs_pin[n_tasks + 1];
                                const int ch_out    = g_gx_recv_pool.env_displs_pin[n_tasks + 2];
                                const int ch_buniq  = g_gx_recv_pool.env_displs_pin[n_tasks + 3];
                                const int ch_emit   = g_gx_recv_pool.env_displs_pin[n_tasks + 4];
                                const int ch_ovf    = g_gx_recv_pool.env_displs_pin[n_tasks + 5];

                                if(ch_buniq > 0) {
                                    host_walk_shadow_mark_dirty_epoch();
                                    gizmo_note_device_geometry_write();
                                    nlr_mode_b_sym_step_cache_invalidate();
                                    used_device_undrift = true;
                                }
                                if(ch_out != 0) {DomainExtentOutgrownLocal = 1;}
                                drift_guard.armed = false;
                                extent_guard.disarm();

                                if(ch_anom != 0) {
                                    slot_lease.release();
                                    printf("gx_device_receiver_walk: task %d encountered an invalid tree index or node bound\n",
                                           ThisTask);
                                    fflush(stdout);
                                    endrun(90001024);
                                    return GX_RECEIVER_FAILED;
                                }
                                single_fence_handled = true;
                                if(ch_nuniq >= 0) {
                                    g_gx_recv_chain_ok++;
                                    recv_chain_counted = true;
                                    memcpy(device_send_counts, g_gx_recv_pool.env_displs_pin, (size_t)n_tasks * sizeof(int));
                                    if(ch_nuniq > 0) {*device_send_slots = slot_lease.detach();}
                                    else {slot_lease.release(); *device_send_slots = nullptr;}
                                    *device_send_size = ch_nuniq;
                                    if(g_gx_receiver_last_diag == GX_RECEIVER_DIAG_OTHER && can_exact_gpu_accept) {
                                        g_gx_receiver_last_diag = used_device_undrift ? GX_RECEIVER_DIAG_UNDRIFT_DEVICE : GX_RECEIVER_DIAG_OK;
                                    }
                                    return GX_RECEIVER_COMPLETED;
                                }
                                /* Sentinel fallback (ch_nuniq == -1): env_displs_d[0..n_tasks-1] is untouched. */
                                slot_lease.release();
                                if(ch_ovf == 0 && ch_emit > 0 && ch_emit <= resident_key_cap) {
                                    /* Clean large-emit (>chain_lds_cap): retain keys and run general Kokkos::sort epilogue (zero re-walk). */
                                    g_gx_recv_chain_sort_fb++;
                                    recv_chain_counted = true;
                                    lds_sort_max = 0;
                                    resident_used = ch_emit;
                                    accepted_total = (int64_t)ch_emit;
                                    resident_sorted = false;
                                    fast_direct_use_fs2 = false;
                                    fast_direct_done = true;
                                    break;
                                }
                                /* True buffer overflow: discard provisional output and replay through exact 2-pass pipeline. */
                                g_gx_recv_chain_ovf++;
                                recv_chain_counted = true;
                                resident_used = 0;
                                accepted_total = 0;
                                resident_sorted = false;
                                fast_direct_use_fs2 = false;
                            }
                        } catch(...) {
                            /* drift_guard + slot_lease unwind cleanly in LIFO order; never convert partial write into DECLINED. */
                            extent_guard.disarm();
                            if(gizmo_controlled_stop_local_reason() == NULL) {
                                gizmo_request_controlled_stop(7711, "gx_device_receiver_walk: single-fence chain exception",
                                                              __FILE__, __LINE__, __FUNCTION__);
                            }
                            return GX_RECEIVER_FAILED;
                        }
                        (void)chain_refused;
                    }
                }
            }

            if(!single_fence_handled) {
            Kokkos::deep_copy(recv_exec,
                Kokkos::View<uint64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    g_gx_recv_pool.fast_status_pin, 4),
                UmDevU64(fs, 4));
            if(have_behind_seen) {
                Kokkos::deep_copy(recv_exec,
                    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        g_gx_recv_pool.behind_cnt_pin, 1),
                    UmDevI(flags_d + 4, 1));
            }
            recv_exec.fence("gx_recv_fast_status_ready");
            if(gizmo_gpu_check_last_error("gx_recv_fast_direct", nb) != 0) {
                status = GX_RECEIVER_FAILED;
                break;
            }
            const uint64_t fast_anom   = g_gx_recv_pool.fast_status_pin[0];
            const uint64_t fast_behind = g_gx_recv_pool.fast_status_pin[1];
            const uint64_t fast_emit   = g_gx_recv_pool.fast_status_pin[2];
            const uint64_t fast_ovf    = g_gx_recv_pool.fast_status_pin[3];
            if(fast_anom != 0) {
                extent_guard.disarm();
                printf("gx_device_receiver_walk: task %d encountered an invalid tree index or node bound\n",
                       ThisTask);
                fflush(stdout);
                endrun(90001024);
                return GX_RECEIVER_FAILED;
            }
            if(fast_ovf == 0 && fast_behind <= behind_cap && fast_emit <= emit_cap
               && fast_behind <= emit_cap - fast_emit) {
                if(fast_behind > 0) {
                    /* Drift ONLY the captured unique behind candidates on-device and accept them
                     * in parallel directly into resident_keys via atomic append + L2 hash filter. */
                    int *const behind_d = pairs_d;
                    int64_t n_behind_uniq = 0;
                    const int *behind_ids_d = behind_d;
                    int *behind_host = nullptr;
                    constexpr uint64_t kLdsBehindMax = 2048u;
                    if(have_behind_seen) {
                        n_behind_uniq = (int64_t)g_gx_recv_pool.behind_cnt_pin[0];
                        behind_ids_d = pairs_d;
                    } else if(fast_behind <= kLdsBehindMax && fast_behind < behind_cap
                       && g_gx_recv_pool.behind_pin
                       && g_gx_recv_pool.behind_pin_cap >= (size_t)fast_behind + 1u) {
                        int pow2 = 1;
                        while(pow2 < (int)fast_behind) {pow2 <<= 1;}
                        using ExecSpace = Kokkos::DefaultExecutionSpace;
                        using ScratchU64 = Kokkos::View<uint64_t *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                        using TeamMember = Kokkos::TeamPolicy<ExecSpace>::member_type;
                        Kokkos::TeamPolicy<ExecSpace> bpol(recv_exec, 1, Kokkos::AUTO);
                        bpol.set_scratch_size(0, Kokkos::PerTeam(ScratchU64::shmem_size(pow2)));
                        const int st = (int)fast_behind;
                        Kokkos::parallel_for("gx_recv_fast_behind_sort_unique_small", bpol,
                            KOKKOS_LAMBDA(const TeamMember &team) {
                                ScratchU64 s_keys(team.team_scratch(0), pow2);
                                const int tid = team.team_rank();
                                const int tsize = team.team_size();
                                for(int idx = tid; idx < pow2; idx += tsize) {
                                    s_keys(idx) = (idx < st) ? behind_ids_u64[idx] : UINT64_MAX;
                                }
                                team.team_barrier();
                                if(pow2 > 1) {
                                    for(int k = 2; k <= pow2; k <<= 1) {
                                        for(int j = k >> 1; j > 0; j >>= 1) {
                                            for(int i = tid; i < pow2; i += tsize) {
                                                const int ixj = i ^ j;
                                                if(ixj > i) {
                                                    const bool asc = ((i & k) == 0);
                                                    const uint64_t a = s_keys(i);
                                                    const uint64_t b = s_keys(ixj);
                                                    if(asc ? (a > b) : (a < b)) {
                                                        s_keys(i) = b;
                                                        s_keys(ixj) = a;
                                                    }
                                                }
                                            }
                                            team.team_barrier();
                                        }
                                    }
                                }
                                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                    int nb_uniq = 0;
                                    uint64_t prev = UINT64_MAX;
                                    for(int k = 0; k < st; ++k) {
                                        const uint64_t key = s_keys(k);
                                        if(key == UINT64_MAX) {break;}
                                        if(nb_uniq == 0 || key != prev) {
                                            behind_d[1 + nb_uniq++] = (int)(uint32_t)key;
                                            prev = key;
                                        }
                                    }
                                    behind_d[0] = nb_uniq;
                                });
                            });
                        const int rc_indirect = !gizmo_gpu_memory_is_host_coherent()
                            ? drift_particles_device_unique_async(behind_d + 1, (int)fast_behind, ti_now, outside_d,
                                                                  /*mark_dirty_spatial=*/true, /*count_dev=*/behind_d)
                            : -1;
                        if(rc_indirect == 0) {
                            extent_guard.arm();
                            used_device_undrift = true;
                            n_behind_uniq = 0;
                        } else if(rc_indirect > 0) {
                            status = GX_RECEIVER_FAILED;
                            break;
                        } else {
                            const size_t copy_n = (size_t)fast_behind + 1u;
                            Kokkos::deep_copy(recv_exec,
                                Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                    g_gx_recv_pool.behind_pin, copy_n),
                                UmDevI(behind_d, copy_n));
                            recv_exec.fence("gx_recv_fast_behind_ready");
                            n_behind_uniq = g_gx_recv_pool.behind_pin[0];
                            behind_ids_d = behind_d + 1;
                            behind_host = g_gx_recv_pool.behind_pin + 1;
                        }
                    } else {
                        Kokkos::sort(recv_exec, UmDevU64(behind_ids_u64, (size_t)fast_behind));
                        Kokkos::parallel_scan("gx_recv_fast_behind_unique",
                            Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(recv_exec, 0, (int64_t)fast_behind),
                            KOKKOS_LAMBDA(const int64_t k, int64_t &update, const bool final) {
                                const uint64_t v = behind_ids_u64[k];
                                const int64_t keep = (v != UINT64_MAX && (k == 0 || v != behind_ids_u64[k - 1])) ? 1 : 0;
                                if(final && keep) {behind_d[update] = (int)(uint32_t)v;}
                                update += keep;
                            }, n_behind_uniq);
                    }
                    if(n_behind_uniq > 0) {
                        int drift_status = drift_particles_device_unique_async(behind_ids_d, (int)n_behind_uniq, ti_now, outside_d,
                                                                               /*mark_dirty_spatial=*/true, nullptr);
                        if(drift_status == 0) {
                            extent_guard.arm();
                            used_device_undrift = true;
                        }
                        if(drift_status < 0) {
                            if(!behind_host) {
                                try {
                                    if(peer_slots_h.size() < (size_t)n_behind_uniq) {peer_slots_h.resize((size_t)n_behind_uniq);}
                                } catch(const std::bad_alloc &) {
                                    status = GX_RECEIVER_FAILED;
                                    break;
                                }
                                behind_host = peer_slots_h.data();
                                Kokkos::deep_copy(UmHostI(behind_host, (size_t)n_behind_uniq),
                                                  Kokkos::View<const int *, DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(behind_ids_d, (size_t)n_behind_uniq));
                            }
                            drift_status = drift_particles_batch(behind_host, (int)n_behind_uniq, ti_now);
                            if(drift_status == 0) {gizmo_mark_lazy_drift_dirty_indices(behind_host, (int)n_behind_uniq);}
                        }
                        if(drift_status != 0) {status = GX_RECEIVER_FAILED; break;}
                    }
                    /* Parallel exact accept of newly-drifted behind pairs via L2 hash filter + compact
                     * atomic append into resident_keys[fs[2]++] (bounded by fast_emit + fast_behind <= emit_cap). */
                    const int nb_pairs = (int)fast_behind;
                    uint64_t *const emit_hash_v = dedup.emit_hash;
                    const uint64_t emit_gen_tag_v = dedup.emit_gen_tag;
                    Kokkos::parallel_for("gx_recv_fast_accept_behind", Kokkos::RangePolicy<>(recv_exec, 0, nb_pairs),
                        KOKKOS_LAMBDA(int k) {
                            const uint64_t packed = behind_pairs[k];
                            const int b = (int)(packed >> 32);
                            const int j = (int)(uint32_t)packed;
                            const struct gx_export_envelope_t &e = env_v[b];
                            const int peer = gx_recv_envelope_peer(env_displs_v, n_tasks, b);
                            if(peer >= 0 && peer != me) {
                                const struct gx_recv_leaf_t lf = lazy_prov.get_leaf(j, supply_mask);
                                if(lf.type >= 0 && (supply_mask & (1u << lf.type))
                                   && gx_pair_accept_wrap_and_test(e.pos[0] - lf.pos[0], e.pos[1] - lf.pos[1], e.pos[2] - lf.pos[2],
                                                                   e.h, lf.h, smode)) {
                                    const uint64_t key = gx_recv_owner_key(peer, j);
                                    if(!emit_hash_v || gx_recv_try_claim_key(emit_hash_v, key, emit_gen_tag_v)) {
                                        const uint64_t pos = Kokkos::atomic_fetch_add(&fs[2], (uint64_t)1);
                                        if(pos < emit_cap) {rkeys[pos] = key;}
                                    }
                                }
                            }
                        });
                }
                const uint64_t upper_used = fast_emit + fast_behind;
                if(upper_used == 0) {
                    resident_used = 0;
                    accepted_total = 0;
                    fast_direct_use_fs2 = false;
                } else if(upper_used <= (uint64_t)lds_sort_max) {
                    /* Zero extra fence: epilogue LDS kernel reads exact live fs[2] on device
                     * and always publishes outside_extent even if all behind pairs rejected. */
                    resident_used = (int)upper_used;
                    accepted_total = (int64_t)upper_used;
                    fast_direct_use_fs2 = (fast_behind > 0);
                } else {
                    uint64_t final_emit = fast_emit;
                    if(fast_behind > 0) {
                        Kokkos::deep_copy(recv_exec,
                            Kokkos::View<uint64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                g_gx_recv_pool.fast_status_pin + 2, 1),
                            UmDevU64(fs + 2, 1));
                        recv_exec.fence("gx_recv_fast_emit_cnt");
                        final_emit = g_gx_recv_pool.fast_status_pin[2];
                    }
                    if(final_emit == 0) {
                        /* Post-loop check drains outside_d/anomaly_d when used_device_undrift is set. */
                        resident_used = 0;
                        accepted_total = 0;
                        fast_direct_use_fs2 = false;
                    } else {
                        resident_used = (int)final_emit;
                        accepted_total = (int64_t)final_emit;
                        fast_direct_use_fs2 = false;
                    }
                }
                resident_sorted = false;
                fast_direct_done = true;
                break;
            }
            /* Key or behind-pair buffer overflow: discard provisional output and replay through
             * the exact 2-pass behind-drift + subpass pipeline below. */
            resident_used = 0;
            accepted_total = 0;
            resident_sorted = false;
            fast_direct_use_fs2 = false;
            } /* !single_fence_handled */
            ensure_env_peer();
        }

        /* Walk: bounded write into the row's scratch slot, true count returned. */
        {
            const struct gx_export_envelope_t *env_v = batch_env;
            const struct gx_recv_leaf_t *leaf_v = leaf_d;
            int *scratch_v = scratch_d; int *counts_v = counts_d;
            int *anom_v = anomaly_d; int *undr_v = undrifted_d;
            const int stride = GX_RECV_STRIDE;
            Kokkos::parallel_for("gx_recv_walk", Kokkos::RangePolicy<>(recv_exec, 0, nb), KOKKOS_LAMBDA(int b) {
                counts_v[b] = gx_recv_walk_one(env_v[b], tree_view, supply_mask, node_bounds_d,
                                               n_local_nodes, n_topleaves, j_reach_scale, leaf_v,
                                               anom_v, undr_v, &scratch_v[(size_t)b * stride], stride, lazy_prov);
            });
            if(gizmo_gpu_check_last_error("gx_recv_walk", nb) != 0) {
                status = GX_RECEIVER_FAILED; break;
            }
        }

        int64_t batch_total = 0;
        int batch_undrifted = 0;
        {
            int *counts_v = counts_d; int64_t *offsets_v = offsets_d;
            const int *undr_chk = can_exact_gpu_accept ? undrifted_d : nullptr;
            int64_t packed_total = 0;
            Kokkos::parallel_scan("gx_recv_scan", Kokkos::RangePolicy<>(recv_exec, 0, nb),
                KOKKOS_LAMBDA(int b, int64_t &update, const bool final) {
                    const int64_t v = (int64_t)counts_v[b];
                    if(final) {offsets_v[b] = update;}
                    update += v;
                    if(b == nb - 1 && undr_chk && *undr_chk != 0) {
                        update += (1LL << 48);
                    }
                }, packed_total);
            batch_undrifted = (packed_total >= (1LL << 48)) ? 1 : 0;
            batch_total = batch_undrifted ? (packed_total - (1LL << 48)) : packed_total;
        }
        gizmo_gpu_check_last_error("gx_recv_scan", nb);
        if(batch_total < 0) {
            printf("gx_device_receiver_walk: task %d prefix sum over %d envelopes produced a negative pair count (%lld)\n",
                   ThisTask, nb, (long long)batch_total);
            fflush(stdout);
            endrun(90001025);
            status = GX_RECEIVER_FAILED; break;
        }
        if(batch_total == 0) {continue;}
        /* A symmetric batch with behind candidates stays on the device (OTH-06 D3): each sub-pass
         * drifts its distinct behind candidates through the same drift_particles_batch + dirty mark
         * the host accept would apply, re-stages their leaves, and accepts exactly on the device.
         * The drifted set and the accepted set are the host fallback's, so the send set is too. */
        const bool device_drift_batch = can_exact_gpu_accept && symmetric && batch_undrifted != 0;
        const bool exact_gpu_batch = can_exact_gpu_accept && (batch_undrifted == 0 || device_drift_batch);
        if(batch_undrifted != 0 && !device_drift_batch) {g_gx_receiver_last_diag = GX_RECEIVER_DIAG_UNDRIFT;}

        if(!resident) {
            Kokkos::deep_copy(UmHostI(counts_h.data(), (size_t)nb), UmDevI(counts_d, (size_t)nb));
            Kokkos::deep_copy(UmHostI64(offsets_h.data(), (size_t)nb), UmDevI64(offsets_d, (size_t)nb));
        }

        /* Emit in as many passes as the fixed output buffer needs. */
        int r0 = 0;
        while(r0 < nb && status == GX_RECEIVER_COMPLETED) {
            int r1 = r0;
            int64_t sub_total = 0, sub_base = 0;
            if(resident && batch_total <= pair_cap) {
                r1 = nb;
                sub_total = batch_total;
            } else if(resident) {
                const int first = r0;
                Kokkos::parallel_for("gx_recv_subpass_bounds", 1, KOKKOS_LAMBDA(int) {
                    const int end = gx_recv_pair_subpass_end(offsets_d, first, nb, batch_total, pair_cap);
                    subpass(0) = end;
                    subpass(1) = offsets_d[first];
                    subpass(2) = (end == nb ? batch_total : offsets_d[end]) - offsets_d[first];
                });
                int64_t bounds[3];
                Kokkos::deep_copy(UmHostI64(bounds, 3), UmDevI64(subpass.data(), 3));
                r1 = (int)bounds[0];
                sub_base = bounds[1];
                sub_total = bounds[2];
            } else {
                sub_base = offsets_h[(size_t)r0];
                while(r1 < nb && sub_total + (int64_t)counts_h[(size_t)r1] <= pair_cap) {
                    sub_total += (int64_t)counts_h[(size_t)r1];
                    ++r1;
                }
            }
            if(r1 <= r0 || r1 > nb || sub_total < 0 || sub_total > pair_cap) {
                printf("gx_device_receiver_walk: task %d envelope %ld overran the bounded pair buffer for %d local particles\n",
                       ThisTask, base + r0, num_local);
                fflush(stdout);
                endrun(90001026);
                status = GX_RECEIVER_FAILED; break;
            }
            if(sub_total == 0) {r0 = r1; continue;}
            if(exact_gpu_batch) {
                /* Exact GPU accept + packed (peer<<32)|pool_slot Kokkos::sort dedup:
                 * zero CPU reads of HBM P[] and 10x-50x smaller D2H transfer. */
                const struct gx_export_envelope_t *env_v = batch_env;
                const int *peer_v = env_peer_d;
                const struct gx_recv_leaf_t *leaf_v = leaf_d;
                const int *j2p_v = j_to_pool_d;
                int *scratch_v = scratch_d; int *counts_v = counts_d;
                int64_t *offsets_v = offsets_d; int *pairs_v = pairs_d;
                uint64_t *keys_v = keys_d; int *anom_v = anomaly_d;
                const int stride = GX_RECV_STRIDE;
                const int rr0 = r0;
                const int npool = num_pool;
                const int smode = search_mode;
                if(device_drift_batch) {
                    /* Materialize this sub-pass's candidates (before this sub-pass re-stages anything) and key
                     * the behind ones of rows from real peers, exactly the host accept's drift set. */
                    const struct particle_data *pp_v = P;
                    Kokkos::parallel_for("gx_recv_compact_behind", Kokkos::RangePolicy<>(recv_exec, 0, r1 - r0), KOKKOS_LAMBDA(int t) {
                        const int b = rr0 + t;
                        const int n = counts_v[b];
                        if(n <= 0) {return;}
                        const int64_t dst = offsets_v[b] - sub_base;
                        if(n <= stride) {
                            for(int c = 0; c < n; c++) {pairs_v[dst + c] = scratch_v[(size_t)b * stride + c];}
                        } else {
                            /* An earlier sub-pass of this batch may have re-staged drifted leaves, which only
                             * narrows the walk; pad what it no longer finds so no stale index is read. */
                            const int m = gx_recv_walk_one(env_v[b], tree_view, supply_mask, node_bounds_d,
                                                           n_local_nodes, n_topleaves, j_reach_scale, leaf_v,
                                                           anom_v, nullptr, &pairs_v[dst], n, lazy_prov);
                            for(int c = (m < n ? (m > 0 ? m : 0) : n); c < n; c++) {pairs_v[dst + c] = -1;}
                        }
                        const int peer = peer_v[b];
                        const bool valid_peer = (peer >= 0 && peer != me);
                        for(int c = 0; c < n; c++) {
                            const int j = pairs_v[dst + c];
                            keys_v[dst + c] = (valid_peer && j >= 0 && j < num_local && pp_v[j].Ti_current != ti_now)
                                ? (uint64_t)(uint32_t)j : UINT64_MAX;
                        }
                    });
                    int *behind_d = reinterpret_cast<int *>(uniq_keys_d);
                    int64_t n_behind = 0;
                    const int *behind_ids_d = behind_d;
                    int *behind_host = nullptr;
                    constexpr int64_t kLdsBehindMax = 2048;
                    if(sub_total <= kLdsBehindMax && g_gx_recv_pool.behind_pin && g_gx_recv_pool.behind_pin_cap >= (size_t)sub_total + 1u) {
                        /* Single-team in-LDS bitonic sort + dedup + single pinned D2H fence:
                         * eliminates Kokkos::BinSort (4 allocs + 6 fences) and parallel_scan on tiny/medium steps. */
                        int pow2 = 1;
                        while(pow2 < (int)sub_total) {pow2 <<= 1;}
                        using ExecSpace = Kokkos::DefaultExecutionSpace;
                        using ScratchU64 = Kokkos::View<uint64_t *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                        using TeamMember = Kokkos::TeamPolicy<ExecSpace>::member_type;
                        Kokkos::TeamPolicy<ExecSpace> bpol(recv_exec, 1, Kokkos::AUTO);
                        bpol.set_scratch_size(0, Kokkos::PerTeam(ScratchU64::shmem_size(pow2)));
                        const int st = (int)sub_total;
                        Kokkos::parallel_for("gx_recv_behind_sort_unique_small", bpol,
                            KOKKOS_LAMBDA(const TeamMember &team) {
                                ScratchU64 s_keys(team.team_scratch(0), pow2);
                                const int tid = team.team_rank();
                                const int tsize = team.team_size();
                                for(int idx = tid; idx < pow2; idx += tsize) {
                                    s_keys(idx) = (idx < st) ? keys_v[idx] : UINT64_MAX;
                                }
                                team.team_barrier();
                                if(pow2 > 1) {
                                    for(int k = 2; k <= pow2; k <<= 1) {
                                        for(int j = k >> 1; j > 0; j >>= 1) {
                                            for(int i = tid; i < pow2; i += tsize) {
                                                const int ixj = i ^ j;
                                                if(ixj > i) {
                                                    const bool asc = ((i & k) == 0);
                                                    const uint64_t a = s_keys(i);
                                                    const uint64_t b = s_keys(ixj);
                                                    if(asc ? (a > b) : (a < b)) {
                                                        s_keys(i) = b;
                                                        s_keys(ixj) = a;
                                                    }
                                                }
                                            }
                                            team.team_barrier();
                                        }
                                    }
                                }
                                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                    int nb_uniq = 0;
                                    uint64_t prev = UINT64_MAX;
                                    for(int k = 0; k < st; ++k) {
                                        const uint64_t key = s_keys(k);
                                        if(key == UINT64_MAX) {break;}
                                        if(nb_uniq == 0 || key != prev) {
                                            behind_d[1 + nb_uniq++] = (int)(uint32_t)key;
                                            prev = key;
                                        }
                                    }
                                    behind_d[0] = nb_uniq;
                                });
                            });
                        const int rc_indirect = !gizmo_gpu_memory_is_host_coherent()
                            ? drift_particles_device_unique_async(behind_d + 1, (int)sub_total, ti_now, outside_d,
                                                                  /*mark_dirty_spatial=*/true, /*count_dev=*/behind_d)
                            : -1;
                        if(rc_indirect == 0) {
                            extent_guard.arm();
                            /* Zero-fence path: drift + GPU spatial dirty mark already queued on recv_exec. */
                            if(!lazy_soa) {
                                struct particle_data *pp_now = P;
                                const struct gas_cell_data *cell_now = CellP;
                                struct gx_recv_leaf_t *leaf_w = leaf_d;
                                const int *b_hdr = behind_d;
                                Kokkos::parallel_for("gx_recv_restage_drifted", Kokkos::RangePolicy<>(recv_exec, 0, (int)sub_total),
                                    KOKKOS_LAMBDA(int k) {
                                        if(k >= b_hdr[0]) {return;}
                                        const int j = b_hdr[1 + k];
                                        leaf_w[j] = gx_recv_symmetric_leaf(j, pp_now, cell_now, supply_mask, ti_now, tables,
                                                                           radius_policy, j_radius_scale, safety_factor,
                                                                           growth, min_kr);
                                    });
                            }
                            used_device_undrift = true;
                            n_behind = 0; /* handled on-device without host readback */
                        } else if(rc_indirect > 0) {
                            status = GX_RECEIVER_FAILED;
                            break;
                        } else {
                            const size_t copy_n = (size_t)sub_total + 1u;
                            Kokkos::deep_copy(recv_exec,
                                Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                    g_gx_recv_pool.behind_pin, copy_n),
                                UmDevI(behind_d, copy_n));
                            recv_exec.fence("gx_recv_behind_ready");
                            n_behind = g_gx_recv_pool.behind_pin[0];
                            behind_ids_d = behind_d + 1;
                            behind_host = g_gx_recv_pool.behind_pin + 1;
                        }
                    } else {
                        Kokkos::sort(recv_exec, UmDevU64(keys_d, (size_t)sub_total));
                        Kokkos::parallel_scan("gx_recv_behind_unique", Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(recv_exec, 0, sub_total),
                            KOKKOS_LAMBDA(const int64_t k, int64_t &update, const bool final) {
                                const uint64_t v = keys_v[k];
                                const int64_t keep = (v != UINT64_MAX && (k == 0 || v != keys_v[k - 1])) ? 1 : 0;
                                if(final && keep) {behind_d[update] = (int)(uint32_t)v;}
                                update += keep;
                            }, n_behind);
                        if(n_behind > 0 && gizmo_gpu_memory_is_host_coherent()) {
                            try {
                                if(peer_slots_h.size() < (size_t)n_behind) {peer_slots_h.resize((size_t)n_behind);}
                            } catch(const std::bad_alloc &) {
                                status = GX_RECEIVER_FAILED;
                                break;
                            }
                            behind_host = peer_slots_h.data();
                            Kokkos::deep_copy(UmHostI(behind_host, (size_t)n_behind), UmDevI(behind_d, (size_t)n_behind));
                        }
                    }
                    if(n_behind > 0) {
                        /* Stream-ordered device-only drift directly from behind_ids_d:
                         * zero H2D copy, zero drift compaction scan, zero trailing fence.
                         * Return <0 = prelaunch refusal (safe to fall back); >0 = postlaunch failure. */
                        int drift_status = drift_particles_device_unique_async(behind_ids_d, (int)n_behind, ti_now, outside_d,
                                                                               /*mark_dirty_spatial=*/true, nullptr);
                        if(drift_status == 0) {extent_guard.arm();}
                        if(drift_status < 0) {
                            if(!behind_host) {
                                try {
                                    if(peer_slots_h.size() < (size_t)n_behind) {peer_slots_h.resize((size_t)n_behind);}
                                } catch(const std::bad_alloc &) {
                                    status = GX_RECEIVER_FAILED;
                                    break;
                                }
                                behind_host = peer_slots_h.data();
                                Kokkos::deep_copy(UmHostI(behind_host, (size_t)n_behind),
                                                  Kokkos::View<const int *, DevSp, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(behind_ids_d, (size_t)n_behind));
                            }
                            drift_status = drift_particles_batch(behind_host, (int)n_behind, ti_now);
                            if(drift_status == 0) {
                                gizmo_mark_lazy_drift_dirty_indices(behind_host, (int)n_behind);
                            }
                        }
                        if(drift_status != 0) {status = GX_RECEIVER_FAILED; break;}
                        if(!lazy_soa) {
                            struct particle_data *pp_now = P;
                            const struct gas_cell_data *cell_now = CellP;
                            struct gx_recv_leaf_t *leaf_w = leaf_d;
                            const int *b_ids = behind_ids_d;
                            Kokkos::parallel_for("gx_recv_restage_drifted", Kokkos::RangePolicy<>(recv_exec, 0, (int)n_behind),
                                KOKKOS_LAMBDA(int k) {
                                    const int j = b_ids[k];
                                    leaf_w[j] = gx_recv_symmetric_leaf(j, pp_now, cell_now, supply_mask, ti_now, tables,
                                                                       radius_policy, j_radius_scale, safety_factor,
                                                                       growth, min_kr);
                                });
                        }
                        used_device_undrift = true;
                    }
                }
                const bool cands_in_pairs = device_drift_batch;
                const bool append_direct = resident && (!lazy_soa || resident_used + sub_total <= 2048) &&
                    sub_total <= std::min<long>(resident_key_cap, pair_cap) - resident_used;
                uint64_t *accepted = append_direct ? resident_keys.data() + resident_used : keys_d;
                const auto accept_row = KOKKOS_LAMBDA(int t, int64_t &accepted_count) {
                    const int b = rr0 + t;
                    const int n = counts_v[b];
                    if(n <= 0) {return;}
                    const int64_t dst = offsets_v[b] - sub_base;
                    const int *src_ptr = nullptr;
                    if(cands_in_pairs) {
                        src_ptr = &pairs_v[dst];
                    } else if(n <= stride) {
                        src_ptr = &scratch_v[(size_t)b * stride];
                    } else {
                        gx_recv_walk_one(env_v[b], tree_view, supply_mask, node_bounds_d,
                                         n_local_nodes, n_topleaves, j_reach_scale, leaf_v,
                                         anom_v, nullptr, &pairs_v[dst], n, lazy_prov);
                        src_ptr = &pairs_v[dst];
                    }
                    const struct gx_export_envelope_t &e = env_v[b];
                    const int peer = peer_v[b];
                    const bool valid_peer = (peer >= 0 && peer != me);
                    for(int c = 0; c < n; c++) {
                        uint64_t key = UINT64_MAX;
                        if(valid_peer && src_ptr[c] >= 0) {
                            const int j = src_ptr[c];
                            const struct gx_recv_leaf_t lf = leaf_v ? leaf_v[j] : lazy_prov.get_leaf(j, supply_mask);
                            if(lf.type >= 0) {
                                const int pslot = j2p_v ? j2p_v[j] : j;
                                const bool slot_ok = j2p_v ? (pslot >= 0 && pslot < npool) : true;
                                if(slot_ok
                                   && gx_pair_accept_wrap_and_test(e.pos[0] - lf.pos[0],
                                                                   e.pos[1] - lf.pos[1],
                                                                   e.pos[2] - lf.pos[2],
                                                                   e.h, lf.h, smode)) {
                                    /* Pool slots follow local P[] order, so sorting the owning
                                     * slot directly produces the same per-peer send order. */
                                    key = gx_recv_owner_key(peer, resident ? j : pslot);
                                }
                            }
                        }
                        accepted[dst + c] = key;
                        if(resident && key != UINT64_MAX) {++accepted_count;}
                    }
                };
                int64_t accepted_count = 0;
                if(append_direct) {
                    /* Stream-ordered async exact accept straight into resident_keys:
                     * eliminates a blocking parallel_reduce round-trip on every direct-append
                     * resident step; resident epilogue filters UINT64_MAX and reports exact n_unique. */
                    Kokkos::parallel_for("gx_recv_compact_exact", Kokkos::RangePolicy<>(recv_exec, 0, r1 - r0), KOKKOS_LAMBDA(int t) {
                        int64_t unused = 0;
                        accept_row(t, unused);
                    });
                    accepted_total += sub_total;
                    resident_used += (int)sub_total;
                    resident_sorted = false;
                    r0 = r1;
                    continue;
                }
                if(resident) {
                    Kokkos::parallel_reduce("gx_recv_compact_exact", Kokkos::RangePolicy<>(recv_exec, 0, r1 - r0), accept_row, accepted_count);
                    accepted_total += accepted_count;
                    if(accepted_count == 0) {r0 = r1; continue;}
                } else {
                    Kokkos::parallel_for("gx_recv_compact_exact", Kokkos::RangePolicy<>(recv_exec, 0, r1 - r0), KOKKOS_LAMBDA(int t) {
                        int64_t unused = 0;
                        accept_row(t, unused);
                    });
                }
                if(resident) {
                    /* On large candidate passes, discard rejected rows while
                     * appending to the bounded run. A dense pass that exceeds
                     * the available space falls through to sorted dedup. */
                    const int room = (int)std::min<long>(resident_key_cap, pair_cap) - resident_used;
                    if(accepted_count <= room) {
                        uint64_t *tail = resident_keys.data() + resident_used;
                        Kokkos::parallel_scan("gx_recv_append_accepted", Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(recv_exec, 0, sub_total),
                            KOKKOS_LAMBDA(int64_t k, int64_t &offset, bool final) {
                                const uint64_t key = keys_v[k];
                                if(key != UINT64_MAX) {
                                    if(final) {tail[offset] = key;}
                                    ++offset;
                                }
                            });
                        resident_used += (int)accepted_count;
                        resident_sorted = false;
                        r0 = r1;
                        continue;
                    }
                }
                Kokkos::sort(Kokkos::DefaultExecutionSpace(), UmDevU64(keys_d, (size_t)sub_total));
                uint64_t *uniq_v = uniq_keys_d;
                int64_t n_uniq = 0;
                Kokkos::parallel_scan("gx_recv_dedup_keys", Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(0, sub_total),
                    KOKKOS_LAMBDA(const int64_t k, int64_t &update, const bool final) {
                        const uint64_t v = keys_v[k];
                        const int64_t keep = (v != UINT64_MAX && (k == 0 || v != keys_v[k - 1])) ? 1 : 0;
                        if(final && keep) {uniq_v[update] = v;}
                        update += keep;
                    }, n_uniq);
                gizmo_gpu_check_last_error("gx_recv_dedup_keys", (int)sub_total);

                if(resident && n_uniq > 0) {
                    if(!resident_sorted && resident_used <= pair_cap &&
                       n_uniq > std::min<long>(resident_key_cap, pair_cap) - resident_used) {
                        /* Strip raw duplicates before the prefix outgrows the
                         * scratch. Beyond pair_cap we append only subpass-unique
                         * runs, so space use stays within the baseline bound. */
                        uint64_t *prefix = resident_keys.data();
                        Kokkos::sort(Kokkos::DefaultExecutionSpace(), UmDevU64(prefix, resident_used));
                        int compacted = 0;
                        Kokkos::parallel_scan("gx_recv_compact_resident_prefix", resident_used,
                            KOKKOS_LAMBDA(int k, int &offset, bool final) {
                                const uint64_t key = prefix[k];
                                if(key != UINT64_MAX && (k == 0 || key != prefix[k - 1])) {
                                    if(final) {keys_v[offset] = key;}
                                    ++offset;
                                }
                            }, compacted);
                        if(compacted > 0) {
                            Kokkos::deep_copy(UmDevU64(prefix, compacted), UmDevU64(keys_d, compacted));
                        }
                        resident_used = compacted;
                        resident_sorted = true;
                    }
                    if(n_uniq > resident_key_cap - resident_used) {
                        status = used_device_undrift ? GX_RECEIVER_FAILED : GX_RECEIVER_DECLINED;
                        break;
                    }
                    resident_sorted = (resident_used == 0);
                    Kokkos::deep_copy(UmDevU64(resident_keys.data() + resident_used, (size_t)n_uniq),
                                      UmDevU64(uniq_keys_d, (size_t)n_uniq));
                    resident_used += (int)n_uniq;
                } else if(n_uniq > 0) {
                    try {
                        if(uniq_keys_h.size() < (size_t)n_uniq) {uniq_keys_h.resize((size_t)n_uniq);}
                    } catch(const std::bad_alloc &) {
                        status = GX_RECEIVER_FAILED;
                        break;
                    }
                    Kokkos::deep_copy(UmHostU64(uniq_keys_h.data(), (size_t)n_uniq),
                                      UmDevU64(uniq_keys_d, (size_t)n_uniq));
                    /* Emit contiguous ascending peer runs directly into send_set; gx_send_set_emit
                     * handles any peer spanning a sub-pass or batch boundary via send_set->mark. */
                    int64_t pos = 0;
                    while(pos < n_uniq && status == GX_RECEIVER_COMPLETED) {
                        const int peer = (int)(uint32_t)(uniq_keys_h[(size_t)pos] >> 32);
                        int64_t end = pos + 1;
                        while(end < n_uniq && (int)(uint32_t)(uniq_keys_h[(size_t)end] >> 32) == peer) {end++;}
                        const int run_len = (int)(end - pos);
                        try {
                            if(peer_slots_h.size() < (size_t)run_len) {peer_slots_h.resize((size_t)run_len);}
                        } catch(const std::bad_alloc &) {
                            status = GX_RECEIVER_FAILED;
                            break;
                        }
                        for(int c = 0; c < run_len; c++) {
                            peer_slots_h[(size_t)c] = (int)(uint32_t)(uniq_keys_h[(size_t)(pos + c)] & 0xFFFFFFFFULL);
                        }
                        if(gx_send_set_emit(send_set, peer, peer_slots_h.data(), run_len) != 0) {
                            status = GX_RECEIVER_FAILED;
                            break;
                        }
                        pos = end;
                    }
                }
                r0 = r1;
                continue;
            }

            {
                const struct gx_export_envelope_t *env_v = batch_env;
                const struct gx_recv_leaf_t *leaf_v = leaf_d;
                int *scratch_v = scratch_d; int *counts_v = counts_d;
                int64_t *offsets_v = offsets_d; int *pairs_v = pairs_d; int *anom_v = anomaly_d;
                const int stride = GX_RECV_STRIDE;
                const int rr0 = r0;
                Kokkos::parallel_for("gx_recv_compact", r1 - r0, KOKKOS_LAMBDA(int t) {
                    const int b = rr0 + t;
                    const int n = counts_v[b];
                    if(n <= 0) {return;}
                    const int64_t dst = offsets_v[b] - sub_base;
                    if(n <= stride) {
                        const size_t src = (size_t)b * stride;
                        for(int c = 0; c < n; c++) {pairs_v[dst + c] = scratch_v[src + c];}
                    } else {
                        /* Overflowed its scratch slot: re-walk straight into the
                         * final position. */
                        gx_recv_walk_one(env_v[b], tree_view, supply_mask, node_bounds_d,
                                         n_local_nodes, n_topleaves, j_reach_scale, leaf_v,
                                         anom_v, nullptr, &pairs_v[dst], n);
                    }
                });
                Kokkos::fence();
                if(gizmo_gpu_check_last_error("gx_recv_compact", r1 - r0) != 0) {
                    status = GX_RECEIVER_FAILED; break;
                }
            }

            try {
                if(pairs_h.size() < (size_t)sub_total) {pairs_h.resize((size_t)sub_total);}
            } catch(const std::bad_alloc &) {
                status = GX_RECEIVER_FAILED;
                break;
            }
            Kokkos::deep_copy(UmHostI(pairs_h.data(), (size_t)sub_total),
                              UmDevI(pairs_d, (size_t)sub_total));
            long n_rows = 0;
            for(int b = r0; b < r1; b++) {
                const int t = env_peer_h[(size_t)b];
                if(t == ThisTask || counts_h[(size_t)b] == 0) {continue;}
                const int64_t off = offsets_h[(size_t)b] - sub_base;
                struct gx_candidate_row row = {&env_h[(size_t)b], t, &pairs_h[(size_t)off], counts_h[(size_t)b]};
                rows_h[(size_t)n_rows++] = row;
            }
            if(status == GX_RECEIVER_COMPLETED &&
               gx_send_set_accept_rows(send_set, rows_h.data(), n_rows, search_mode,
                                       radius_policy, j_radius_scale, safety_factor) != 0) {
                status = GX_RECEIVER_FAILED;
            }
            r0 = r1;
        }
    }

    const bool resident_fast_epilogue = (resident && status == GX_RECEIVER_COMPLETED && accepted_total > 0);
    int anomaly = 0;
    int outside_extent = 0;
    auto drain_device_flags = [&]() -> int {
        int flags_h[4] = {0, 0, 0, 0};
        try {
            Kokkos::deep_copy(UmHostI(flags_h, 4), UmDevI(flags_d, 4));
        } catch(...) {
            if(used_device_undrift) {DomainExtentOutgrownLocal = 1;}
            return GX_RECEIVER_FAILED;
        }
        anomaly = flags_h[0];
        outside_extent = flags_h[3];
        if(outside_extent) {DomainExtentOutgrownLocal = 1;}
        extent_guard.disarm();
        if(gizmo_gpu_check_last_error("gx_recv_flags", 4) != 0) {return GX_RECEIVER_FAILED;}
        if(anomaly) {
            printf("gx_device_receiver_walk: task %d encountered an invalid tree index or node bound\n",
                   ThisTask);
            fflush(stdout);
            endrun(90001024);
            return GX_RECEIVER_FAILED;
        }
        return GX_RECEIVER_COMPLETED;
    };
    if(!resident_fast_epilogue && (!fast_direct_done || used_device_undrift)) {
        if(drain_device_flags() != GX_RECEIVER_COMPLETED) {return GX_RECEIVER_FAILED;}
    }
    if(fast_direct_done && !resident_fast_epilogue && !used_device_undrift) {
        extent_guard.disarm();
    }
    if(resident && status == GX_RECEIVER_COMPLETED && accepted_total == 0) {
        *device_send_size = 0;
    }
    if(resident_fast_epilogue) {
        int *slots_raw = nullptr;
        try {
            const auto exec = recv_exec;
            uint64_t *keys = resident_keys.data();
            const size_t slot_capacity = (size_t)std::min<int64_t>(accepted_total, resident_used);
            slots_raw = g_gx_recv_pool.acquire_send_slots(slot_capacity);
            if(!slots_raw) {
                /* Drain async drift + flags BEFORE declining so DomainExtentOutgrownLocal
                 * and malformed-tree checks are never lost and host replay sees fenced writes. */
                if(drain_device_flags() != GX_RECEIVER_COMPLETED) {return GX_RECEIVER_FAILED;}
                if(used_device_undrift) {
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(7711, "gx_device_receiver_walk: send-slot allocation failed after device drift",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    return GX_RECEIVER_FAILED;
                }
                return GX_RECEIVER_DECLINED;
            }
            int *const owners = slots_raw;
            const int *const anom_ptr = anomaly_d;
            const int *const out_ptr = outside_d;
            int n_unique = 0;
            if(lds_sort_max > 0 && resident_used <= lds_sort_max) {
                int pow2 = 1;
                while(pow2 < resident_used) {pow2 <<= 1;}
                UmDevI counts_ext(g_gx_recv_pool.env_displs_d, (size_t)n_tasks + 3u);
                using ExecSpace = Kokkos::DefaultExecutionSpace;
                using ScratchU64 = Kokkos::View<uint64_t *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                using ScratchI = Kokkos::View<int *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                using TeamMember = Kokkos::TeamPolicy<ExecSpace>::member_type;
                const int r_used = resident_used;
                const uint64_t *const fs_cnt_ptr = fast_direct_use_fs2 ? (g_gx_recv_pool.fast_status_d + 2) : nullptr;
                const bool r_sorted = resident_sorted;
                const int nt = n_tasks;
                const auto epilogue_functor = KOKKOS_LAMBDA(const TeamMember &team) {
                    const int tid = team.team_rank();
                    const int tsize = team.team_size();
                    ScratchU64 s_keys(team.team_scratch(0), pow2);
                    ScratchI s_tcnt(team.team_scratch(0), tsize);
                    const int live_used = fs_cnt_ptr
                        ? (int)((*fs_cnt_ptr < (uint64_t)r_used) ? *fs_cnt_ptr : (uint64_t)r_used)
                        : r_used;
                    for(int idx = tid; idx < pow2; idx += tsize) {
                        s_keys(idx) = (idx < live_used) ? keys[idx] : UINT64_MAX;
                    }
                    for(int t = tid; t < nt; t += tsize) {
                        counts_ext(t) = 0;
                    }
                    team.team_barrier();
                    if(!r_sorted && pow2 > 1) {
                        for(int k = 2; k <= pow2; k <<= 1) {
                            for(int j = k >> 1; j > 0; j >>= 1) {
                                for(int i = tid; i < pow2; i += tsize) {
                                    const int ixj = i ^ j;
                                    if(ixj > i) {
                                        const bool asc = ((i & k) == 0);
                                        const uint64_t a = s_keys(i);
                                        const uint64_t b = s_keys(ixj);
                                        if(asc ? (a > b) : (a < b)) {
                                            s_keys(i) = b;
                                            s_keys(ixj) = a;
                                        }
                                    }
                                }
                                team.team_barrier();
                            }
                        }
                    }
                    /* Chunked team-parallel unique compaction: preserves exact sorted owners[] order
                     * with only tsize*sizeof(int) extra LDS (keeps 4096-key gate on 48 KiB CUDA). */
                    const int chunk = (live_used > 0) ? ((live_used + tsize - 1) / tsize) : 0;
                    const int lo = (chunk > 0 && tid * chunk < live_used) ? (tid * chunk) : live_used;
                    const int hi = (lo + chunk < live_used) ? (lo + chunk) : live_used;
                    int my_cnt = 0;
                    for(int k = lo; k < hi; ++k) {
                        const uint64_t key = s_keys(k);
                        if(key == UINT64_MAX) {break;}
                        if(k == 0 || key != s_keys(k - 1)) {++my_cnt;}
                    }
                    s_tcnt(tid) = my_cnt;
                    team.team_barrier();
                    int total_uniq = 0;
                    Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, tsize),
                        [&](const int i, int &upd, const bool final) {
                            const int v = s_tcnt(i);
                            if(final) {s_tcnt(i) = upd;}
                            upd += v;
                        }, total_uniq);
                    team.team_barrier();
                    int dst = s_tcnt(tid);
                    for(int k = lo; k < hi; ++k) {
                        const uint64_t key = s_keys(k);
                        if(key == UINT64_MAX) {break;}
                        if(k == 0 || key != s_keys(k - 1)) {
                            owners[dst++] = (int)(uint32_t)key;
                            Kokkos::atomic_inc(&counts_ext((int)(key >> 32)));
                        }
                    }
                    team.team_barrier();
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        counts_ext(nt) = *anom_ptr;
                        counts_ext(nt + 1) = total_uniq;
                        counts_ext(nt + 2) = *out_ptr;
                    });
                };
                Kokkos::TeamPolicy<ExecSpace> probe_ep(exec, 1, epilogue_team_size);
                const size_t ep_sh = ScratchU64::shmem_size(pow2) + ScratchI::shmem_size(epilogue_team_size);
                probe_ep.set_scratch_size(0, Kokkos::PerTeam(ep_sh));
                int use_team = epilogue_team_size;
                bool lds_team_ok = true;
                if(!gizmo_gpu_default_space_is_host()) {
                    const int max_t = probe_ep.team_size_max(epilogue_functor, Kokkos::ParallelForTag());
                    if(max_t <= 0) {lds_team_ok = false;}
                    else if(use_team > max_t) {use_team = max_t;}
                }
                if(lds_team_ok) {
                    Kokkos::TeamPolicy<ExecSpace> policy(exec, 1, use_team);
                    policy.set_scratch_size(0, Kokkos::PerTeam(ScratchU64::shmem_size(pow2) + ScratchI::shmem_size(use_team)));
                    Kokkos::parallel_for("gx_recv_resident_sort_unique_small", policy, epilogue_functor);
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            g_gx_recv_pool.env_displs_pin, (size_t)n_tasks + 3u),
                        counts_ext);
                    exec.fence("gx_recv_resident_ready");
                    if(gizmo_gpu_check_last_error("gx_recv_resident_ready", resident_used) != 0) {
                        g_gx_recv_pool.release_send_slots(slots_raw);
                        return GX_RECEIVER_FAILED;
                    }
                    anomaly = g_gx_recv_pool.env_displs_pin[n_tasks];
                    n_unique = g_gx_recv_pool.env_displs_pin[n_tasks + 1];
                    outside_extent = g_gx_recv_pool.env_displs_pin[n_tasks + 2];
                    memcpy(device_send_counts, g_gx_recv_pool.env_displs_pin, (size_t)n_tasks * sizeof(int));
                } else {
                    /* Functor-specific team limit rejected LDS launch: materialize exact live fs[2]
                     * if deferred and run the general sort+scan epilogue cleanly. */
                    int live_n = resident_used;
                    if(fast_direct_use_fs2 && g_gx_recv_pool.fast_status_d && g_gx_recv_pool.fast_status_pin) {
                        Kokkos::deep_copy(exec,
                            Kokkos::View<uint64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                g_gx_recv_pool.fast_status_pin + 2, 1),
                            UmDevU64(g_gx_recv_pool.fast_status_d + 2, 1));
                        exec.fence("gx_recv_lds_fb_cnt");
                        const uint64_t raw_c = g_gx_recv_pool.fast_status_pin[2];
                        live_n = (raw_c < (uint64_t)resident_used) ? (int)raw_c : resident_used;
                    }
                    Kokkos::deep_copy(exec, counts_ext, 0);
                    if(live_n > 0) {
                        if(!resident_sorted) {Kokkos::sort(exec, UmDevU64(keys, live_n));}
                        Kokkos::parallel_scan("gx_recv_resident_unique", Kokkos::RangePolicy<>(exec, 0, live_n),
                            KOKKOS_LAMBDA(int k, int &offset, bool final) {
                                if(final && k == 0) {
                                    counts_ext(nt) = *anom_ptr;
                                    counts_ext(nt + 2) = *out_ptr;
                                }
                                const uint64_t key = keys[k];
                                if(key != UINT64_MAX && (k == 0 || key != keys[k - 1])) {
                                    if(final) {
                                        owners[offset] = (int)(uint32_t)key;
                                        Kokkos::atomic_inc(&counts_ext((int)(key >> 32)));
                                    }
                                    ++offset;
                                }
                            }, n_unique);
                    } else {
                        Kokkos::parallel_for("gx_recv_resident_flags_zero", Kokkos::RangePolicy<>(exec, 0, 1),
                            KOKKOS_LAMBDA(int) {
                                counts_ext(nt) = *anom_ptr;
                                counts_ext(nt + 2) = *out_ptr;
                            });
                        n_unique = 0;
                    }
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            g_gx_recv_pool.env_displs_pin, (size_t)n_tasks + 3u),
                        counts_ext);
                    exec.fence("gx_recv_resident_ready");
                    if(gizmo_gpu_check_last_error("gx_recv_resident_ready", live_n) != 0) {
                        g_gx_recv_pool.release_send_slots(slots_raw);
                        return GX_RECEIVER_FAILED;
                    }
                    anomaly = g_gx_recv_pool.env_displs_pin[n_tasks];
                    outside_extent = g_gx_recv_pool.env_displs_pin[n_tasks + 2];
                    memcpy(device_send_counts, g_gx_recv_pool.env_displs_pin, (size_t)n_tasks * sizeof(int));
                }
            } else {
                UmDevI counts_ext(g_gx_recv_pool.env_displs_d, (size_t)n_tasks + 3u);
                Kokkos::deep_copy(exec, counts_ext, 0);
                if(!resident_sorted) {Kokkos::sort(exec, UmDevU64(keys, resident_used));}
                const int nt = n_tasks;
                Kokkos::parallel_scan("gx_recv_resident_unique", Kokkos::RangePolicy<>(exec, 0, resident_used),
                    KOKKOS_LAMBDA(int k, int &offset, bool final) {
                        if(final && k == 0) {
                            counts_ext(nt) = *anom_ptr;
                            counts_ext(nt + 2) = *out_ptr;
                        }
                        const uint64_t key = keys[k];
                        if(key != UINT64_MAX && (k == 0 || key != keys[k - 1])) {
                            if(final) {
                                owners[offset] = (int)(uint32_t)key;
                                Kokkos::atomic_inc(&counts_ext((int)(key >> 32)));
                            }
                            ++offset;
                        }
                    }, n_unique);
                Kokkos::deep_copy(exec,
                    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        g_gx_recv_pool.env_displs_pin, (size_t)n_tasks + 3u),
                    counts_ext);
                exec.fence("gx_recv_resident_ready");
                if(gizmo_gpu_check_last_error("gx_recv_resident_ready", resident_used) != 0) {
                    g_gx_recv_pool.release_send_slots(slots_raw);
                    return GX_RECEIVER_FAILED;
                }
                anomaly = g_gx_recv_pool.env_displs_pin[n_tasks];
                outside_extent = g_gx_recv_pool.env_displs_pin[n_tasks + 2];
                memcpy(device_send_counts, g_gx_recv_pool.env_displs_pin, (size_t)n_tasks * sizeof(int));
            }
            if(outside_extent) {DomainExtentOutgrownLocal = 1;}
            extent_guard.disarm();
            if(anomaly) {
                g_gx_recv_pool.release_send_slots(slots_raw);
                printf("gx_device_receiver_walk: task %d encountered an invalid tree index or node bound\n",
                       ThisTask);
                fflush(stdout);
                endrun(90001024);
                return GX_RECEIVER_FAILED;
            }
            if(n_unique > 0) {*device_send_slots = slots_raw;}
            else {g_gx_recv_pool.release_send_slots(slots_raw);}
            *device_send_size = n_unique;
        } catch(...) {
            try {gizmo_gpu_fence_device();} catch(...) {
                if(used_device_undrift) {DomainExtentOutgrownLocal = 1;}
                g_gx_recv_pool.release_send_slots(slots_raw);
                return GX_RECEIVER_FAILED;
            }
            g_gx_recv_pool.release_send_slots(slots_raw);
            std::fill_n(device_send_counts, n_tasks, 0);
            if(drain_device_flags() != GX_RECEIVER_COMPLETED) {return GX_RECEIVER_FAILED;}
            if(used_device_undrift) {
                if(gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(7711, "gx_device_receiver_walk: epilogue exception after device drift",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                return GX_RECEIVER_FAILED;
            }
            return GX_RECEIVER_DECLINED;
        }
    }
    if(status == GX_RECEIVER_COMPLETED) {
        emit_gen_guard.armed = false;
    }
    if(status == GX_RECEIVER_COMPLETED && !recv_chain_counted) {
        g_gx_recv_chain_non_chain++;
    }
    if(g_gx_receiver_last_diag == GX_RECEIVER_DIAG_OTHER && status == GX_RECEIVER_COMPLETED && can_exact_gpu_accept) {
        g_gx_receiver_last_diag = used_device_undrift ? GX_RECEIVER_DIAG_UNDRIFT_DEVICE : GX_RECEIVER_DIAG_OK;
    }
    return status;
    } catch(const std::exception &) {
        try {gizmo_gpu_fence_device();} catch(...) {}
        if(!used_device_undrift && send_set && gx_send_set_can_decline(send_set)) {return GX_RECEIVER_DECLINED;}
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(7711, "gx_device_receiver_walk: exception after send-set emission or device drift",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        return GX_RECEIVER_FAILED;
    }
}

extern "C" int gx_device_receiver_trim_if_idle(void)
{
    int trimmed = gx_device_receiver_pool_trim_if_idle();
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
    trimmed |= gpu_ngb_filter_hii_trim_if_idle_();
#endif
    return trimmed;
}

void gx_device_receiver_release(void)
{
    (void)gx_device_receiver_pool_trim_if_idle();
}

void gx_recv_release_send_slots(int *ptr)
{
    g_gx_recv_pool.release_send_slots(ptr);
}

/* The ghost supply pool and its reverse map, selected where P[] lives (see gpu_neighbor_list.h).  The kernels read only
 * Type and Mass (sfc_pool_member) and no All.* field.  Declines (-1) before touching the outputs' contents in any way the
 * host path would not overwrite. */
int gizmo_gpu_build_supply_pool(int num_total, int type_bitmask, int **pool_out, int *j_to_pool_out)
{
    if(!pool_out || !j_to_pool_out || num_total <= 0 || !P) {return -1;}
    *pool_out = NULL;
    if(!gizmo_particle_storage_is_device_resident() ||
       !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) num_total)) {return -1;}
    const size_t map_b = (size_t) num_total * sizeof(int);
    if(!gizmo_device_has_room(2 * map_b, 0.5)) {return -1;}   /* the map, and the pool at its largest */
    int *d_map = (int *) gizmo_gpu_alloc_device(map_b, "gx_supply_map");
    if(!d_map) {return -1;}
    const struct particle_data *P_d = P;
    const int mask = type_bitmask;
    int n_pool = 0, *d_pool = NULL, *h_pool = NULL;
    bool ok = true;
    try {
        /* exclusive scan in index order: the slot a member gets is the one the host's ordered selection gives it */
        Kokkos::parallel_scan("gx_supply_pool_scan", Kokkos::RangePolicy<>(0, num_total),
            KOKKOS_LAMBDA(const int i, int &before, const bool final_pass) {
                const int member = sfc_pool_member(&P_d[i], mask);
                if(final_pass) {d_map[i] = member ? before : -1;}
                before += member;
            }, n_pool);
        if(n_pool > 0) {
            d_pool = (int *) gizmo_gpu_alloc_device((size_t) n_pool * sizeof(int), "gx_supply_pool");
            if(d_pool) {
                Kokkos::parallel_for("gx_supply_pool_fill", Kokkos::RangePolicy<>(0, num_total),
                    KOKKOS_LAMBDA(const int i) {const int s = d_map[i]; if(s >= 0) {d_pool[s] = i;}});
                Kokkos::fence("gx_supply_pool_fill");
            } else {ok = false;}
        }
    } catch(...) {
        try { Kokkos::fence("gx_supply_pool_recover"); }
        catch(...) {gizmo_fatal_fast_exit(7740, "gizmo_gpu_build_supply_pool: recovery fence failed after Kokkos exception");}
        ok = false;
    }
    if(ok && gizmo_gpu_check_last_error("gx_supply_pool", num_total)) {ok = false;}
    if(ok) {
        h_pool = (int *) malloc((size_t) (n_pool > 0 ? n_pool : 1) * sizeof(int));
        if(!h_pool) {ok = false;}
    }
    if(ok && !gizmo_gpu_copy_from_device_staged(j_to_pool_out, d_map, map_b)) {ok = false;}
    if(ok && n_pool > 0 && !gizmo_gpu_copy_from_device_staged(h_pool, d_pool, (size_t) n_pool * sizeof(int))) {ok = false;}
    if(d_pool) {gizmo_gpu_free_device_unfenced(d_pool);}
    gizmo_gpu_free_device_unfenced(d_map);
    if(!ok) {free(h_pool); return -1;}
    *pool_out = h_pool;
    return n_pool;
}


/* Per-TU init function: sets this TU's All_ptr to the shared UVM allocation */
