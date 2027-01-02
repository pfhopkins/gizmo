/* gpu_drift.cc
 *
 * Batched device drift. The bulk drift sites hand an index list to
 * drift_particles_batch, which compacts it to the particles that actually need
 * advancing and, when there are enough of them, runs the drift body on the device
 * over compact staged copies instead of walking P[] and CellP[] on the host.
 *
 * The body is the same one the host runs: drift_particle_impl in
 * core/drift_particle_functions.h. There is no second copy of the physics, and no
 * device-only approximation of any part of it.
 *
 * Routing is on the number of particles needing a drift, against the drift's own
 * offload count (GPU_OFFLOAD_DRIFT: a quarter of GPUElementOffloadMinCount unless
 * GPUDriftOffloadMinCount says otherwise). Below it the caller's work is done by the
 * ordinary host loop, so a step with few active particles pays nothing: no staging
 * buffers, no device memory, no copies.
 *
 * A drift that does not happen is a wrong position, not a missing improvement, so
 * every path that cannot reach the device -- no staging memory, no table mirror --
 * falls back to the host loop and still drifts every particle it was given.
 *
 * There are two device routes.  In-place runs the body over the canonical arrays
 * themselves and is used wherever those arrays are device-visible; the staged route
 * copies compact batches across and answers where they are not.  Both run the same
 * body on the same particles, and the choice is a property of the allocation model,
 * not a tuning knob.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <cfloat>
#include <climits>
#include <algorithm>
#include <array>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <Kokkos_Core.hpp>
#include <Kokkos_BitManipulation.hpp>
#include <Kokkos_Sort.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#ifndef SPECIAL_POINT_WEIGHTED_MOTION
#define GIZMO_TIMESTEP_WAKE_DEVICE
#endif
#include "../core/timestep_functions.h"
#undef GIZMO_TIMESTEP_WAKE_DEVICE
#include "../mesh/merge_split_functions.h"
#if (defined(GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF) && defined(GRAVTREE_SOURCE_LAZY_SUPPORTED)) \
    || (defined(SINK_WIND_SPAWN) && defined(GALSF_FB_MECHANICAL_SNE_SPAWN) && defined(GIZMO_TIMESTEP_STELLAR_AGE_DEVICE))
#if defined(GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF) && defined(GRAVTREE_SOURCE_LAZY_SUPPORTED)
#define GIZMO_DISTRIBUTED_IMF_WITH_NATIVE_DRIFT
#define GIZMO_DISTRIBUTED_IMF_DEVICE_TU
#endif
#include "../galaxy_sf/stellar_evolution_functions.h"
#ifdef GIZMO_DISTRIBUTED_IMF_DEVICE_TU
#undef GIZMO_DISTRIBUTED_IMF_DEVICE_TU
#endif
#endif
#if defined(SINK_WIND_SPAWN) && defined(GALSF_FB_MECHANICAL_SNE_SPAWN)
#include "../sinks/sink_sne_spawn_ready.h"
#endif
#define GIZMO_TIMESTEP_CONTROL_DEVICE
#include "timestep_control.h"
#undef GIZMO_TIMESTEP_CONTROL_DEVICE
#include "wakeup_sidecar.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../declarations/gpu_rng.h"
#include "../system/gpu_particles_arena.h"
#include "../mesh/gpu_dirty_tracker.h"
#include "../mesh/gpu_neighbor_list.h"
#include "drift_particle_functions.h"
#include "predict_functions.h"
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
#include "kick_functions.h"
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC pop_options
#endif
#include "../galaxy_sf/sfr_eval_core.h"
#include "../mesh/mode_b_local_walker.h"

/* Device-visible copy of the drift and gravkick tables for this translation unit.
   Per-TU because a device symbol cannot be shared across TUs without relocatable
   device code; the allocate-and-fill policy is shared, in the arena. */
static double *drift_kick_table_dev_ = NULL;
static int    *g_drift_inplace_idx   = NULL;
static size_t  g_drift_inplace_cap   = 0;
static const size_t DRIFT_INPLACE_IDX_RETAIN_CAP = 1024ULL * 1024ULL; /* 4 MiB retention cap */
static const size_t DRIFT_DEV_IDX_RETAIN_CAP     = 2ULL * 1024ULL * 1024ULL; /* 8 MiB retention cap */
static int    *g_drift_in_idx_dev    = NULL;
static size_t  g_drift_in_idx_cap    = 0;
static int    *g_drift_need_idx_dev  = NULL;
static size_t  g_drift_need_idx_cap  = 0;

static void gpu_drift_trim_oversized_scratch_(void)
{
    if(gizmo_controlled_stop_local_reason() != NULL) {return;}
    try {
        if(g_drift_in_idx_dev && g_drift_in_idx_cap > DRIFT_DEV_IDX_RETAIN_CAP) {
            gizmo_gpu_free_device(g_drift_in_idx_dev);
            g_drift_in_idx_dev = NULL;
            g_drift_in_idx_cap = 0;
        }
        if(g_drift_need_idx_dev && g_drift_need_idx_cap > DRIFT_DEV_IDX_RETAIN_CAP) {
            gizmo_gpu_free_device(g_drift_need_idx_dev);
            g_drift_need_idx_dev = NULL;
            g_drift_need_idx_cap = 0;
        }
    } catch(const std::exception &) {
        gizmo_request_controlled_stop(7739, "gpu_drift_trim_oversized_scratch_: device free failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
}

namespace {
void step_release_lists();
bool step_active_already_drifted(const int *active_ids_dev, int n_active, integertime time1);
void step_note_active_drifted(const int *active_ids_dev, int n_active, integertime time1);
}

void step_release_sink_filter_scratch();

void gpu_drift_workspace_release(void)
{
    step_release_lists();
    step_release_wakeups();
    step_release_sink_filter_scratch();
    if(g_drift_inplace_idx || g_drift_in_idx_dev || g_drift_need_idx_dev) {
        Kokkos::fence();
    }
    if(g_drift_inplace_idx) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_drift_inplace_idx);
        g_drift_inplace_idx = NULL;
        g_drift_inplace_cap = 0;
    }
    if(g_drift_in_idx_dev) {
        gizmo_gpu_free_device(g_drift_in_idx_dev);
        g_drift_in_idx_dev = NULL;
        g_drift_in_idx_cap = 0;
    }
    if(g_drift_need_idx_dev) {
        gizmo_gpu_free_device(g_drift_need_idx_dev);
        g_drift_need_idx_dev = NULL;
        g_drift_need_idx_cap = 0;
    }
}

/* Batch size, the same cap the cooling loop uses. What it buys is a bounded staging
   footprint: the helper holds this many compact structs on the host and again on the
   device while a call runs. Device stack depth is not the binding reason here -- the
   drift's equation-of-state call reads a cached composition rather than running
   cooling's iterative solve, so this chain is the shallower of the two, and a cap that
   is safe for cooling is safe for it. */
static const int GPU_DRIFT_BATCH_SIZE = 32768;

/* Drift idx[0..n_idx) to time1 on the host, the way the callers did before this
   entry existed. Threaded because all four bulk sites already threaded their loops
   and routing through here must not quietly serialise them; the body acts on one
   particle with no pair coupling and no random draws, so the indices being distinct
   is the whole of the argument. */
static void drift_particles_host_impl_(const int *idx, int n_idx, integertime time1, bool filter_ti)
{
    OTH_HOST_ACQ_SITE(DriftHost, n_idx > 0);
    OTH_HOT_DEP_IF(n_idx > 0);
    struct DriftKickTableView tables = drift_kick_table_view(DriftTable, GravKickTable,
            DriftTable_logTimeBegin, DriftTable_logTimeMax, All.Timebase_interval, All.ComovingIntegrationOn);
    struct EosTableView eos_tables = eos_tables_view();
    const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2], dlen = DomainLen;
    const bool update_shadow = (host_walk_shadow_is_populated() != 0);
    int any_outside = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256) reduction(|:any_outside) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_idx))
#endif
    for(int k = 0; k < n_idx; k++) {
        const int i = idx ? idx[k] : k;
        if(filter_ti && P[i].Ti_current == time1) {continue;}
        drift_particle_impl(i, time1, P, CellP, &tables, &eos_tables);
        if(update_shadow) {host_walk_shadow_update_particle(i);}
        if(position_outside_domain_extent(P[i].Pos[0], P[i].Pos[1], P[i].Pos[2], dc0, dc1, dc2, dlen)) {
            any_outside = 1;
        }
    }
    if(any_outside) {DomainExtentOutgrownLocal = 1;}
    if(n_idx > 0) {
        particle_arena::note_host_write(
            particle_arena::fields(particle_arena::FG_GEOM)
            | particle_arena::fields(particle_arena::FG_TIMEBIN)
            | particle_arena::fields(particle_arena::FG_HYDRO_PRIM)
            | particle_arena::fields(particle_arena::FG_THERM_COOL)
            | particle_arena::fields(particle_arena::FG_RT));
    }
    gpu_particles_arena_invalidate();
}

static void drift_particles_host_(const int *idx, int n_idx, integertime time1)
{
    drift_particles_host_impl_(idx, n_idx, time1, /*filter_ti=*/false);
}

/* The status every exit below reports. A controlled stop is first-set-wins and is
   never cleared, so a request raised anywhere in this call -- a trapped or failed
   kernel consumed by gizmo_gpu_check_last_error, a staging buffer or table mirror
   that could not be served -- is still standing here, and so is one that was
   already pending when the call began. Both mean the same thing to a caller: the
   run is draining and nothing about this particle set may be published.
   Deliberately conservative in the one harmless direction -- an unrelated pending
   stop reports failure, which costs a fallback on a run that is already ending. */
static int drift_batch_status_(void)
{
    return (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0;
}

#if defined(RADTRANSFER) || defined(COSMIC_RAY_FLUID) || defined(GENERAL_RELATIVITY) || \
    defined(EOS_ELASTIC) || defined(MHD_NON_IDEAL_EVOLVED_FLUX)
#define GIZMO_DRIFT_USE_HBM_SLABS 1
#else
#define GIZMO_DRIFT_USE_HBM_SLABS 0
#endif

#if GIZMO_DRIFT_USE_HBM_SLABS
/* Chunked HBM slab streaming for heavy multi-field drift bodies under system-memory particle
 * storage (131k slots = ~380 MB transient HBM, allocated via gizmo_gpu_alloc_device and released
 * on return). Lightweight physics builds touch only a small fraction of P/CellP and stay in-place
 * over coherent C2C; multi-field physics (RT/CR/GR/elastic/non-ideal MHD) touch broad swaths of
 * CellP where coalesced 16-byte HBM streaming is ~1.7-2x faster. */
static const int DRIFT_HBM_SLAB_N = 131072;
static const int DRIFT_HBM_MIN_N  = 65536;

struct alignas(16) DriftHbmCopy16 { uint64_t a, b; };

template <typename T>
struct DriftHbmStreamCopyFunctor {
    T       *dst;
    const T *src;
    KOKKOS_INLINE_FUNCTION void operator()(const size_t i) const { dst[i] = src[i]; }
};

static inline void drift_stream_copy_hbm_(void *dst, const void *src, size_t nbytes)
{
    if(nbytes == 0) {return;}
    const uintptr_t align_mask =
        (reinterpret_cast<uintptr_t>(dst) |
         reinterpret_cast<uintptr_t>(src) |
         static_cast<uintptr_t>(nbytes));
    if((align_mask & 15u) == 0u) {
        Kokkos::parallel_for("drift_hbm_copy16",
            Kokkos::RangePolicy<size_t>(0, nbytes >> 4),
            DriftHbmStreamCopyFunctor<DriftHbmCopy16>{
                static_cast<DriftHbmCopy16 *>(dst),
                static_cast<const DriftHbmCopy16 *>(src)});
    } else if((align_mask & 7u) == 0u) {
        Kokkos::parallel_for("drift_hbm_copy8",
            Kokkos::RangePolicy<size_t>(0, nbytes >> 3),
            DriftHbmStreamCopyFunctor<uint64_t>{
                static_cast<uint64_t *>(dst),
                static_cast<const uint64_t *>(src)});
    } else {
        Kokkos::parallel_for("drift_hbm_copy1",
            Kokkos::RangePolicy<size_t>(0, nbytes),
            DriftHbmStreamCopyFunctor<unsigned char>{
                static_cast<unsigned char *>(dst),
                static_cast<const unsigned char *>(src)});
    }
}

static int drift_particles_hbm_slabs_(const int *needs_data, int n_need,
                                      integertime time1,
                                      const struct DriftKickTableView &tables,
                                      const struct EosTableView &eos_tables)
{
    if(gizmo_gpu_default_space_is_host() || n_need < DRIFT_HBM_MIN_N) {return 0;}
    int min_i = needs_data[0], max_i = needs_data[0];
    for(int k = 1; k < n_need; k++) {
        const int idx = needs_data[k];
        if(idx < min_i) {min_i = idx;}
        if(idx > max_i) {max_i = idx;}
    }
    const long long span = (long long) max_i - (long long) min_i + 1LL;
    if(span <= 0 || (long long) n_need * 2LL < span) {return 0;}

    const int has_gas_storage = (All.MaxPartGas > 0 && CellP != NULL) ? 1 : 0;
    const size_t bytes_per_slot = sizeof(struct particle_data) + (has_gas_storage ? sizeof(struct gas_cell_data) : 0);
    const size_t max_slab_by_mem = (384ULL * 1024ULL * 1024ULL) / (bytes_per_slot > 0 ? bytes_per_slot : 1);
    int max_slab_n = (max_slab_by_mem < (size_t)DRIFT_HBM_SLAB_N) ? (int)max_slab_by_mem : DRIFT_HBM_SLAB_N;
    if(max_slab_n < 4096) {max_slab_n = 4096;}
    const int slab_n = (span < (long long) max_slab_n) ? (int) span : max_slab_n;
    const int n_slabs = (int) ((span + (long long) slab_n - 1LL) / (long long) slab_n);
    const int contiguous_span = (span == (long long) n_need) ? 1 : 0;
    std::vector<int> slab_counts;
    std::vector<int> slab_offs;
    std::vector<int> local_idx;
    int max_sparse_k = 0;
    if(!contiguous_span) {
        try {
            slab_counts.assign((size_t) n_slabs, 0);
            slab_offs.assign((size_t) n_slabs + 1u, 0);
            for(int k = 0; k < n_need; k++) {slab_counts[(size_t) ((needs_data[k] - min_i) / slab_n)]++;}
            for(int s = 0; s < n_slabs; s++) {slab_offs[(size_t) s + 1u] = slab_offs[(size_t) s] + slab_counts[(size_t) s];}
            local_idx.resize((size_t) n_need);
            std::vector<int> cur = slab_offs;
            for(int k = 0; k < n_need; k++) {
                const int i = needs_data[k];
                const int s = (i - min_i) / slab_n;
                local_idx[(size_t) cur[(size_t) s]++] = i - (min_i + s * slab_n);
            }
        } catch(const std::bad_alloc &) {
            return 0;
        }
        for(int s = 0; s < n_slabs; s++) {
            const int lo = min_i + s * slab_n;
            const int cnt = ((max_i + 1) - lo < slab_n) ? ((max_i + 1) - lo) : slab_n;
            if(slab_counts[(size_t) s] < cnt && slab_counts[(size_t) s] > max_sparse_k) {
                max_sparse_k = slab_counts[(size_t) s];
            }
        }
    }
    const size_t need_dev_bytes = (size_t) slab_n * bytes_per_slot + (size_t) max_sparse_k * sizeof(int);
    if(!gizmo_device_has_room(need_dev_bytes, 0.5)) {return 0;}
    struct particle_data *slab_p = (struct particle_data *) gizmo_gpu_alloc_device(
        (size_t) slab_n * sizeof(struct particle_data), "drift_hbm_P");
    if(!slab_p) {return 0;}
    struct gas_cell_data *slab_c = NULL;
    if(has_gas_storage) {
        slab_c = (struct gas_cell_data *) gizmo_gpu_alloc_device(
            (size_t) slab_n * sizeof(struct gas_cell_data), "drift_hbm_CellP");
        if(!slab_c) {gizmo_gpu_free_device(slab_p); return 0;}
    }
    int *idx_dev = NULL;
    if(max_sparse_k > 0) {
        idx_dev = (int *) gizmo_gpu_alloc_device((size_t) max_sparse_k * sizeof(int), "drift_hbm_idx");
        if(!idx_dev) {
            if(slab_c) {gizmo_gpu_free_device(slab_c);}
            gizmo_gpu_free_device(slab_p);
            return 0;
        }
    }

    const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2], dlen = DomainLen;
    int any_outside = 0;
    for(int s = 0; s < n_slabs; s++) {
        const int lo = min_i + s * slab_n;
        const int cnt = ((max_i + 1) - lo < slab_n) ? ((max_i + 1) - lo) : slab_n;
        const int nk = contiguous_span ? cnt : slab_counts[(size_t) s];
        if(nk <= 0) {continue;}
        drift_stream_copy_hbm_(slab_p, P + lo, (size_t) cnt * sizeof(struct particle_data));

        int gas_cnt = 0;
        if(has_gas_storage && lo < All.MaxPartGas) {
            const int gas_cap = ((All.MaxPartGas - lo) < cnt) ? (All.MaxPartGas - lo) : cnt;
            struct particle_data *kp_scan = slab_p;
            int max_gas_j = -1;
            Kokkos::parallel_reduce("drift_hbm_max_gas", Kokkos::RangePolicy<int>(0, gas_cap),
                KOKKOS_LAMBDA(int j, int &lmax) {
                    if(kp_scan[j].Type == 0 && j > lmax) {lmax = j;}
                }, Kokkos::Max<int>(max_gas_j));
            if(max_gas_j >= 0) {
                gas_cnt = max_gas_j + 1;
                drift_stream_copy_hbm_(slab_c, CellP + lo, (size_t) gas_cnt * sizeof(struct gas_cell_data));
            }
        }

        struct particle_data *kp = slab_p;
        struct gas_cell_data *kc = (gas_cnt > 0) ? slab_c : NULL;
        const int base_lo = lo;
        int n_outside = 0;
        if(nk == cnt) {
            n_outside = gizmo_gpu_kernel_launch_count("drift_particles_hbm_slab", cnt,
                KOKKOS_LAMBDA(int j, int &out_cnt) {
                    drift_particle_impl(j, time1, kp, kc, &tables, &eos_tables, base_lo + j);
                    if(position_outside_domain_extent(kp[j].Pos[0], kp[j].Pos[1], kp[j].Pos[2], dc0, dc1, dc2, dlen)) {
                        out_cnt++;
                    }
                }, lo);
        } else {
            Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(
                local_idx.data() + slab_offs[(size_t) s], (size_t) nk);
            Kokkos::View<int *, Kokkos::DefaultExecutionSpace::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(
                idx_dev, (size_t) nk);
            Kokkos::deep_copy(d_v, h_v);
            const int *kidx = idx_dev;
            n_outside = gizmo_gpu_kernel_launch_count("drift_particles_hbm_idx_slab", nk,
                KOKKOS_LAMBDA(int k, int &out_cnt) {
                    const int j = kidx[k];
                    drift_particle_impl(j, time1, kp, kc, &tables, &eos_tables, base_lo + j);
                    if(position_outside_domain_extent(kp[j].Pos[0], kp[j].Pos[1], kp[j].Pos[2], dc0, dc1, dc2, dlen)) {
                        out_cnt++;
                    }
                }, slab_offs[(size_t) s]);
        }
        if(n_outside > 0) {any_outside = 1;}
        drift_stream_copy_hbm_(P + lo, slab_p, (size_t) cnt * sizeof(struct particle_data));
        if(gas_cnt > 0) {
            drift_stream_copy_hbm_(CellP + lo, slab_c, (size_t) gas_cnt * sizeof(struct gas_cell_data));
        }
    }
    Kokkos::fence("drift_particles_hbm_done");
    gizmo_gpu_check_last_error("drift_particles_hbm_copyback", n_need, 0);
    if(any_outside) {DomainExtentOutgrownLocal = 1;}
    if(idx_dev) {gizmo_gpu_free_device(idx_dev);}
    if(slab_c) {gizmo_gpu_free_device(slab_c);}
    gizmo_gpu_free_device(slab_p);
    /* Mirror the staged route's post-condition check: if any device kernel failed,
     * finish any particle whose Ti_current did not reach time1 on the host. */
    int n_undrifted = 0;
    for(int k = 0; k < n_need; k++) {
        if(P[needs_data[k]].Ti_current != time1) {n_undrifted++;}
    }
    if(n_undrifted > 0) {
        std::vector<int> undrifted;
        undrifted.reserve((size_t) n_undrifted);
        for(int k = 0; k < n_need; k++) {
            if(P[needs_data[k]].Ti_current != time1) {undrifted.push_back(needs_data[k]);}
        }
        drift_particles_host_(undrifted.data(), (int) undrifted.size(), time1);
    }
    host_walk_shadow_update_indices(needs_data, n_need);
    gpu_particles_arena_invalidate();
    return 1;
}
#endif

/* Preflight the TU-static drift/gravkick table mirror before a caller enqueues
 * frame H2D / drift kernels (no kernel launch, no particle acquire, stop_on_oom=false).
 * Returns: 0 when ready (or non-comoving), -1 on prelaunch refusal / OOM. */
int gpu_drift_prepare_unique_async(void)
{
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    constexpr bool shared_accessible =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible;
    if(!shared_accessible || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host() || All.GPUDriftOffloadMinCount == INT_MAX) {
        return -1;
    }
    struct DriftKickTableView tables;
    return (drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables, /*stop_on_oom=*/false) == 0) ? 0 : -1;
#else
    return -1;
#endif
}

/* Stream-ordered device-only drift for an already-deduplicated device index list
 * (e.g. gx_device_receiver_walk's or ngb_collect_behind_gpu's behind candidates).
 * Zero H2D copy, zero compaction scan, zero trailing fence; optional indirect
 * device count (`count_dev`) and in-kernel GPU spatial dirty marking eliminate
 * host readback fences completely on discrete HBM.
 * Returns: 0 on success, -1 on prelaunch refusal (safe to fall back), >0 on postlaunch failure. */
int drift_particles_device_unique_async(const int *idx_dev, int n_idx, integertime time1,
                                        int *outside_flag_dev, bool mark_dirty_spatial,
                                        const int *count_dev, bool defer_shadow_dirty,
                                        int launch_hint, int *advanced_flag_dev)
{
    if(n_idx <= 0) {return 0;}
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    constexpr bool shared_accessible =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible;
    if(!shared_accessible || !idx_dev || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host() || All.GPUDriftOffloadMinCount == INT_MAX) {
        return -1;
    }
    /* On coherent memory, indirect device count would prevent exact O(n_idx) shadow update;
     * refuse prelaunch so coherent callers pass an exact n_idx. */
    if(count_dev && gizmo_gpu_memory_is_host_coherent()) {return -1;}
    struct EosTableView eos_tables = eos_tables_view();
    struct DriftKickTableView tables;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables) != 0) {return -1;}
    const auto dirty_targets = mark_dirty_spatial
        ? gpu_dirty_tracker_device_targets(GPU_DIRTY_FIELD_SPATIAL)
        : GpuDirtyDeviceTargets{};
    using namespace particle_arena;
    DevicePhase phase{};
    bool phase_open = false;
    bool launched = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace exec;
        phase = device_begin(fields(FG_HYDRO_ACCUM),
                             fields(FG_GEOM) | fields(FG_TIMEBIN) | fields(FG_HYDRO_PRIM) | fields(FG_THERM_COOL) | fields(FG_RT),
                             "drift_unique_async");
        phase_open = true;
        auto *kp = phase.p;
        auto *kc = phase.cell;
        const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2], dlen = DomainLen;
        const bool do_dirty = (mark_dirty_spatial && dirty_targets.size > 0);
        int launch_n = n_idx;
        if(count_dev) {
            if(launch_hint > 0 && launch_hint < launch_n) {launch_n = launch_hint;}
            if(launch_n > 65536) {launch_n = 65536;}
            if(launch_n < 1) {launch_n = 1;}
        }
        const int cap_n = n_idx;
        launched = true;
#ifdef KOKKOS_ENABLE_HIP
        using DriftUniquePolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>;
#else
        using DriftUniquePolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;
#endif
        Kokkos::parallel_for("drift_particles_unique_inplace", DriftUniquePolicy(exec, 0, launch_n),
            KOKKOS_LAMBDA(int tid) {
                const int n_live_raw = count_dev ? *count_dev : cap_n;
                const int n_live = (n_live_raw < cap_n) ? n_live_raw : cap_n;
                if(n_live <= 0) {return;}
                for(int64_t k = (int64_t)tid; k < (int64_t)n_live; k += (int64_t)launch_n) {
                    const int i = idx_dev[k];
                    if(i < 0 || kp[i].Ti_current == time1) {continue;}
                    drift_particle_impl<true>(i, time1, kp, kc, &tables, &eos_tables);
                    if(advanced_flag_dev) {Kokkos::atomic_store(advanced_flag_dev, 1);}
                    if(do_dirty) {gpu_dirty_mark_device(dirty_targets, i);}
                    if(outside_flag_dev && position_outside_domain_extent(kp[i].Pos[0], kp[i].Pos[1], kp[i].Pos[2], dc0, dc1, dc2, dlen)) {
                        Kokkos::atomic_store(outside_flag_dev, 1);
                    }
                }
            });
        device_end(phase);
        phase_open = false;
        if(gizmo_gpu_memory_is_host_coherent()) {
            host_walk_shadow_update_device_indices(idx_dev, n_idx);
        } else if(!defer_shadow_dirty) {
            host_walk_shadow_mark_dirty_epoch();
        }
        return 0;
    } catch(const std::exception &) {
        try {
            Kokkos::DefaultExecutionSpace().fence("drift_unique_async_err");
        } catch(const std::exception &) {
            if(launched) {
                gizmo_fatal_hard_exit_reviewed(90001017,
                    "drift_particles_device_unique_async: recovery fence failed with writes in flight",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        if(phase_open) {device_end(phase);}
        if(launched) {
            gizmo_request_controlled_stop(7739, "drift_particles_device_unique_async: in-place drift exception",
                                          __FILE__, __LINE__, __FUNCTION__);
            return 1;
        }
        return -1;
    }
#else
    (void)idx_dev; (void)time1; (void)outside_flag_dev; (void)mark_dirty_spatial; (void)count_dev; (void)defer_shadow_dirty; (void)launch_hint; (void)advanced_flag_dev;
    return -1;
#endif
}

int gpu_drift_check_device_error(const char *tag, int n)
{
    return gizmo_gpu_check_last_error(tag, n, 0);
}

const int *gpu_drift_device_error_flag_ptr(void)
{
#if defined(GIZMO_GPU_COMPILER)
    if(!gizmo_gpu_is_host_backend() && Kokkos::is_initialized()) {
        return &gizmo_gpu_err_sentinel.set;
    }
#endif
    return nullptr;
}

/* A null idx means the contiguous range [0, n_idx), which is what the full-drift
   site hands over: materialising an identity array there would be an extra
   allocation and an extra pass to say nothing. */
int drift_particles_batch(const int *idx, int n_idx, integertime time1,
                          int *out_drifted, int *out_n_drifted)
{
    if(out_n_drifted) {*out_n_drifted = 0;}
    if(n_idx <= 0) {return drift_batch_status_();}

    /* Fast GPU stable compaction + in-place drift path for device-resident particle storage:
     * eliminates host reads of P[i].Ti_current (which would cross Infinity Fabric / trigger
     * XNACK faults on discrete HIP) while preserving exact input order for out_drifted and
     * routing tiny survivor sets back to host OpenMP. */
    constexpr bool shared_accessible = Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible;
    const bool allow_discrete_batch = step_discrete_particle_storage()
        && All.GPUDriftOffloadMinCount != INT_MAX;
    if(shared_accessible && gizmo_particle_storage_is_device_resident()
       && (allow_discrete_batch || gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, n_idx)))
    {
        const size_t want = (size_t)n_idx;
        try {
            if(idx != NULL && (g_drift_in_idx_cap < want || !g_drift_in_idx_dev)) {
                int *nb = (int *) gizmo_gpu_alloc_device(want * sizeof(int), "drift_in_idx_dev");
                if(nb) {
                    if(g_drift_in_idx_dev) {gizmo_gpu_free_device(g_drift_in_idx_dev);}
                    g_drift_in_idx_dev = nb;
                    g_drift_in_idx_cap = want;
                }
            }
            if(g_drift_need_idx_cap < want || !g_drift_need_idx_dev) {
                int *nb = (int *) gizmo_gpu_alloc_device(want * sizeof(int), "drift_need_idx_dev");
                if(nb) {
                    if(g_drift_need_idx_dev) {gizmo_gpu_free_device(g_drift_need_idx_dev);}
                    g_drift_need_idx_dev = nb;
                    g_drift_need_idx_cap = want;
                }
            }
        } catch(const std::exception &) {
            gizmo_request_controlled_stop(7739, "drift_particles_batch: scratch growth free failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return drift_batch_status_();
        }
        const int in_ok = (idx == NULL) || (g_drift_in_idx_dev && g_drift_in_idx_cap >= want);
        if(in_ok && g_drift_need_idx_dev && g_drift_need_idx_cap >= want) {
            const Kokkos::DefaultExecutionSpace exec;
            using UmDevInt   = Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using UmHostCInt = Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            int n_need = 0;
            int scan_ok = 0;
            struct particle_data *kp = P;
            try {
                if(idx != NULL) {
                    Kokkos::deep_copy(exec, UmDevInt(g_drift_in_idx_dev, want), UmHostCInt(idx, want));
                }
                const int *d_in = idx ? g_drift_in_idx_dev : NULL;
                int *d_need     = g_drift_need_idx_dev;
                Kokkos::parallel_scan("drift_compact_scan_gpu", Kokkos::RangePolicy<>(exec, 0, n_idx),
                    KOKKOS_LAMBDA(const int k, int &running_pos, const bool final_pass) {
                        const int i = d_in ? d_in[k] : k;
                        const int take = (kp[i].Ti_current != time1) ? 1 : 0;
                        if(final_pass && take) {
                            d_need[running_pos] = i;
                        }
                        running_pos += take;
                    }, n_need);
                exec.fence("drift_compact_scan");
                if(out_drifted && n_need > 0) {
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(out_drifted, (size_t)n_need),
                                      Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_drift_need_idx_dev, (size_t)n_need));
                    exec.fence("drift_compact_out");
                }
                scan_ok = 1;
            } catch(const std::exception &) {
                try {
                    exec.fence("drift_compact_err");
                } catch(const std::exception &) {
                    gizmo_fatal_hard_exit_reviewed(90001016,
                        "drift_particles_batch: compaction recovery fence failed; terminating without reusing/freeing in-flight scratch",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                gpu_drift_trim_oversized_scratch_();
                scan_ok = 0;
            }

            if(scan_ok) {
                if(out_n_drifted) {*out_n_drifted = n_need;}
                if(n_need <= 0) {
                    gpu_drift_trim_oversized_scratch_();
                    return drift_batch_status_();
                }

                auto fallback_host_drifted = [&]() -> int {
                    if(out_drifted) {
                        drift_particles_host_(out_drifted, n_need, time1);
                        return 1;
                    }
                    std::vector<int> host_need;
                    try {
                        host_need.resize((size_t)n_need);
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(host_need.data(), (size_t)n_need),
                                          Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_drift_need_idx_dev, (size_t)n_need));
                        exec.fence("drift_compact_fb");
                    } catch(const std::exception &) {
                        try {
                            exec.fence("drift_compact_fb_err");
                        } catch(const std::exception &) {
                            gizmo_fatal_hard_exit_reviewed(90001018,
                                "drift_particles_batch: host fallback copy recovery fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        return 0;
                    }
                    drift_particles_host_(host_need.data(), n_need, time1);
                    return 1;
                };

                /* Tiny survivor set: run host OpenMP on coherent/host storage,
                 * but stay resident on discrete HBM to avoid CPU XNACK bounces. */
                if(!allow_discrete_batch && !gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, n_need)) {
                    if(fallback_host_drifted()) {
                        gpu_drift_trim_oversized_scratch_();
                        return drift_batch_status_();
                    }
                }

                struct EosTableView eos_tables = eos_tables_view();
                struct DriftKickTableView tables;
                if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables) != 0) {
                    if(!fallback_host_drifted()) {
                        gizmo_request_controlled_stop(7739, "drift_particles_batch: host fallback allocation failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    gpu_drift_trim_oversized_scratch_();
                    return drift_batch_status_();
                }

                struct gas_cell_data *kc = CellP;
                const int *kidx = g_drift_need_idx_dev;
                const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2], dlen = DomainLen;
                int n_outside_extent = 0;
                bool inplace_ok = false;
                bool inplace_launched = false;
                try {
                    GIZMO_GPU_ENSURE_ALL_FRESH();
                    inplace_launched = true;
                    n_outside_extent = gizmo_gpu_kernel_launch_count("drift_particles_inplace", n_need, KOKKOS_LAMBDA(int k, int &n_outside) {
                        const int i = kidx[k];
                        drift_particle_impl(i, time1, kp, kc, &tables, &eos_tables);
                        if(position_outside_domain_extent(kp[i].Pos[0], kp[i].Pos[1], kp[i].Pos[2], dc0, dc1, dc2, dlen)) {n_outside++;}
                    });
                    inplace_ok = true;
                } catch(const std::exception &) {
                    try {
                        exec.fence("drift_inplace_err");
                    } catch(const std::exception &) {
                        if(inplace_launched) {
                            gizmo_fatal_hard_exit_reviewed(90001017,
                                "drift_particles_batch: in-place drift recovery fence failed with writes in flight",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                    }
                    gizmo_request_controlled_stop(7739, "drift_particles_batch: in-place drift exception",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                if(!inplace_ok) {
                    /* Already stopping via controlled stop 7739; skip scratch trim so a throwing
                     * device-free fence cannot bypass the caller's collective stop poll. */
                    gpu_particles_arena_invalidate();
                    return drift_batch_status_();
                }
                if(n_outside_extent > 0) {DomainExtentOutgrownLocal = 1;}
                host_walk_shadow_update_device_indices(kidx, n_need);
                gpu_drift_trim_oversized_scratch_();
                particle_arena::note_host_write(
                    particle_arena::fields(particle_arena::FG_GEOM)
                    | particle_arena::fields(particle_arena::FG_TIMEBIN)
                    | particle_arena::fields(particle_arena::FG_HYDRO_PRIM)
                    | particle_arena::fields(particle_arena::FG_THERM_COOL)
                    | particle_arena::fields(particle_arena::FG_RT));
                gpu_particles_arena_invalidate();
                return drift_batch_status_();
            }
        }
        gpu_drift_trim_oversized_scratch_();
    }

    /* Compact to the particles that are not already at time1. The drift body returns
       immediately for the rest, so staging them would be copying a whole struct each
       way to do nothing. At the full-drift site this pass is O(NumPart) at a site that
       is already O(NumPart) by definition; the other sites filter a list they hold. */
    /* The one allocation is made before the scan and caught: a caller may be inside a window with no
       collectives, where an allocation failure has to become a controlled stop taken by every rank
       rather than an exception that ends this one.  Each index writes its own slot -- the particle, or
       -1 when it is already current -- so nothing grows inside the parallel region, whatever team size
       OpenMP provides; a stable compaction then keeps the list in index order at any thread count. */
    /* When the resolved drift policy routes the full input set to host OpenMP and the
     * caller does not request the compacted drifted list, avoid allocating or serially
     * compacting needs_drift by filtering Ti_current inline inside the host OMP loop. */
    if(out_drifted == NULL && out_n_drifted == NULL && !gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, n_idx)) {
        drift_particles_host_impl_(idx, n_idx, time1, /*filter_ti=*/true);
        return drift_batch_status_();
    }

    std::vector<int> needs_drift;
    try {needs_drift.resize((size_t) n_idx);}
    catch(const std::bad_alloc &) {
        printf("drift_particles_batch: task %d could not reserve the work list for %d particles\n", ThisTask, n_idx);
        fflush(stdout);
        gizmo_request_controlled_stop(7739, "drift_particles_batch: could not allocate its work list",
                                      __FILE__, __LINE__, __FUNCTION__);
        return drift_batch_status_();
    }
    int *slot = needs_drift.data();
    OTH_HOST_ACQ_SITE(DriftHostSelection, n_idx > 0);
    OTH_HOT_DEP_IF(n_idx > 0);
    /* Threaded above a handful of indices: the full-drift site hands over every particle, and reading
       Ti_current out of the particle array is a strided pass over the whole of it, which is a large part
       of what running the drift in bulk is meant to remove. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_idx))
#endif
    for(int k = 0; k < n_idx; k++)
    {
        const int i = idx ? idx[k] : k;
        slot[k] = (P[i].Ti_current != time1) ? i : -1;
    }
    int n_kept = 0;
    for(int k = 0; k < n_idx; k++) {if(slot[k] >= 0) {slot[n_kept++] = slot[k];}}
    needs_drift.resize((size_t) n_kept);
    const int n_need = (int) needs_drift.size();
    /* Hand back the compaction this routine already had to perform, so a caller
       with per-advanced-particle follow-up does not recompute it. memmove, not
       memcpy: the caller is allowed to point this at its own input array, and the
       compaction is a leftward move within it. */
    if(out_n_drifted) {*out_n_drifted = n_need;}
    if(out_drifted && n_need > 0) {
        memmove(out_drifted, needs_drift.data(), (size_t) n_need * sizeof(int));
    }
    if(n_need <= 0) {return drift_batch_status_();}

    /* Tiny-N and everything below the resolved drift offload threshold run directly on host OpenMP.
       (On non-in-place particle storage where neither GPUDriftOffloadMinCount nor
       GPUElementOffloadMinCount is set, gpu_offload_resolve defaults GPU_OFFLOAD_DRIFT to INT_MAX
       so host-placed storage stays on OpenMP while honoring any explicit user threshold or 0.) */
    if(!gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, n_need)) {
        drift_particles_host_(needs_drift.data(), n_need, time1);
        return drift_batch_status_();
    }

    try {
    GIZMO_GPU_ENSURE_ALL_FRESH();

    /* Built on the host, captured by value: the owners are host globals and a
       kernel that reached for one would read host memory silently. */
    struct EosTableView eos_tables = eos_tables_view();

    struct DriftKickTableView tables;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables) != 0) {
        drift_particles_host_(needs_drift.data(), n_need, time1);
        return drift_batch_status_();
    }

    /* Drift the canonical arrays where they already live.  Same body, same particles,
       same physics as the staged route below -- the difference is that nothing is
       copied: the index list crosses at 4 bytes per particle instead of a full
       particle_data + gas_cell_data round trip each way.  Measured on Frontier, the
       staged round trip is dominated by the host-side gather and scatter of whole
       structs, which this removes outright rather than making cheaper.

       Legal only under the allocation model that makes the canonical arrays
       device-visible: allocate.cc serves P and CellP from gpu_particles_uvm_alloc,
       which allocates in GIZMO_KOKKOS_SHARED_SPACE, and the arena holds an alias of
       them rather than a copy.  The test is on that model rather than on a pointer,
       because a pointer carries no record of the space it came from.  Where the model
       does not hold this block is not entered and the staged route answers, out of
       buffers it owns. */
    if(Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace,
                                  GIZMO_KOKKOS_SHARED_SPACE>::accessible)
    {
#if GIZMO_DRIFT_USE_HBM_SLABS
        if(gizmo_particle_storage_is_host_resident() &&
           drift_particles_hbm_slabs_(needs_drift.data(), n_need, time1, tables, eos_tables)) {
            return drift_batch_status_();
        }
#endif
        int *idx_dev = NULL;
        int idx_owned = 0;
        const size_t want_idx = (size_t)n_need;
        if(want_idx <= DRIFT_INPLACE_IDX_RETAIN_CAP) {
            if(g_drift_inplace_cap < want_idx || !g_drift_inplace_idx) {
                size_t new_cap = (g_drift_inplace_cap > 0) ? g_drift_inplace_cap : 4096ULL;
                while(new_cap < want_idx && new_cap < DRIFT_INPLACE_IDX_RETAIN_CAP) {new_cap *= 2ULL;}
                if(new_cap > DRIFT_INPLACE_IDX_RETAIN_CAP) {new_cap = DRIFT_INPLACE_IDX_RETAIN_CAP;}
                int *nb = (int *) gizmo_gpu_alloc_shared(new_cap * sizeof(int), "drift_inplace_idx");
                if(!nb && new_cap > want_idx) {
                    new_cap = want_idx;
                    nb = (int *) gizmo_gpu_alloc_shared(new_cap * sizeof(int), "drift_inplace_idx");
                }
                if(nb) {
                    if(g_drift_inplace_idx) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_drift_inplace_idx);}
                    g_drift_inplace_idx = nb;
                    g_drift_inplace_cap = new_cap;
                }
            }
            if(g_drift_inplace_cap >= want_idx && g_drift_inplace_idx) {idx_dev = g_drift_inplace_idx;}
        } else {
            idx_dev = (int *) gizmo_gpu_alloc_shared(want_idx * sizeof(int), "drift_inplace_idx");
            if(idx_dev) {idx_owned = 1;}
        }
        if(!idx_dev) {   /* no shared memory for the index list: the particles still
                            have to be drifted, so the host loop takes them. */
            drift_particles_host_(needs_drift.data(), n_need, time1);
            return drift_batch_status_();
        }
        memcpy(idx_dev, needs_drift.data(), want_idx * sizeof(int));
        /* Captured by value: a lambda reaching for the P/CellP globals would read
           host memory silently on device. */
        struct particle_data *kp = P;
        struct gas_cell_data *kc = CellP;
        const int *kidx = idx_dev;
        const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2], dlen = DomainLen;
        /* Counts the particles this drift moved outside the domain extent, the same test the host
           drift makes; returned by the reduction, so no device flag has to be read back. */
        const int n_outside_extent = gizmo_gpu_kernel_launch_count("drift_particles_inplace", n_need, KOKKOS_LAMBDA(int k, int &n_outside) {
            drift_particle_impl(kidx[k], time1, kp, kc, &tables, &eos_tables);
            const int i = kidx[k];
            if(position_outside_domain_extent(kp[i].Pos[0], kp[i].Pos[1], kp[i].Pos[2], dc0, dc1, dc2, dlen)) {n_outside++;}
        });
        if(n_outside_extent > 0) {DomainExtentOutgrownLocal = 1;}
        host_walk_shadow_update_device_indices(kidx, n_need);
        if(idx_owned) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(idx_dev);}
        particle_arena::note_host_write(
            particle_arena::fields(particle_arena::FG_GEOM)
            | particle_arena::fields(particle_arena::FG_TIMEBIN)
            | particle_arena::fields(particle_arena::FG_HYDRO_PRIM)
            | particle_arena::fields(particle_arena::FG_THERM_COOL)
            | particle_arena::fields(particle_arena::FG_RT));
        gpu_particles_arena_invalidate();   /* P/CellP mutated in place; arena stale */
        return drift_batch_status_();
    }

    const int batch_cap = (n_need < GPU_DRIFT_BATCH_SIZE) ? n_need : GPU_DRIFT_BATCH_SIZE;
    struct ParticleStagingBatch batch = {};
    if(!particle_staging_acquire(&batch, batch_cap)) {
        drift_particles_host_(needs_drift.data(), n_need, time1);
        return drift_batch_status_();
    }

    for(int batch_start = 0; batch_start < n_need; batch_start += GPU_DRIFT_BATCH_SIZE)
    {
        int batch_n = n_need - batch_start;
        if(batch_n > GPU_DRIFT_BATCH_SIZE) {batch_n = GPU_DRIFT_BATCH_SIZE;}

        OTH_HOST_ACQ_SITE(DriftHostGather, batch_n > 0);
        OTH_HOT_DEP_IF(batch_n > 0);
        if(!particle_staging_gather(&batch, needs_drift.data() + batch_start, batch_n, P, CellP)) {
            /* The gather staged nothing. These particles still have to be drifted:
               leaving them behind is a wrong position, and the sites that early-return
               on Ti_current would then never revisit them. */
            drift_particles_host_(needs_drift.data() + batch_start, n_need - batch_start, time1);
            break;
        }

        /* Slot j holds a particle, and holds a cell exactly while j < gas_count --
           the same condition the drift body's own Type==0 guard already expresses,
           so the kernel needs no extra gating for the non-gas slots. */
        struct particle_data *kp = batch.dev_P;
        struct gas_cell_data *kc = batch.dev_Cell;
        const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2], dlen = DomainLen;
        const int n_outside_extent = gizmo_gpu_kernel_launch_count("drift_particles", batch.count, KOKKOS_LAMBDA(int j, int &n_outside) {
            drift_particle_impl(j, time1, kp, kc, &tables, &eos_tables);
            if(position_outside_domain_extent(kp[j].Pos[0], kp[j].Pos[1], kp[j].Pos[2], dc0, dc1, dc2, dlen)) {n_outside++;}
        }, batch_start);
        if(n_outside_extent > 0) {DomainExtentOutgrownLocal = 1;}

        /* Synchronous by construction: the results are home before this returns, so
           the lazy-drift sites that early-return on Ti_current can never observe a
           particle whose Ti_current has advanced while its fields have not. On a
           scatter failure, fall back to host drift for this and remaining batches
           and do not reuse the slot for further staged batches. */
        OTH_HOST_ACQ_SITE(DriftHostScatter, batch_n > 0);
        OTH_HOT_DEP_IF(batch_n > 0);
        if(!particle_staging_scatter(&batch, P, CellP)) {
            drift_particles_host_(needs_drift.data() + batch_start, n_need - batch_start, time1);
            break;
        }

        /* Assert the work product, not a return code: the launch wrapper reports a
           device failure by requesting a controlled stop, which drains at the next
           phase boundary, and returns nothing to its caller; a failed kernel would
           otherwise have its pre-drift staging scattered straight back. Ti_current is what says whether the body ran on a particle, and any
           that is still short of time1 is drifted here on the host. Without this the
           full-drift site would go on to certify the neighbour pool as current over
           positions that were never advanced, and the sweep that would have caught it
           is the one that certification suppresses. Costs one integer compare per
           staged slot on the path where nothing went wrong. */
        int n_undrifted = 0;
        for(int j = 0; j < batch.count; j++) {
            if(P[batch.index[j]].Ti_current != time1) {n_undrifted++;}
        }
        if(n_undrifted > 0) {
            std::vector<int> undrifted;
            undrifted.reserve((size_t) n_undrifted);
            for(int j = 0; j < batch.count; j++) {
                if(P[batch.index[j]].Ti_current != time1) {undrifted.push_back(batch.index[j]);}
            }
            drift_particles_host_(undrifted.data(), (int) undrifted.size(), time1);
        }
    }

    host_walk_shadow_update_indices(needs_drift.data(), n_need);
    particle_arena::note_host_write(
        particle_arena::fields(particle_arena::FG_GEOM)
        | particle_arena::fields(particle_arena::FG_TIMEBIN)
        | particle_arena::fields(particle_arena::FG_HYDRO_PRIM)
        | particle_arena::fields(particle_arena::FG_THERM_COOL)
        | particle_arena::fields(particle_arena::FG_RT));
    gpu_particles_arena_invalidate();   /* host P/CellP scattered; arena stale */
    particle_staging_release(&batch);
    return drift_batch_status_();
    } catch(const std::exception &) {
        try {
            Kokkos::fence("drift_batch_err");
        } catch(const std::exception &) {
            gizmo_fatal_hard_exit_reviewed(90001019,
                "drift_particles_batch: GPU dispatch recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(7739, "drift_particles_batch: GPU dispatch exception",
                                      __FILE__, __LINE__, __FUNCTION__);
        gpu_particles_arena_invalidate();
        return drift_batch_status_();
    }
}

int gpu_drift_active_device(const int *active_ids_dev, int n_active, integertime time1)
{
    if(!active_ids_dev || n_active <= 0 || !P) {return 0;}
    if(step_active_already_drifted(active_ids_dev, n_active, time1)) {return 1;}
    constexpr bool shared_accessible = Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible;
    if(!shared_accessible || !gizmo_particle_storage_is_device_resident() || gizmo_gpu_default_space_is_host()) {return 0;}
    const bool allow_discrete = step_discrete_particle_storage()
        && n_active > 0
        && All.GPUDriftOffloadMinCount != INT_MAX;
    if(!allow_discrete && !gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, n_active)) {return 0;}

    const size_t want = (size_t)n_active;
    if(g_drift_need_idx_cap < want || !g_drift_need_idx_dev) {
        int *nb = (int *) gizmo_gpu_alloc_device(want * sizeof(int), "drift_need_idx_dev");
        if(nb) {
            if(g_drift_need_idx_dev) {gizmo_gpu_free_device(g_drift_need_idx_dev);}
            g_drift_need_idx_dev = nb;
            g_drift_need_idx_cap = want;
        }
    }
    if(!g_drift_need_idx_dev || g_drift_need_idx_cap < want) {return 0;}

    const Kokkos::DefaultExecutionSpace exec;
    int n_need = 0;
    struct particle_data *kp = P;
    int *d_need = g_drift_need_idx_dev;
    try {
        Kokkos::parallel_scan("drift_active_dev_scan", Kokkos::RangePolicy<>(exec, 0, n_active),
            KOKKOS_LAMBDA(const int k, int &running_pos, const bool final_pass) {
                const int i = active_ids_dev[k];
                const int take = (kp[i].Ti_current != time1) ? 1 : 0;
                if(final_pass && take) {d_need[running_pos] = i;}
                running_pos += take;
            }, n_need);
        exec.fence("drift_active_dev_scan");
        if(gizmo_gpu_check_last_error("drift_active_dev_scan", n_active)) {return 0;}
    } catch(const std::exception &) {
        try { exec.fence("drift_active_dev_scan_err"); } catch(...) {}
        return 0;
    }

    if(n_need <= 0) {
        step_note_active_drifted(active_ids_dev, n_active, time1);
        gpu_drift_trim_oversized_scratch_();
        return 1;
    }

    GIZMO_GPU_ENSURE_ALL_FRESH();
    struct EosTableView eos_tables = eos_tables_view();
    struct DriftKickTableView tables;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables) != 0) {
        gpu_drift_trim_oversized_scratch_();
        return 0;
    }
    struct gas_cell_data *kc = CellP;
    const int *kidx = g_drift_need_idx_dev;
    const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2], dlen = DomainLen;
    const auto dirty_targets = gpu_dirty_tracker_device_targets(GPU_DIRTY_FIELD_SPATIAL);
    int n_outside_extent = 0;
    bool drift_ok = false;
    try {
        Kokkos::parallel_reduce("drift_active_dev_inplace", Kokkos::RangePolicy<>(exec, 0, n_need),
            KOKKOS_LAMBDA(int k, int &n_outside) {
                const int i = kidx[k];
                drift_particle_impl(i, time1, kp, kc, &tables, &eos_tables);
                gpu_dirty_mark_device(dirty_targets, i);
                if(position_outside_domain_extent(kp[i].Pos[0], kp[i].Pos[1], kp[i].Pos[2], dc0, dc1, dc2, dlen)) {n_outside++;}
            }, n_outside_extent);
        exec.fence("drift_active_dev_inplace");
        drift_ok = !gizmo_gpu_check_last_error("drift_active_dev_inplace", n_need);
    } catch(const std::exception &) {
        try { exec.fence("drift_active_dev_inplace_recover"); } catch(...) {}
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(7739, "gpu_drift_active_device: inplace drift failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        drift_ok = false;
    }
    if(!drift_ok) {
        /* A partial mutation may have moved some particles before writing Ti_current;
         * a controlled stop is already requested, so do NOT fall back to replaying host drift
         * or invoke fenced device-cache trimming before the collective stop poll. */
        host_walk_shadow_invalidate();
        gpu_particles_arena_invalidate();
        return 1;
    }
    if(n_outside_extent > 0) {DomainExtentOutgrownLocal = 1;}
    host_walk_shadow_update_device_indices(kidx, n_need);
    gizmo_note_device_geometry_write();
    nlr_mode_b_sym_step_cache_invalidate();
    step_note_active_drifted(active_ids_dev, n_active, time1);
    gpu_drift_trim_oversized_scratch_();
    particle_arena::note_host_write(
        particle_arena::fields(particle_arena::FG_GEOM)
        | particle_arena::fields(particle_arena::FG_TIMEBIN)
        | particle_arena::fields(particle_arena::FG_HYDRO_PRIM)
        | particle_arena::fields(particle_arena::FG_THERM_COOL)
        | particle_arena::fields(particle_arena::FG_RT));
    gpu_particles_arena_invalidate();
    return 1;
}

namespace {

struct StepIndices {
    int *ids = nullptr;
    int capacity = 0;
    int count = 0;

    bool reserve(int want, const char *name)
    {
        if(want <= capacity) {return true;}
        const int grow = int(std::min<long long>(std::max(want, All.MaxPart), 2LL * capacity));
        const int new_capacity = std::max(want, grow);
        if(!gizmo_device_has_room(size_t(new_capacity) * sizeof(int), 0.5)) {return false;}
        auto *fresh = static_cast<int *>(gizmo_gpu_alloc_device(size_t(new_capacity) * sizeof(int), name));
        if(!fresh) {return false;}
        if(ids) {gizmo_gpu_free_device(ids);}
        ids = fresh;
        capacity = new_capacity;
        return true;
    }

    void release()
    {
        if(ids) {gizmo_gpu_free_device(ids);}
        *this = {};
    }
};

StepIndices current_kick, next_drift, next_force;
particle_arena::LayoutStamp candidate_layout{}, active_layout{};
integertime candidate_time = -1;
bool active_on_device = false, active_on_host = true;
bool native_active_publication_valid = false;
integertime published_active_time = -1;
long long published_active_step = -1;
struct DriftReceipt {
    integertime time = -1;
    long long step = -1;
    particle_arena::LayoutStamp layout{};
    int zero_mass = -1;
    bool tb_valid = false;
    unsigned int active_type_mask = ~0u;
    bool type_mask_valid = false;
    bool type_mask_mutated = false;
    bool buckets_valid = false;
    unsigned int buckets_star_mask = 0u;
    int buckets_star_count = 0;
    int buckets_sink_count = 0;
#ifdef TRANSPORT_SUBCYCLE
    double min_transport = MAX_REAL_NUMBER;
    double max_hydro = 0.0;
#endif
    bool matches(integertime ti, long long st, const particle_arena::LayoutStamp &lay) const
    {
        return time == ti && step == st && layout.generation == lay.generation;
    }
};

struct StepDriftBucketEntry {
    int order;
    int id;
};

struct StepDriftTypeBuckets {
    static constexpr int kStarCap = 1024;
    static constexpr int kSinkCap = 64;
    int star_count;
    int sink_count;
    StepDriftBucketEntry stars[kStarCap];
    StepDriftBucketEntry sinks[kSinkCap];
};

struct ActiveTypeReceipt {
    integertime time = -1;
    long long step = -1;
    int count = -1;
    particle_arena::LayoutStamp layout{};
    unsigned int type_mask = ~0u;
    bool valid = false;
    bool mutated = false;
    bool matches(const StepActiveDeviceView &v) const
    {
        return valid && !mutated && time == v.time && step == v.step
            && count == v.count && layout.generation == v.layout.generation;
    }
};
ActiveTypeReceipt active_type_receipt{};

KOKKOS_INLINE_FUNCTION void step_drift_record_type_bucket(StepDriftTypeBuckets *buckets,
                                                          int order, int i, int tp,
                                                          unsigned int star_mask)
{
    if(!buckets || tp < 0 || tp >= 31) {return;}
    const unsigned int bit = (1u << tp);
    if((bit & star_mask) != 0u) {
        const int slot = Kokkos::atomic_fetch_add(&buckets->star_count, 1);
        if(slot >= 0 && slot < StepDriftTypeBuckets::kStarCap) {
            buckets->stars[slot] = {order, i};
        }
    }
    if(tp == 5) {
        const int slot = Kokkos::atomic_fetch_add(&buckets->sink_count, 1);
        if(slot >= 0 && slot < StepDriftTypeBuckets::kSinkCap) {
            buckets->sinks[slot] = {order, i};
        }
    }
}

struct StepDriftSummary {
    int outside;
    int zero_mass;
    unsigned int active_type_mask;
#ifdef TRANSPORT_SUBCYCLE
    double min_transport;
    double max_hydro;
#endif
    KOKKOS_INLINE_FUNCTION void init_identity()
    {
        outside = 0;
        zero_mass = 0;
        active_type_mask = 0u;
#ifdef TRANSPORT_SUBCYCLE
        min_transport = MAX_REAL_NUMBER;
        max_hydro = 0.0;
#endif
    }
    KOKKOS_INLINE_FUNCTION void combine(const StepDriftSummary &rhs)
    {
        outside += rhs.outside;
        zero_mass += rhs.zero_mass;
        active_type_mask |= rhs.active_type_mask;
#ifdef TRANSPORT_SUBCYCLE
        if(rhs.min_transport < min_transport) {min_transport = rhs.min_transport;}
        if(rhs.max_hydro > max_hydro) {max_hydro = rhs.max_hydro;}
#endif
    }
};

struct StepDriftSummaryReducer {
    using reducer = StepDriftSummaryReducer;
    using value_type = StepDriftSummary;
    using result_view_type = Kokkos::View<StepDriftSummary, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>;
    result_view_type value;

    KOKKOS_INLINE_FUNCTION explicit StepDriftSummaryReducer(result_view_type v) : value(v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dest, const value_type &src) const {dest.combine(src);}
    KOKKOS_INLINE_FUNCTION void init(value_type &val) const {val.init_identity();}
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return value();}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return value;}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return false;}
};

#if defined(TRANSPORT_SUBCYCLE)
struct StepTransportBounds {
    double min_transport;
    double max_hydro;
    KOKKOS_INLINE_FUNCTION void init_identity() {min_transport = MAX_REAL_NUMBER; max_hydro = 0.0;}
    KOKKOS_INLINE_FUNCTION void combine(const StepTransportBounds &rhs)
    {
        if(rhs.min_transport < min_transport) {min_transport = rhs.min_transport;}
        if(rhs.max_hydro > max_hydro) {max_hydro = rhs.max_hydro;}
    }
};

struct StepTransportBoundsReducer {
    using reducer = StepTransportBoundsReducer;
    using value_type = StepTransportBounds;
    using result_view_type = Kokkos::View<StepTransportBounds, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>;
    result_view_type value;

    KOKKOS_INLINE_FUNCTION explicit StepTransportBoundsReducer(result_view_type v) : value(v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dest, const value_type &src) const {dest.combine(src);}
    KOKKOS_INLINE_FUNCTION void init(value_type &val) const {val.init_identity();}
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return value();}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return value;}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return false;}
};
StepTransportBounds *step_drift_tb_out_dev = nullptr;
StepTransportBounds *step_drift_tb_out_pin = nullptr;
#endif

DriftReceipt drift_receipt{};
bool active_drifted_current = false;
integertime active_drifted_time = -1;
long long active_drifted_step = -1;
particle_arena::LayoutStamp active_drifted_layout{};

bool step_active_already_drifted(const int *active_ids_dev, int n_active, integertime time1)
{
    return active_on_device && active_drifted_current
        && active_ids_dev == current_kick.ids && n_active == current_kick.count
        && time1 == active_drifted_time && All.Ti_Current == active_drifted_time
        && All.NumCurrentTiStep == active_drifted_step
        && active_drifted_layout.generation == particle_arena::layout_stamp().generation;
}

void step_note_active_drifted(const int *active_ids_dev, int n_active, integertime time1)
{
    if(active_on_device && active_ids_dev == current_kick.ids && n_active == current_kick.count
       && time1 == All.Ti_Current && published_active_time == time1
       && published_active_step == All.NumCurrentTiStep
       && active_layout.generation == particle_arena::layout_stamp().generation) {
        active_drifted_current = true;
        active_drifted_time = time1;
        active_drifted_step = All.NumCurrentTiStep;
        active_drifted_layout = active_layout;
    }
}

// Fixed-size pages keep every bin logically contiguous without relocating its
// existing entries on append. Only page numbers pass through the free stack.
constexpr int bin_page_size = 1024;
constexpr int bin_tile_size = 128;
constexpr int bin_tile_words = bin_tile_size / 32;

struct BinRanges {
    int offset[TIMEBINS + 1]{};
    KOKKOS_INLINE_FUNCTION int bin(int row) const
    {
        int lo = 0, hi = TIMEBINS;
        while(lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            if(row < offset[mid]) {hi = mid;} else {lo = mid;}
        }
        return lo;
    }
};

struct BinPages {
    int *entries = nullptr, *directory = nullptr, *slot = nullptr;
    int stride = 0;
    KOKKOS_INLINE_FUNCTION int index(int bin, int row) const
    {
        return directory[size_t(bin) * stride + row / bin_page_size] * bin_page_size + row % bin_page_size;
    }
    KOKKOS_INLINE_FUNCTION void put(int bin, int row, int i) const
    {
        const int at = index(bin, row);
        entries[at] = i;
        slot[i] = at;
    }
};

// Per-bin counts captured by value in device lambdas (namespace scope: NVCC rejects
// lambdas capturing function-local types).
struct BinSizes {int size[TIMEBINS];};

BinPages membership;
int *bin_free_pages = nullptr;
int bin_free_count = 0, bin_particle_capacity = 0;
int bin_sizes[TIMEBINS]{};
bool bin_membership_valid = false, bin_links_dirty = false, bin_host_import_pending = false;
particle_arena::LayoutStamp bin_layout{};
StepIndices bin_rebuild_ids, bin_tile_ranks, bin_tile_counts, bin_rebuild_summary;
std::vector<int> step_host_candidates;
// Rebuild tile ranks store [type/mass flags | bin | intra-tile rank].
constexpr int bin_key_stride = 256;
constexpr int bin_gas_flag = 1, bin_sink_flag = 2, bin_positive_flag = 4;
constexpr int bin_wakeup_flag = 8;
static_assert(TIMEBINS <= bin_key_stride);
#if !defined(TURB_DRIVING) && !defined(SPECIAL_POINT_WEIGHTED_MOTION) && !defined(CBE_INTEGRATOR_ON_GAS_MESH) && !defined(CBE_INTEGRATOR_RAD_OWN_MESH)
#define GIZMO_STEP_DEVICE_WAKE_SUPPORTED
#endif
#if defined(GALSF) || defined(SINK_PARTICLES)
struct BinDiagnosticSums {
#ifdef GALSF
    double sfr;
#endif
#ifdef SINK_PARTICLES
    double sink_mass, sink_dynmass, sink_mdot, sink_medd;
#endif

    KOKKOS_INLINE_FUNCTION void add(const BinDiagnosticSums &other)
    {
#ifdef GALSF
        sfr += other.sfr;
#endif
#ifdef SINK_PARTICLES
        sink_mass += other.sink_mass;
        sink_dynmass += other.sink_dynmass;
        sink_mdot += other.sink_mdot;
        sink_medd += other.sink_medd;
#endif
    }
};
#endif
StepDriftSummary *step_drift_summary_dev = nullptr;
StepDriftSummary *step_drift_summary_pin = nullptr;
StepDriftTypeBuckets *step_drift_buckets_dev = nullptr;
StepDriftTypeBuckets *step_drift_buckets_pin = nullptr;
int *step_drift_buckets_zero_pin = nullptr;
std::vector<int> step_bucket_stars_sorted;
std::vector<int> step_bucket_sinks_sorted;
std::vector<int> step_bucket_both_sorted;
bool step_bucket_stars_sorted_ok = false;
bool step_bucket_sinks_sorted_ok = false;
bool step_bucket_both_sorted_ok = false;

void step_drift_buckets_reset_sorted()
{
    step_bucket_stars_sorted_ok = false;
    step_bucket_sinks_sorted_ok = false;
    step_bucket_both_sorted_ok = false;
}

bool step_device_storage_accessible()
{
    return !gizmo_gpu_default_space_is_host() && gizmo_particle_storage_device_reads_in_place()
        && Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible;
}

bool step_device_available()
{
    return step_device_storage_accessible() && (!gizmo_gpu_memory_is_host_coherent() ||
        (NumPart >= 256 && gizmo_particle_storage_is_device_resident()));
}

bool membership_current()
{
    return bin_membership_valid && bin_layout.generation == particle_arena::layout_stamp().generation;
}

bool coherent_host_timebin_links()
{
    return gizmo_gpu_memory_is_host_coherent() && !membership_current() && !bin_links_dirty;
}

KOKKOS_INLINE_FUNCTION
int bin_page_count(int size) {return size / bin_page_size + (size % bin_page_size != 0);}

void release_bin_storage()
{
    if(membership.entries) {gizmo_gpu_free_device(membership.entries);}
    if(membership.directory) {gizmo_gpu_free_device(membership.directory);}
    if(membership.slot) {gizmo_gpu_free_device(membership.slot);}
    if(bin_free_pages) {gizmo_gpu_free_device(bin_free_pages);}
    membership = {};
    bin_free_pages = nullptr;
    bin_particle_capacity = 0;
    bin_membership_valid = false;
}

bool reset_bin_storage()
{
    const int capacity = All.MaxPart;
    // Wake compaction keeps at most two slots per living member, plus at
    // most one partly filled page per bin. Leave room for the incoming batch.
    const long long page_count = 3LL * bin_page_count(capacity) + TIMEBINS;
    if(page_count * bin_page_size > INT_MAX) {return false;}
    const int pages = int(page_count);
    if(capacity != bin_particle_capacity) {
        release_bin_storage();
        const int stride = 2 * bin_page_count(capacity) + 1;
        const size_t words = size_t(pages) * (bin_page_size + 1) + size_t(stride) * TIMEBINS + capacity;
        if(!gizmo_device_has_room(words * sizeof(int), 0.5)) {return false;}
        membership.entries = static_cast<int *>(gizmo_gpu_alloc_device(size_t(pages) * bin_page_size * sizeof(int), "timebin_entries"));
        membership.directory = static_cast<int *>(gizmo_gpu_alloc_device(size_t(stride) * TIMEBINS * sizeof(int), "timebin_pages"));
        membership.slot = static_cast<int *>(gizmo_gpu_alloc_device(size_t(capacity) * sizeof(int), "timebin_particle_slots"));
        bin_free_pages = static_cast<int *>(gizmo_gpu_alloc_device(size_t(pages) * sizeof(int), "timebin_free_pages"));
        if(!membership.entries || !membership.directory || !membership.slot || !bin_free_pages) {
            release_bin_storage();
            return false;
        }
        membership.stride = stride;
        bin_particle_capacity = capacity;
    }
    auto *free_pages = bin_free_pages;
    Kokkos::parallel_for("timebin_initialize_pages", pages, KOKKOS_LAMBDA(int page) {free_pages[page] = page;});
    bin_free_count = pages;
    std::fill_n(bin_sizes, TIMEBINS, 0);
    return true;
}

// The host plans at most two page ranges per bin. Page reclamation and
// assignment traverse only the changed pages, in distinct device launches.
void resize_bin_pages(const int *sizes)
{
    BinRanges released{}, acquired{};
    BinSizes kept{};
    for(int b = 0; b < TIMEBINS; ++b) {
        const int before = bin_page_count(bin_sizes[b]), after = bin_page_count(sizes[b]);
        kept.size[b] = std::min(before, after);
        released.offset[b + 1] = released.offset[b] + before - kept.size[b];
        acquired.offset[b + 1] = acquired.offset[b] + after - kept.size[b];
    }
    const auto bins = membership;
    int *free_pages = bin_free_pages;
    const int tail = bin_free_count;
    if(released.offset[TIMEBINS]) {
        Kokkos::parallel_for("timebin_release_pages", released.offset[TIMEBINS], KOKKOS_LAMBDA(int k) {
            const int b = released.bin(k);
            free_pages[tail + k] = bins.directory[size_t(b) * bins.stride + kept.size[b] + k - released.offset[b]];
        });
    }
    const int next_tail = tail + released.offset[TIMEBINS] - acquired.offset[TIMEBINS];
    if(next_tail < 0) {gizmo_fatal_fast_exit(7726, "time-bin page pool exhausted");}
    if(acquired.offset[TIMEBINS]) {
        Kokkos::parallel_for("timebin_acquire_pages", acquired.offset[TIMEBINS], KOKKOS_LAMBDA(int k) {
            const int b = acquired.bin(k);
            bins.directory[size_t(b) * bins.stride + kept.size[b] + k - acquired.offset[b]] = free_pages[next_tail + k];
        });
    }
    bin_free_count = next_tail;
    std::copy_n(sizes, TIMEBINS, bin_sizes);
}

BinRanges bin_ranges(const int *sizes, const int *selected = nullptr)
{
    BinRanges ranges{};
    for(int b = 0; b < TIMEBINS; ++b) {
        ranges.offset[b + 1] = ranges.offset[b] + ((!selected || selected[b]) ? sizes[b] : 0);
    }
    return ranges;
}

void gather_bin_members(const BinRanges &ranges, int live, int *ids)
{
    const int count = ranges.offset[TIMEBINS];
    if(!count) {return;}
    const auto bins = membership;
    if(count == live) {
        Kokkos::parallel_for("step_collect_active_bins", count, KOKKOS_LAMBDA(int row) {
            const int b = ranges.bin(row);
            ids[row] = bins.entries[bins.index(b, row - ranges.offset[b])];
        });
    } else {
        Kokkos::parallel_scan("step_compact_active_bins", count, KOKKOS_LAMBDA(int row, int &sum, bool final) {
            const int b = ranges.bin(row);
            const int i = bins.entries[bins.index(b, row - ranges.offset[b])];
            if(i >= 0) {
                if(final) {ids[sum] = i;}
                ++sum;
            }
        });
    }
}

bool reserve_bin_partition(int count)
{
    const int tiles = count / bin_tile_size + (count % bin_tile_size != 0);
    if(tiles <= 1) {return true;}
    return bin_tile_ranks.reserve(count, "timebin_tile_ranks") &&
           bin_tile_counts.reserve(tiles * TIMEBINS, "timebin_tile_histograms");
}

// Each tile builds one bit mask per destination bin. The masks give lane
// ranks without any ordering dependency between GPU threads. A scan of
// tile histograms then adds the stable cross-tile offset.
template<bool Rebuild = false>
void scatter_bin_members(const int *ids, int count, const int *base,
                         int *summary = nullptr, bool rebuild_wakeup = false)
{
    if(!count) {return;}
    BinSizes bases{};
    std::copy_n(base, TIMEBINS, bases.size);
    using Team = Kokkos::TeamPolicy<>;
    using Scratch = Kokkos::View<unsigned *, Team::member_type::scratch_memory_space, Kokkos::MemoryUnmanaged>;
    const int tiles = count / bin_tile_size + (count % bin_tile_size != 0);
    auto *ranks = bin_tile_ranks.ids;
    auto *counts = bin_tile_counts.ids;
    const auto *p = P;
    const auto bins = membership;
    const int team_size = gizmo_gpu_default_space_is_host() ? 1 : 64;
    constexpr int mask_size = TIMEBINS * bin_tile_words;
    constexpr int scratch_words = mask_size + bin_tile_size + (Rebuild ? 2 * TIMEBINS : 0);
    Kokkos::parallel_for("timebin_tile_histogram", Team(tiles, team_size).set_scratch_size(0, Kokkos::PerTeam(Scratch::shmem_size(scratch_words))),
        KOKKOS_LAMBDA(const Team::member_type &team) {
            Scratch scratch(team.team_scratch(0), scratch_words);
            auto *mask = scratch.data();
            auto *keys = mask + mask_size;
            auto *gas = keys + bin_tile_size;
            auto *sink = gas + TIMEBINS;
            const int tile = team.league_rank();
            const int start = tile * bin_tile_size;
            const int n = IMIN(bin_tile_size, count - start);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, mask_size), [&](int k) {mask[k] = 0;});
            if constexpr(Rebuild) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TIMEBINS), [&](int b) {gas[b] = 0; sink[b] = 0;});
            }
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n), [&](int k) {
                const int i = ids ? ids[start + k] : start + k;
                int b = p[i].TimeBin;
                int flags = 0;
                if(Rebuild) {
                    if(b < 0 || b >= TIMEBINS) {
                        Kokkos::atomic_store(summary + 3 * TIMEBINS + 1, 1);
                        b = 0;
                    }
                    const int type = p[i].Type;
                    flags = (type == 0 ? bin_gas_flag : 0) | (type == 5 ? bin_sink_flag : 0)
                            | (p[i].Mass > 0 ? bin_positive_flag : 0);
                    if(rebuild_wakeup && p[i].wakeup != 0) {flags |= bin_wakeup_flag;}
                    if(type == 0) {Kokkos::atomic_add(&gas[b], 1u);}
                    if(type == 5) {Kokkos::atomic_add(&sink[b], 1u);}
                }
                keys[k] = b + bin_key_stride * flags;
                Kokkos::atomic_fetch_or(&mask[b * bin_tile_words + k / 32], 1u << (k % 32));
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n), [&](int k) {
                const int b = Rebuild ? keys[k] % bin_key_stride : keys[k];
                const int word = k / 32;
                int rank = Kokkos::Experimental::popcount_builtin(mask[b * bin_tile_words + word] & ((1u << (k % 32)) - 1));
                for(int w = 0; w < word; ++w) {rank += Kokkos::Experimental::popcount_builtin(mask[b * bin_tile_words + w]);}
                if(tiles == 1) {
                    const int i = ids ? ids[k] : k;
                    bins.put(b, bases.size[b] + rank, i);
                } else {ranks[start + k] = Rebuild ? rank + bin_tile_size * keys[k] : rank;}
            });
            if(tiles > 1) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TIMEBINS), [&](int b) {
                    int sum = 0;
                    for(int w = 0; w < bin_tile_words; ++w) {sum += Kokkos::Experimental::popcount_builtin(mask[b * bin_tile_words + w]);}
                    counts[size_t(b) * tiles + tile] = sum;
                    if(Rebuild) {
                        if(gas[b])  {Kokkos::atomic_add(summary + TIMEBINS + 1 + b, int(gas[b]));}
                        if(sink[b]) {Kokkos::atomic_add(summary + 2 * TIMEBINS + 1 + b, int(sink[b]));}
                    }
                });
            }
        });
    if(tiles == 1) {return;}
    Kokkos::parallel_scan("timebin_scan_tiles", tiles * TIMEBINS + (Rebuild ? 1 : 0), KOKKOS_LAMBDA(int k, int &sum, bool final) {
        const int n = k < tiles * TIMEBINS ? counts[k] : 0;
        if(Rebuild) {
            if(final && k % tiles == 0) {summary[k / tiles] = sum;}
        }
        if(final && k < tiles * TIMEBINS) {counts[k] = sum;}
        sum += n;
    });
    if constexpr(Rebuild) {return;} // Pages are assigned once the compact counts reach the host.
    Kokkos::parallel_for("timebin_scatter", count, KOKKOS_LAMBDA(int k) {
        const int i = ids ? ids[k] : k;
        const int b = p[i].TimeBin;
        const int prior = counts[size_t(b) * tiles + k / bin_tile_size] - counts[size_t(b) * tiles];
        bins.put(b, bases.size[b] + prior + ranks[k], i);
    });
}

bool initialize_bin_membership(bool slot_order, bool startup_import = false)
{
    if(!step_device_available() || !NumPart) {return false;}
    if(!reset_bin_storage()) {return false;}
    if(!slot_order && !bin_rebuild_ids.reserve(NumPart, "timebin_host_rebuild")) {return false;}
    if(slot_order && !reserve_bin_partition(NumPart)) {return false;}
    resize_bin_pages(TimeBinCount);
    if(slot_order) {
        scatter_bin_members(nullptr, NumPart, BinRanges{}.offset);
    } else {
        // Host insertion and fallback can assign an order different from slot order.
        // Import that order only when handing ownership back to the GPU.
        std::vector<int> ordered;
        try {
            ordered.reserve(NumPart);
            for(int b = 0; b < TIMEBINS; ++b) {
                for(int i = FirstInTimeBin[b]; i >= 0; i = NextInTimeBin[i]) {ordered.push_back(i);}
            }
        } catch(const std::bad_alloc &) {return false;}
        if(int(ordered.size()) != NumPart) {return false;}
        const size_t bytes = size_t(NumPart) * sizeof(int);
        if(startup_import) {
            try {
                gizmo_gpu_copy_to_device(bin_rebuild_ids.ids, ordered.data(), bytes);
            } catch(const std::exception &e) {
                gizmo_request_controlled_stop(90009001, e.what(), __FILE__, __LINE__, __FUNCTION__);
                return false;
            }
        } else if(!gizmo_gpu_copy_to_device_staged(bin_rebuild_ids.ids, ordered.data(), bytes)) {
            return false;
        }
        const auto ranges = bin_ranges(TimeBinCount);
        const auto bins = membership;
        const int *ids = bin_rebuild_ids.ids;
        Kokkos::parallel_for("timebin_import_host_order", NumPart, KOKKOS_LAMBDA(int row) {
            const int b = ranges.bin(row);
            bins.put(b, row - ranges.offset[b], ids[row]);
        });
    }
    Kokkos::DefaultExecutionSpace().fence("timebin_initialize_membership");
    if(startup_import) {bin_rebuild_ids.release();}
    if(gizmo_gpu_check_last_error("timebin_initialize_membership", NumPart)) {return false;}
    bin_layout = particle_arena::layout_stamp();
    bin_membership_valid = true;
    return true;
}

// Up to this many bin rows, the drift launch gathers its own candidates, so a tiny step
// pays one launch for collection and drift together instead of one for each.
constexpr int fused_drift_rows = 4096;

void recover_step_candidate_collection()
{
    try {Kokkos::DefaultExecutionSpace().fence("timebin_prepare_recovery");}
    catch(...) {
        gizmo_fatal_hard_exit_reviewed(7726, "could not drain failed time-bin preparation",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    // Particle writes have not started. Retain any already-published bins for
    // the host fallback and discard only the unfinished candidate cache.
    candidate_layout = {};
    next_drift.count = 0;
}

// With `deferred`, a gather of at most fused_drift_rows rows is left to the caller, which
// must enqueue it next (before any other reader of next_drift); *deferred then holds the
// rows to gather. Otherwise *deferred keeps zero rows and next_drift is filled here.
bool collect_step_candidates(integertime time, BinRanges *deferred = nullptr)
try
{
    if(deferred) {*deferred = BinRanges{};}
    if(candidate_time == time && candidate_layout.generation == particle_arena::layout_stamp().generation) {return true;}
    const int count = bin_ranges(TimeBinCount, TimeBinActive).offset[TIMEBINS];
    if(coherent_host_timebin_links()) {
        candidate_layout = {};
        next_drift.count = 0;
        if(count) {
            if(!next_drift.reserve(count, "step_drift_candidates")) {return false;}
            step_host_candidates.reserve(count);
            step_collect_active_bin_members(step_host_candidates);
            if(step_host_candidates.size() != size_t(count)) {
                gizmo_request_controlled_stop(7726, "host drift candidates disagree with time-bin counts",
                                              __FILE__, __LINE__, __FUNCTION__);
                return false;
            }
            if(!gizmo_gpu_copy_to_device_staged(next_drift.ids, step_host_candidates.data(),
                                               size_t(count) * sizeof(int))) {return false;}
        }
    } else {
        if(!membership_current()) {
            if(NumPart == 0) {next_drift.count = 0; return true;}
            if(gizmo_gpu_memory_is_host_coherent() || !bin_host_import_pending || bin_links_dirty) {
                next_drift.count = 0;
                return false;
            }
            bin_host_import_pending = false;
            if(!initialize_bin_membership(false)) {next_drift.count = 0; return false;}
        }
        const auto ranges = bin_ranges(bin_sizes, TimeBinActive);
        if(!next_drift.reserve(count, "step_drift_candidates")) {return false;}
        if(deferred && count && ranges.offset[TIMEBINS] <= fused_drift_rows) {*deferred = ranges;}
        else {gather_bin_members(ranges, count, next_drift.ids);}
    }
    next_drift.count = count;
    candidate_layout = particle_arena::layout_stamp();
    candidate_time = time;
    return true;
}
catch(const std::exception &) {
    recover_step_candidate_collection();
    return false;
}

void step_release_lists()
{
    hydro_force_finish_final_async();
    native_active_publication_valid = false;
    current_kick.release();
    next_drift.release();
    next_force.release();
    bin_rebuild_ids.release();
    bin_tile_ranks.release();
    bin_tile_counts.release();
    bin_rebuild_summary.release();
    std::vector<int>().swap(step_host_candidates);
    release_bin_storage();
    drift_receipt = {};
    active_type_receipt = {};
    active_drifted_current = false;
    active_drifted_time = -1;
    active_drifted_step = -1;
    active_drifted_layout = {};
    if(step_drift_summary_dev) {gizmo_gpu_free_device(step_drift_summary_dev); step_drift_summary_dev = nullptr;}
    if(step_drift_summary_pin) {gizmo_gpu_free_pinned_host(step_drift_summary_pin); step_drift_summary_pin = nullptr;}
    if(step_drift_buckets_dev) {gizmo_gpu_free_device(step_drift_buckets_dev); step_drift_buckets_dev = nullptr;}
    if(step_drift_buckets_pin) {gizmo_gpu_free_pinned_host(step_drift_buckets_pin); step_drift_buckets_pin = nullptr;}
    if(step_drift_buckets_zero_pin) {gizmo_gpu_free_pinned_host(step_drift_buckets_zero_pin); step_drift_buckets_zero_pin = nullptr;}
    step_drift_buckets_reset_sorted();
    std::vector<int>().swap(step_bucket_stars_sorted);
    std::vector<int>().swap(step_bucket_sinks_sorted);
    std::vector<int>().swap(step_bucket_both_sorted);
#if defined(TRANSPORT_SUBCYCLE)
    if(step_drift_tb_out_dev) {gizmo_gpu_free_device(step_drift_tb_out_dev); step_drift_tb_out_dev = nullptr;}
    if(step_drift_tb_out_pin) {gizmo_gpu_free_pinned_host(step_drift_tb_out_pin); step_drift_tb_out_pin = nullptr;}
#endif
}

} // namespace

static bool step_publish_active_impl(const int *rebuild_ranks);

bool step_rebuild_timebins_device()
try
{
    if(!step_device_storage_accessible() || NumPart < 256 || !gizmo_particle_storage_is_device_resident()) {return false;}
    bin_membership_valid = bin_links_dirty = bin_host_import_pending = false;
    candidate_layout = {};
    drift_receipt = {};
    active_drifted_current = false;

    const int n = NumPart, tiles = n / bin_tile_size + (n % bin_tile_size != 0);
    // Bin offsets (including the terminal offset), gas counts, sink counts, and one invalid-bin flag.
    constexpr int summary_words = 3 * TIMEBINS + 2;
    if(!reset_bin_storage() || !reserve_bin_partition(n) ||
       !bin_rebuild_summary.reserve(summary_words, "timebin_rebuild_summary")) {return false;}
    using IntView = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>;
    const Kokkos::DefaultExecutionSpace exec;
    auto *summary = bin_rebuild_summary.ids;
    WakeupDirtyDeviceView wake{};
#ifdef GIZMO_STEP_DEVICE_WAKE_SUPPORTED
    const int wake_local_blocks = wakeup_sidecar_block_count(n);
    const int wake_cap_blocks = wakeup_sidecar_block_count(All.MaxPart);
    if(!WakeupDirtyValid && !gizmo_gpu_default_space_is_host() &&
       WakeupDirty && WakeupDirtyBlock && WakeupDirtyBlockQueue &&
       WakeupDirtyBlockQueueCap >= wake_local_blocks && wake_cap_blocks > 0) {
        wake = wakeup_sidecar_device_view();
        Kokkos::parallel_for("timebin_rebuild_clear_wakeup", Kokkos::RangePolicy<>(exec, 0, wake_cap_blocks),
            KOKKOS_LAMBDA(int block) {
                wake.blk[block] = 0;
                if(block == 0) {wake.queue[0] = wake.queue[1] = 0;}
            });
    }
#endif
    Kokkos::deep_copy(exec, IntView(summary, summary_words), 0);
    scatter_bin_members<true>(nullptr, n, BinRanges{}.offset, summary, wake.dirty != nullptr);
    int host[summary_words];
    if(!gizmo_gpu_copy_from_device_staged(host, summary, sizeof(host))) {return false;}
    if(host[3 * TIMEBINS + 1]) {
        gizmo_fatal_fast_exit(7726, "invalid particle bin during device reconstruction");
    }
    for(int b = 0; b < TIMEBINS; ++b) {
        TimeBinCount[b] = host[b + 1] - host[b];
        TimeBinCountGas[b] = host[TIMEBINS + 1 + b];
        TimeBinCountSink[b] = host[2 * TIMEBINS + 1 + b];
    }
    resize_bin_pages(TimeBinCount);
    const auto bins = membership;
    const auto *ranks = bin_tile_ranks.ids;
    const auto *offset = bin_tile_counts.ids;
    Kokkos::parallel_for("timebin_rebuild_scatter", n, KOKKOS_LAMBDA(int i) {
        const int b = (ranks[i] / bin_tile_size) % bin_key_stride;
        const int at = offset[size_t(b) * tiles + i / bin_tile_size] - offset[size_t(b) * tiles];
        bins.put(b, at + ranks[i] % bin_tile_size, i);
        if(wake.dirty) {
            const int flags = ranks[i] / (bin_tile_size * bin_key_stride);
            if(flags & bin_wakeup_flag) {wakeup_sidecar_mark_device(wake, i);}
            else {wake.dirty[i] = 0;}
        }
    });

#if defined(GALSF) || defined(SINK_PARTICLES)
    // Each team reduces a contiguous tile of bin members. Use a fixed
    // reduction tree and fold the tile totals in ascending order on the host.
    constexpr int tile_size = 1024, lanes = 64;
    BinRanges tile_ranges{};
    BinSizes sizes{};
    for(int b = 0; b < TIMEBINS; ++b) {
        sizes.size[b] = TimeBinCount[b];
#ifndef SINK_PARTICLES
        if(!TimeBinCountGas[b]) {sizes.size[b] = 0;}
#endif
        const int size = sizes.size[b];
        tile_ranges.offset[b + 1] = tile_ranges.offset[b] + size / tile_size + (size % tile_size != 0);
    }
    const int jobs = tile_ranges.offset[TIMEBINS];
    using SumsView = Kokkos::View<BinDiagnosticSums *, GIZMO_KOKKOS_DEVICE_SPACE>;
    const SumsView sums(Kokkos::view_alloc(Kokkos::WithoutInitializing, "timebin_tile_sums"), jobs);
#ifdef GALSF
    const auto *cells = CellP;
#endif
#ifdef SINK_PARTICLES
    const auto *p = P;
#endif
    using Team = Kokkos::TeamPolicy<>;
    using Member = Team::member_type;
    using Scratch = Kokkos::View<BinDiagnosticSums *, Member::scratch_memory_space, Kokkos::MemoryUnmanaged>;
    if(jobs) {
        Kokkos::parallel_for("timebin_tile_sums",
            Team(exec, jobs, lanes).set_scratch_size(0, Kokkos::PerTeam(Scratch::shmem_size(lanes))),
            KOKKOS_LAMBDA(const Member &team) {
            const int job = team.league_rank(), b = tile_ranges.bin(job);
            const int begin = (job - tile_ranges.offset[b]) * tile_size;
            const int len = IMIN(tile_size, sizes.size[b] - begin);
            Scratch partial(team.team_scratch(0), lanes);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, lanes), [&](int lane) {
                BinDiagnosticSums sum{};
                for(int k = lane; k < len; k += lanes) {
                    const int i = bins.entries[bins.index(b, begin + k)];
                    const int flags = ranks[i] / (bin_tile_size * bin_key_stride);
#ifdef GALSF
                    if(flags & bin_gas_flag) {sum.sfr += (double) cells[i].Sfr;}
#endif
#ifdef SINK_PARTICLES
                    if(flags & bin_sink_flag) {
                        const double sink_mass = (double) p[i].Sink_Mass;
                        const double sink_mdot = (double) p[i].Sink_Mdot;
                        sum.sink_mass += sink_mass;
                        sum.sink_dynmass += (double) p[i].Mass;
                        sum.sink_mdot += sink_mdot;
                        if(sink_mass > 0) {sum.sink_medd += sink_mdot / sink_mass;}
                    }
#endif
                }
                partial(lane) = sum;
            });
            for(int stride = lanes / 2; stride > 0; stride /= 2) {
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, stride), [&](int lane) {
                    partial(lane).add(partial(lane + stride));
                });
            }
            Kokkos::single(Kokkos::PerTeam(team), [&]() {sums(job) = partial(0);});
        });
    } else {
        exec.fence("timebin_rebuild_scatter");
    }
    const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sums);
    for(int b = 0; b < TIMEBINS; ++b) {
        BinDiagnosticSums sum{};
        for(int t = tile_ranges.offset[b]; t < tile_ranges.offset[b + 1]; ++t) {sum.add(h(t));}
#ifdef GALSF
        TimeBinSfr[b] = sum.sfr;
#endif
#ifdef SINK_PARTICLES
        TimeBin_Sink_mass[b] = sum.sink_mass;
        TimeBin_Sink_dynamicalmass[b] = sum.sink_dynmass;
        TimeBin_Sink_Mdot[b] = sum.sink_mdot;
        TimeBin_Sink_Medd[b] = sum.sink_medd;
#endif
    }
#else
    exec.fence("timebin_rebuild_scatter");
#endif
    if(gizmo_gpu_check_last_error("timebin_rebuild", n)) {return false;}
    bin_layout = particle_arena::layout_stamp();
    bin_membership_valid = bin_links_dirty = true;
    if(step_publish_active_impl(ranks)) {
        if(wake.dirty && !wake.queue[1] && !gizmo_controlled_stop_local_reason()) {WakeupDirtyValid = 1;}
        return true;
    }
    bin_membership_valid = bin_links_dirty = false;
    return false;
}
catch(const std::exception &) {
    try {Kokkos::DefaultExecutionSpace().fence("timebin_rebuild_recovery");}
    catch(...) {gizmo_fatal_fast_exit(7726, "could not drain failed device time-bin rebuild");}
    bin_membership_valid = bin_links_dirty = false;
    step_invalidate_active();
    return false;
}

bool step_rebuild_timebin_membership(bool prefer_host)
{
    bin_membership_valid = bin_links_dirty = bin_host_import_pending = false;
    candidate_layout = {};
    drift_receipt = {};
    active_drifted_current = false;
#if defined(KOKKOS_ENABLE_HIP)
    // Startup and host Peano ordering already threaded the bins in ascending
    // slot order. Import those links without touching host-resident P on HIP.
    const bool import_host = prefer_host && !gizmo_gpu_memory_is_host_coherent();
#else
    if(prefer_host) {return true;}
    const bool import_host = false;
#endif
    initialize_bin_membership(!import_host, import_host);
    return import_host;
}

void step_discard_timebins_for_layout_change()
{
    bin_membership_valid = bin_links_dirty = bin_host_import_pending = false;
    step_invalidate_active();
    ActiveParticleList.clear();
}

void step_timebin_layout_published(bool storage_only)
{
    // Domain publishes the rebuilt layout and storage resize preserves slot identities.
    drift_receipt = {};
    active_type_receipt = {};
    active_drifted_current = false;
    if(bin_membership_valid) {bin_layout = particle_arena::layout_stamp();}
    // The active list has already been rebuilt for a reorder, or retained
    // with the same slot identities for a storage migration.
    if(active_on_device) {active_layout = particle_arena::layout_stamp();}
    if(storage_only) {candidate_layout = {};}
}

void step_sync_legacy_timebin_links()
{
    if(!bin_links_dirty) {return;}
    if(!membership_current()) {gizmo_fatal_fast_exit(7726, "time-bin membership used after particle layout change");}
    const auto ranges = bin_ranges(bin_sizes);
    if(!bin_rebuild_ids.reserve(NumPart, "timebin_legacy_export")) {
        gizmo_fatal_fast_exit(7726, "could not reserve time-bin export");
    }
    gather_bin_members(ranges, NumPart, bin_rebuild_ids.ids);
    std::vector<int> ordered(NumPart);
    if(NumPart && !gizmo_gpu_copy_from_device_staged(ordered.data(), bin_rebuild_ids.ids, size_t(NumPart) * sizeof(int))) {
        gizmo_fatal_fast_exit(7726, "could not export time-bin membership");
    }
    int row = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        const int count = TimeBinCount[b];
        FirstInTimeBin[b] = count ? ordered[row] : -1;
        LastInTimeBin[b] = count ? ordered[row + count - 1] : -1;
        for(int k = 0; k < count; ++k, ++row) {
            const int i = ordered[row];
            PrevInTimeBin[i] = k ? ordered[row - 1] : -1;
            NextInTimeBin[i] = k + 1 < count ? ordered[row + 1] : -1;
        }
    }
    bin_links_dirty = false;
}

void step_collect_active_bin_members(std::vector<int> &out)
{
    out.clear();
    if(bin_membership_valid && bin_links_dirty) {
        if(!membership_current()) {gizmo_fatal_fast_exit(7726, "time-bin membership used after particle layout change");}
        const int count = bin_ranges(TimeBinCount, TimeBinActive).offset[TIMEBINS];
        if(!count) {return;}
        if(!bin_rebuild_ids.reserve(count, "timebin_active_export")) {
            gizmo_fatal_fast_exit(7726, "could not reserve active time-bin export");
        }
        // Stored slots may include wakeup tombstones. Gather compacts them
        // without changing the bin or slot order of the living members.
        gather_bin_members(bin_ranges(bin_sizes, TimeBinActive), count, bin_rebuild_ids.ids);
        out.resize(count);
        if(!gizmo_gpu_copy_from_device_staged(out.data(), bin_rebuild_ids.ids, size_t(count) * sizeof(int))) {
            gizmo_fatal_fast_exit(7726, "could not export active time-bin membership");
        }
        return;
    }
    for(int b = 0; b < TIMEBINS; ++b) {
        if(TimeBinActive[b]) {
            for(int i = FirstInTimeBin[b]; i >= 0; i = NextInTimeBin[i]) {out.push_back(i);}
        }
    }
}

void step_timebins_host_edit()
{
    step_sync_legacy_timebin_links();
    bin_host_import_pending |= membership_current();
    bin_membership_valid = false;
    candidate_layout = {};
    drift_receipt = {};
    active_drifted_current = false;
    particle_arena::note_host_write(particle_arena::fields(particle_arena::FG_TIMEBIN));
}

bool step_prepare_timestep_membership(bool &host_bins)
try
{
    StepActiveDeviceView active;
    const int count = step_borrow_active_device(active) ? active.count : int(ActiveParticleList.size());
    host_bins = coherent_host_timebin_links();
    if(host_bins) {return count <= bin_ranges(TimeBinCount, TimeBinActive).offset[TIMEBINS];}
    if(!membership_current()) {
        if(!bin_host_import_pending || bin_links_dirty) {return false;}
        const int candidates = bin_ranges(TimeBinCount, TimeBinActive).offset[TIMEBINS];
        if(count > candidates || !next_drift.reserve(candidates, "step_drift_candidates") ||
           !reserve_bin_partition(candidates)) {return false;}
        bin_host_import_pending = false;
        if(!initialize_bin_membership(false)) {return false;}
    }
    return collect_step_candidates(All.Ti_Current) && count <= next_drift.count && reserve_bin_partition(next_drift.count);
}
catch(const std::exception &) {
    recover_step_candidate_collection();
    return false;
}

static void append_host_timebin_link(int i, int bin, int *first, int *last)
{
    const int prev = last[bin];
    if(prev >= 0) {NextInTimeBin[prev] = i;}
    else {first[bin] = i;}
    PrevInTimeBin[i] = prev;
    NextInTimeBin[i] = -1;
    last[bin] = i;
}

static void step_finish_timestep_host_links()
{
    int first[TIMEBINS], last[TIMEBINS];
    for(int b = 0; b < TIMEBINS; ++b) {
        first[b] = TimeBinActive[b] ? -1 : FirstInTimeBin[b];
        last[b] = TimeBinActive[b] ? -1 : LastInTimeBin[b];
    }
    // Match the device's stable scatter from the old active bins, including
    // members that did not receive a new timestep. Unvisited source links
    // remain intact because only already-visited rows can be destination tails.
    for(int b = 0; b < TIMEBINS; ++b) {
        if(!TimeBinActive[b]) {continue;}
        for(int i = FirstInTimeBin[b]; i >= 0;) {
            const int next = NextInTimeBin[i];
            append_host_timebin_link(i, P[i].TimeBin, first, last);
            i = next;
        }
    }
    std::copy_n(first, TIMEBINS, FirstInTimeBin);
    std::copy_n(last, TIMEBINS, LastInTimeBin);
}

void step_finish_timestep_membership(const int *counts, bool host_bins)
{
    if(host_bins) {
        step_finish_timestep_host_links();
    } else {
        int base[TIMEBINS]{}, size[TIMEBINS]{};
        for(int b = 0; b < TIMEBINS; ++b) {
            if(TimeBinActive[b]) {
                size[b] = counts[b];
            } else {
                base[b] = bin_sizes[b];
                size[b] = base[b] + counts[b] - TimeBinCount[b];
            }
        }
        resize_bin_pages(size);
        scatter_bin_members(next_drift.ids, next_drift.count, base);
        bin_links_dirty = true;
    }
    candidate_layout = {};
    drift_receipt = {};
    active_drifted_current = false;
}

void step_invalidate_active()
{
    active_on_device = false;
    active_on_host = true;
    native_active_publication_valid = false;
    published_active_step = -1;
    candidate_layout = {};
    drift_receipt = {};
    active_type_receipt = {};
    active_drifted_current = false;
}

void step_note_active_type_mutation(void)
{
    drift_receipt.type_mask_mutated = true;
    active_type_receipt.mutated = true;
}

bool step_active_has_any_type(unsigned int type_mask)
{
    if(type_mask == 0u) {return false;}
    if((type_mask & 1u) == 0u && step_active_nongas_count_est() == 0) {return false;}
    const auto lay = particle_arena::layout_stamp();
    if(active_on_device && active_drifted_current
       && drift_receipt.type_mask_valid && !drift_receipt.type_mask_mutated
       && drift_receipt.matches(All.Ti_Current, All.NumCurrentTiStep, lay)
       && active_drifted_time == All.Ti_Current && active_drifted_step == All.NumCurrentTiStep
       && active_drifted_layout.generation == lay.generation) {
        return (drift_receipt.active_type_mask & type_mask) != 0u;
    }
    return true;
}

static bool step_drift_buckets_receipt_live()
{
    if(gizmo_controlled_stop_local_reason()) {return false;}
    const auto lay = particle_arena::layout_stamp();
    return active_on_device && active_drifted_current
        && drift_receipt.type_mask_valid && drift_receipt.buckets_valid
        && !drift_receipt.type_mask_mutated
        && drift_receipt.matches(All.Ti_Current, All.NumCurrentTiStep, lay)
        && active_drifted_time == All.Ti_Current && active_drifted_step == All.NumCurrentTiStep
        && active_drifted_layout.generation == lay.generation;
}

bool step_active_receipt_type_mask(unsigned int &mask_out)
{
    const auto lay = particle_arena::layout_stamp();
    if(!gizmo_controlled_stop_local_reason()
       && active_on_device && active_drifted_current
       && drift_receipt.type_mask_valid && !drift_receipt.type_mask_mutated
       && drift_receipt.matches(All.Ti_Current, All.NumCurrentTiStep, lay)
       && active_drifted_time == All.Ti_Current && active_drifted_step == All.NumCurrentTiStep
       && active_drifted_layout.generation == lay.generation) {
        mask_out = drift_receipt.active_type_mask;
        return true;
    }
    mask_out = ~0u;
    return false;
}

static void step_sort_bucket_entries(StepDriftBucketEntry *entries, int count, std::vector<int> &out)
{
    if(count > 1) {
        std::sort(entries, entries + count, [](const StepDriftBucketEntry &a, const StepDriftBucketEntry &b) {
            return a.order < b.order;
        });
    }
    out.resize((size_t)count);
    for(int k = 0; k < count; ++k) {out[(size_t)k] = entries[k].id;}
}

bool step_borrow_active_stars(const int *&ids_out, int &count_out, unsigned int want_star_mask)
{
    ids_out = nullptr;
    count_out = 0;
    if(!step_drift_buckets_receipt_live()) {return false;}
    if(want_star_mask != drift_receipt.buckets_star_mask) {return false;}
    const int n = drift_receipt.buckets_star_count;
    if(n < 0 || n > StepDriftTypeBuckets::kStarCap) {return false;}
    if(n == 0) {return true;}
    if(!step_drift_buckets_pin) {return false;}
    if(!step_bucket_stars_sorted_ok) {
        step_sort_bucket_entries(step_drift_buckets_pin->stars, n, step_bucket_stars_sorted);
        step_bucket_stars_sorted_ok = true;
    }
    ids_out = step_bucket_stars_sorted.data();
    count_out = n;
    return true;
}

bool step_borrow_active_sinks(const int *&ids_out, int &count_out)
{
    ids_out = nullptr;
    count_out = 0;
    if(!step_drift_buckets_receipt_live()) {return false;}
    const int n = drift_receipt.buckets_sink_count;
    if(n < 0 || n > StepDriftTypeBuckets::kSinkCap) {return false;}
    if(n == 0) {return true;}
    if(!step_drift_buckets_pin) {return false;}
    if(!step_bucket_sinks_sorted_ok) {
        step_sort_bucket_entries(step_drift_buckets_pin->sinks, n, step_bucket_sinks_sorted);
        step_bucket_sinks_sorted_ok = true;
    }
    ids_out = step_bucket_sinks_sorted.data();
    count_out = n;
    return true;
}

bool step_borrow_active_stars_and_sinks(const int *&ids_out, int &count_out, unsigned int want_star_mask)
{
    ids_out = nullptr;
    count_out = 0;
    if(!step_drift_buckets_receipt_live()) {return false;}
    if(want_star_mask != drift_receipt.buckets_star_mask) {return false;}
    if((want_star_mask & (1u << 5)) != 0u) {return false;}
    const int ns = drift_receipt.buckets_star_count;
    const int nk = drift_receipt.buckets_sink_count;
    if(ns < 0 || ns > StepDriftTypeBuckets::kStarCap || nk < 0 || nk > StepDriftTypeBuckets::kSinkCap) {return false;}
    if(ns == 0 && nk == 0) {return true;}
    if(nk == 0) {return step_borrow_active_stars(ids_out, count_out, want_star_mask);}
    if(ns == 0) {return step_borrow_active_sinks(ids_out, count_out);}
    if(!step_drift_buckets_pin) {return false;}
    if(!step_bucket_stars_sorted_ok) {
        step_sort_bucket_entries(step_drift_buckets_pin->stars, ns, step_bucket_stars_sorted);
        step_bucket_stars_sorted_ok = true;
    }
    if(!step_bucket_sinks_sorted_ok) {
        step_sort_bucket_entries(step_drift_buckets_pin->sinks, nk, step_bucket_sinks_sorted);
        step_bucket_sinks_sorted_ok = true;
    }
    if(!step_bucket_both_sorted_ok) {
        step_bucket_both_sorted.resize((size_t)(ns + nk));
        const StepDriftBucketEntry *sa = step_drift_buckets_pin->stars;
        const StepDriftBucketEntry *ka = step_drift_buckets_pin->sinks;
        int i = 0, j = 0, o = 0;
        while(i < ns && j < nk) {
            if(sa[i].order < ka[j].order) {step_bucket_both_sorted[(size_t)o++] = sa[i++].id;}
            else {step_bucket_both_sorted[(size_t)o++] = ka[j++].id;}
        }
        while(i < ns) {step_bucket_both_sorted[(size_t)o++] = sa[i++].id;}
        while(j < nk) {step_bucket_both_sorted[(size_t)o++] = ka[j++].id;}
        step_bucket_both_sorted_ok = true;
    }
    ids_out = step_bucket_both_sorted.data();
    count_out = ns + nk;
    return true;
}

static StepActiveDeviceView step_native_active_view()
{
    const StepActiveResidency residency = step_discrete_particle_storage()
        ? StepActiveResidency::DiscreteDevice
        : ((gizmo_gpu_memory_is_host_coherent() && !gizmo_gpu_default_space_is_host())
           ? StepActiveResidency::CoherentHost
           : StepActiveResidency::Host);
    return {current_kick.count ? current_kick.ids : nullptr, current_kick.count,
            active_layout, published_active_time, published_active_step, residency};
}

bool step_borrow_active_device(StepActiveDeviceView &view)
{
    view = {};
    if(!active_on_device || published_active_time != All.Ti_Current
       || published_active_step != All.NumCurrentTiStep
       || active_layout.generation != particle_arena::layout_stamp().generation) {return false;}
    view = step_native_active_view();
    return true;
}

bool step_borrow_previous_active_device(StepActiveDeviceView &view)
{
    view = {};
    if(!active_on_device || !native_active_publication_valid || All.NumCurrentTiStep <= 0
       || published_active_step != All.NumCurrentTiStep - 1
       || published_active_time < 0 || published_active_time >= All.Ti_Current
       || active_layout.generation != particle_arena::layout_stamp().generation) {return false;}
    view = step_native_active_view();
    return true;
}

#ifdef TRANSPORT_SUBCYCLE
bool step_try_peek_drift_transport_bounds(double &min_transport, double &max_hydro)
{
    const auto lay = particle_arena::layout_stamp();
    if(!drift_receipt.tb_valid
       || !drift_receipt.matches(All.Ti_Current, All.NumCurrentTiStep, lay)
       || candidate_time != All.Ti_Current
       || candidate_layout.generation != lay.generation
       || !step_device_available()
       || gizmo_controlled_stop_local_reason()) {
        return false;
    }
    if(!std::isfinite(drift_receipt.min_transport) || !std::isfinite(drift_receipt.max_hydro)) {
        return false;
    }
    min_transport = drift_receipt.min_transport;
    max_hydro = drift_receipt.max_hydro;
    return true;
}

void step_transport_timestep_bounds(const StepActiveDeviceView &active, double &min_transport, double &max_hydro)
{
    if(!active.count) {return;}
    if(active_drifted_current && drift_receipt.tb_valid
       && drift_receipt.matches(All.Ti_Current, All.NumCurrentTiStep, active.layout)
       && active.is_discrete_device() && active.ids == current_kick.ids && active.count == current_kick.count
       && !gizmo_controlled_stop_local_reason()) {
        min_transport = DMIN(min_transport, drift_receipt.min_transport);
        max_hydro = DMAX(max_hydro, drift_receipt.max_hydro);
        return;
    }
    using namespace particle_arena;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN) | fields(FG_RT), 0, "transport_timestep_bounds");
    const int *ids = active.ids;
    auto *p = phase.p;
    const auto *cell = phase.cell;
    double local_min, local_max;
    try {
        Kokkos::parallel_reduce("transport_timestep_bounds", active.count,
                                KOKKOS_LAMBDA(int k, double &min_dt, double &max_dt) {
            const int i = ids[k];
            if(p[i].Type != 0 || p[i].Mass <= 0) {return;}
            const double hydro_dt = get_particle_timestep_in_physical(i, p);
            const double transport_dt = cell[i].Transport_Dt_Subcycle;
            if(hydro_dt > max_dt) {max_dt = hydro_dt;}
            if(transport_dt > 0 && transport_dt < min_dt) {min_dt = transport_dt;}
        }, Kokkos::Min<double>(local_min), Kokkos::Max<double>(local_max));
        if(!gizmo_gpu_check_last_error("transport_timestep_bounds", active.count)) {
            min_transport = DMIN(min_transport, local_min);
            max_hydro = DMAX(max_hydro, local_max);
        }
    } catch(const std::exception &e) {
        gizmo_request_controlled_stop(90009001, e.what(), __FILE__, __LINE__, __FUNCTION__);
    }
    device_end(phase);
}
#endif

void step_note_active_mass_mutation(void)
{
    drift_receipt.tb_valid = false;
    drift_receipt.zero_mass = -1;
}

bool step_active_known_zero_mass_free(void)
{
    return active_drifted_current
        && drift_receipt.matches(All.Ti_Current, All.NumCurrentTiStep, active_layout)
        && drift_receipt.zero_mass == 0
        && !gizmo_controlled_stop_local_reason();
}

bool step_active_timebins_intact_for_skip(int *out_count)
{
    if(!out_count || !active_on_device || !native_active_publication_valid
       || active_layout.generation != particle_arena::layout_stamp().generation
       || published_active_time != All.Ti_Current
       || published_active_step != All.NumCurrentTiStep
       || !bin_membership_valid || bin_links_dirty || bin_host_import_pending
       || gizmo_controlled_stop_local_reason()) {
        return false;
    }
    long long bin_tot = 0, bin_gas = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        bin_tot += TimeBinCount[b];
        bin_gas += TimeBinCountGas[b];
    }
    if(bin_tot != (long long)NumPart || bin_gas != (long long)N_gas) {
        return false;
    }
    *out_count = current_kick.count;
    return true;
}

int step_active_iteration_count()
{
    // Tree update consumes the previous publication after the sync-point clock advances.
    if(active_on_device && active_layout.generation == particle_arena::layout_stamp().generation) {
        return current_kick.count;
    }
    return (int)ActiveParticleList.size();
}

const int *step_active_device_ids()
{
    if(active_on_device && active_layout.generation == particle_arena::layout_stamp().generation) {
        return current_kick.count ? current_kick.ids : nullptr;
    }
    if(!step_device_storage_accessible()) {return nullptr;}
    step_materialize_active();
    const int count = int(ActiveParticleList.size());
    if(!count || !current_kick.reserve(count, "step_current_kick")) {return nullptr;}
    if(!gizmo_gpu_copy_to_device_staged(current_kick.ids, ActiveParticleList.data(), size_t(count) * sizeof(int))) {return nullptr;}
    current_kick.count = count;
    active_on_device = true;
    native_active_publication_valid = false;
    active_layout = particle_arena::layout_stamp();
    return current_kick.ids;
}

#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
bool step_zoom_bounds(int count, integertime &lower, integertime &upper)
{
    if(!count) {return true;}
    const int *ids = step_active_device_ids();
    if(!ids) {return false;}
    const particle_data *p = P;
    Kokkos::parallel_reduce("step_zoom_time_bounds", count, KOKKOS_LAMBDA(int k, integertime &lo, integertime &hi) {
        const int i = ids[k];
        const integertime ts = p[i].Type == 3 ? TIMEBASE : p[i].dt_step;
        if(ts < lo) {lo = ts;}
        if(ts > hi) {hi = ts;}
    }, Kokkos::Min<integertime>(lower), Kokkos::Max<integertime>(upper));
    return !gizmo_gpu_check_last_error("step_zoom_time_bounds", count);
}
#endif

#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
bool step_reset_sink_gas_search_device(void)
{
    long long active_sinks_est = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        if(TimeBinActive[b]) {active_sinks_est += TimeBinCountSink[b];}
    }
    if(active_sinks_est == 0 && !gizmo_controlled_stop_local_reason()) {
        return true;
    }
    StepActiveDeviceView active;
    if(!step_borrow_active_device(active) || !step_device_storage_accessible()) {return false;}
    if(active.count <= 0) {return true;}
    using namespace particle_arena;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN) | fields(FG_SINK),
                              fields(FG_SINK), "step_reset_sink_gas_search");
    auto *p = phase.p;
    const int *ids = active.ids;
    const Kokkos::DefaultExecutionSpace exec;
    bool ok = false;
    try {
        Kokkos::parallel_for("step_reset_sink_gas_search", Kokkos::RangePolicy<>(exec, 0, active.count),
            KOKKOS_LAMBDA(int k) {
                const int i = ids[k];
                if(p[i].Type == 5 && p[i].do_gas_search_this_timestep) {
                    p[i].dt_since_last_gas_search = 0;
                }
            });
        exec.fence("step_reset_sink_gas_search");
        ok = !gizmo_gpu_check_last_error("step_reset_sink_gas_search", active.count);
    } catch(const std::exception &) {
        try {exec.fence("step_reset_sink_gas_search_err");}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90001022,
                "step_reset_sink_gas_search_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90001022, "step_reset_sink_gas_search_device failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        ok = true; /* stop latched; do not replay on host */
    }
    device_end(phase);
    return ok;
}
#endif

#if defined(PARTICLE_EXCISION) && defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
namespace {
struct NuclearZoomExcisionResult {
    double accreted_mass[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM];
    int excised_gas;
};
NuclearZoomExcisionResult *g_nzoom_excision_dev = nullptr;
NuclearZoomExcisionResult *g_nzoom_excision_pin = nullptr;
void release_nzoom_excision_scratch()
{
    if(g_nzoom_excision_dev) {gizmo_gpu_free_device_unfenced(g_nzoom_excision_dev); g_nzoom_excision_dev = nullptr;}
    if(g_nzoom_excision_pin) {gizmo_gpu_free_pinned_host(g_nzoom_excision_pin); g_nzoom_excision_pin = nullptr;}
}
}

bool step_apply_excision_nuclear_zoom_device(void)
{
    StepActiveDeviceView active;
    if(!step_borrow_active_device(active) || !step_device_storage_accessible()) {return false;}
    if(active.count <= 0) {return true;}
    const double excision_radius = All.ForceSoftening[3];
    const double excision_radius2 = excision_radius * excision_radius;
    struct SpecialPosCopy {
        Vec3<MyDouble> pos[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM];
        int valid[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM];
    } sp{};
    int any_valid = 0;
    for(int j = 0; j < SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM; ++j) {
        sp.pos[j] = All.SpecialParticle_Position_ForRefinement[j];
        sp.valid[j] = (sp.pos[j][0] > -1.e10) ? 1 : 0;
        any_valid |= sp.valid[j];
    }
    if(!any_valid) {return true;}
    if(!g_nzoom_excision_dev) {
        g_nzoom_excision_dev = static_cast<NuclearZoomExcisionResult *>(
            gizmo_gpu_alloc_device(sizeof(NuclearZoomExcisionResult), "nzoom_excision_dev"));
        if(g_nzoom_excision_dev) {
            g_nzoom_excision_pin = static_cast<NuclearZoomExcisionResult *>(
                gizmo_gpu_alloc_pinned_host(sizeof(NuclearZoomExcisionResult), "nzoom_excision_pin"));
        }
        if(!g_nzoom_excision_dev || !g_nzoom_excision_pin) {
            release_nzoom_excision_scratch();
            return false;
        }
        try {Kokkos::push_finalize_hook(release_nzoom_excision_scratch);}
        catch(const std::bad_alloc &) {
            release_nzoom_excision_scratch();
            return false;
        }
    }
    using namespace particle_arena;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(fields(FG_GEOM), fields(FG_GEOM), "apply_excision_nzoom");
    auto *p = phase.p;
    const int *ids = active.ids;
    int shadow_count = 0;
    HostWalkShadowParticle *shadow = nullptr;
    if constexpr (Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible) {
        shadow = host_walk_shadow_writable_ptr(&shadow_count);
    }
    *g_nzoom_excision_pin = {};
    auto *d_res = g_nzoom_excision_dev;
    const Kokkos::DefaultExecutionSpace exec;
    bool launched = false;
    bool ok = false;
    try {
        Kokkos::deep_copy(exec,
            Kokkos::View<NuclearZoomExcisionResult*, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_res, 1),
            Kokkos::View<const NuclearZoomExcisionResult*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_nzoom_excision_pin, 1));
        launched = true;
        Kokkos::parallel_for("apply_excision_nzoom", Kokkos::RangePolicy<>(exec, 0, active.count),
            KOKKOS_LAMBDA(int k) {
                const int i = ids[k];
                if(p[i].Type == 3) {return;} /* special zoom target itself */
                for(int j = 0; j < SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM; ++j) {
                    if(!sp.valid[j]) {continue;}
                    const double r2 = (p[i].Pos - sp.pos[j]).norm_sq();
                    if(r2 < excision_radius2) {
                        const double m = (double)p[i].Mass;
                        if(p[i].Type == 0 && m > 0) {Kokkos::atomic_fetch_or(&d_res->excised_gas, 1);}
                        if(m != 0.0) {Kokkos::atomic_add(&d_res->accreted_mass[j], m);}
                        p[i].Mass = 0;
                        if(shadow && i >= 0 && i < shadow_count) {shadow[i].Mass = 0;}
                    }
                }
            });
        Kokkos::deep_copy(exec,
            Kokkos::View<NuclearZoomExcisionResult*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_nzoom_excision_pin, 1),
            Kokkos::View<const NuclearZoomExcisionResult*, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_res, 1));
        exec.fence("apply_excision_nzoom");
        ok = !gizmo_gpu_check_last_error("apply_excision_nzoom", active.count);
        /* DefaultExecutionSpace just drained both apply_excision_nzoom and any prior
         * deferred second half-step kick in stream order (0 extra fences). */
        gpu_finish_second_halfstep_kick(/*drained=*/true);
    } catch(const std::exception &) {
        try {exec.fence("apply_excision_nzoom_err");}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90001023,
                "step_apply_excision_nuclear_zoom_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gpu_finish_second_halfstep_kick(/*drained=*/true);
        ok = false;
    }
    device_end(phase);
    if(!ok) {
        if(launched) {
            host_walk_shadow_invalidate();
            gizmo_request_controlled_stop(90001023, "step_apply_excision_nuclear_zoom_device failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return true;
        }
        return false;
    }
    for(int j = 0; j < SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM; ++j) {
        All.Mass_Accreted_By_SpecialParticle[j] += g_nzoom_excision_pin->accreted_mass[j];
    }
    if(g_nzoom_excision_pin->excised_gas) {
        ghost_exchange_gas_eligibility_changed("apply_excision");
    }
    return true;
}
#endif

void step_materialize_active()
{
    gpu_finish_first_halfstep_kick(false);
    gpu_finish_second_halfstep_kick();
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    selfshield_finish_async();
#endif
    particle_arena::wait_host_ready(
        particle_arena::fields(particle_arena::FG_GEOM)
        | particle_arena::fields(particle_arena::FG_TIDAL)
        | particle_arena::fields(particle_arena::FG_RT),
        "step_materialize_active");
    if(active_on_host) {return;}
    if(active_layout.generation != particle_arena::layout_stamp().generation) {
        gizmo_fatal_fast_exit(7726, "active list used after particle layout change");
    }
    const int count = current_kick.count;
    ActiveParticleList.resize(count);
    if(count) {OTH_CONTROL_SITE(ActiveIdsReadback);}
    if(count && !gizmo_gpu_copy_from_device_staged(ActiveParticleList.data(), current_kick.ids, size_t(count) * sizeof(int))) {
        ActiveParticleList.clear();
        gizmo_request_controlled_stop(7726, "active list materialization failed", __FILE__, __LINE__, __FUNCTION__);
    }
#ifdef OTH_P0_SCOREBOARD
    if(count) {++oth_active_list_debt[0]; oth_active_list_debt[1] += count;}
    OTH_HOT_DEP_IF(count > 0);
#endif
    active_on_host = true;
}

static bool step_publish_active_impl(const int *rebuild_ranks)
{
    if(!step_device_available()) {return false;}
    const auto pre_layout = particle_arena::layout_stamp();
    const bool reused_candidates = (candidate_time == All.Ti_Current
        && candidate_layout.generation == pre_layout.generation);
    const bool host_bins = !rebuild_ranks && !reused_candidates && coherent_host_timebin_links();
    int positive_mass = 0;
    bool scan_ok = true;
    if(host_bins) {
        // Publish the current active IDs without importing every host bin.
        // Source operations can require this view after changing particle slots.
        try {
            ActiveParticleList.reserve(bin_ranges(TimeBinCount, TimeBinActive).offset[TIMEBINS]);
            make_list_of_active_particles(/*prefer_host=*/true);
        } catch(const std::bad_alloc &) {
            gizmo_request_controlled_stop(7726, "could not rebuild the host active list",
                                          __FILE__, __LINE__, __FUNCTION__);
            return false;
        }
        positive_mass = int(ActiveParticleList.size());
        if(!next_force.reserve(positive_mass, "step_next_force") ||
           (positive_mass && !gizmo_gpu_copy_to_device_staged(next_force.ids, ActiveParticleList.data(),
                                                              size_t(positive_mass) * sizeof(int)))) {return false;}
    } else {
        if(!collect_step_candidates(All.Ti_Current) ||
           !next_force.reserve(next_drift.count, "step_next_force")) {return false;}
        const int count = next_drift.count;
        const int *input = next_drift.ids;
        int *output = next_force.ids;
        const auto *p = P;
        /* On discrete HBM, all active readers run stream-ordered on exec or copy via
         * gizmo_gpu_copy_from_device_staged; keep the scan on CoherentHost so host readers
         * of active.ids never race an unfenced copy. */
        const bool zero_mass_free = !rebuild_ranks && reused_candidates
            && step_discrete_particle_storage()
            && drift_receipt.matches(All.Ti_Current, All.NumCurrentTiStep, pre_layout)
            && drift_receipt.zero_mass == 0;
        if(count) {
            if(zero_mass_free) {
                /* All candidates were verified p[i].Mass > 0 after drift; async D2D copy keeps
                 * next_drift intact for next step's timebin scatter while paying zero scan/fence. */
                try {
                    const Kokkos::DefaultExecutionSpace exec;
                    using DevInts = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    using ConstDevInts = Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    Kokkos::deep_copy(exec, DevInts(output, count), ConstDevInts(input, count));
                    if(gizmo_gpu_check_launch_error("step_publish_active_copy", count)) {
                        gizmo_request_controlled_stop(7726, "active list copy launch failed", __FILE__, __LINE__, __FUNCTION__);
                        positive_mass = 0;
                        scan_ok = false;
                    } else {
                        positive_mass = count;
                    }
                } catch(...) {
                    try {Kokkos::DefaultExecutionSpace().fence("step_publish_active_copy_recover");} catch(...) {}
                    gizmo_request_controlled_stop(7726, "active list copy failed", __FILE__, __LINE__, __FUNCTION__);
                    positive_mass = 0;
                    scan_ok = false;
                }
            } else {
                Kokkos::parallel_scan("step_select_positive_mass", count, KOKKOS_LAMBDA(int k, int &sum, bool final) {
                    const int i = input[k];
                    const bool positive = rebuild_ranks ?
                        ((rebuild_ranks[i] / (bin_tile_size * bin_key_stride)) & bin_positive_flag) != 0 : p[i].Mass > 0;
                    if(positive) {
                        if(final) {output[sum] = i;}
                        ++sum;
                    }
                }, positive_mass);
                if(gizmo_gpu_check_last_error("step_select_positive_mass", count)) {
                    gizmo_request_controlled_stop(7726, "active list construction failed", __FILE__, __LINE__, __FUNCTION__);
                    positive_mass = 0;
                    scan_ok = false;
                }
            }
        }
    }
    next_force.count = positive_mass;
    std::swap(next_force, current_kick);
    active_layout = particle_arena::layout_stamp();
    active_on_device = true;
    active_on_host = host_bins;
    native_active_publication_valid = scan_ok;
    published_active_time = All.Ti_Current;
    published_active_step = All.NumCurrentTiStep;
    active_drifted_current = !host_bins && scan_ok && reused_candidates
        && drift_receipt.matches(All.Ti_Current, All.NumCurrentTiStep, active_layout);
    active_drifted_time = active_drifted_current ? All.Ti_Current : -1;
    active_drifted_step = active_drifted_current ? All.NumCurrentTiStep : -1;
    active_drifted_layout = active_drifted_current ? active_layout : particle_arena::LayoutStamp{};
    if(!rebuild_ranks && active_drifted_current && drift_receipt.type_mask_valid) {
        active_type_receipt = {published_active_time, published_active_step, positive_mass,
                               active_layout, drift_receipt.active_type_mask, true,
                               drift_receipt.type_mask_mutated};
    } else {
        active_type_receipt = {};
    }
    return true;
}

bool step_publish_active() {return step_publish_active_impl(nullptr);}

/* Drift one candidate to `time` (if it is not there yet), counting it in `outside` when it
   leaves the domain extent, and mark it spatially dirty. */
KOKKOS_INLINE_FUNCTION
static void step_drift_one(int i, integertime time, particle_data *p, gas_cell_data *cell,
                           const DriftKickTableView &tables, const EosTableView &eos,
                           const GpuDirtyDeviceTargets &targets, double x, double y, double z, double len,
                           int &outside)
{
    if(p[i].Ti_current != time) {
        drift_particle_impl<true>(i, time, p, cell, &tables, &eos);
        outside += position_outside_domain_extent(p[i].Pos[0], p[i].Pos[1], p[i].Pos[2], x, y, z, len);
    }
    gpu_dirty_mark_device(targets, i);
}

#ifdef GIZMO_DISTRIBUTED_IMF_WITH_NATIVE_DRIFT
namespace {
struct DistributedImfReceipt {
    integertime time = -1;
    long long step = -1;
    particle_arena::LayoutStamp layout{};
};
DistributedImfReceipt distributed_imf_receipt;
}
#endif

bool step_drift_candidates(integertime time)
{
#ifdef GIZMO_DISTRIBUTED_IMF_WITH_NATIVE_DRIFT
    distributed_imf_receipt = {};
#endif
    drift_receipt = {};
    if(!step_device_available()) {gpu_finish_first_halfstep_kick(false); return false;}
    BinRanges rows{};
    if(!collect_step_candidates(time, &rows)) {gpu_finish_first_halfstep_kick(false); return false;}
    const int count = next_drift.count;
#ifdef GIZMO_DISTRIBUTED_IMF_WITH_NATIVE_DRIFT
    StepActiveDeviceView old_active;
    const bool native_imf = !gizmo_controlled_stop_local_reason() && !gizmo_controlled_stop_code()
        && step_borrow_previous_active_device(old_active) && old_active.is_discrete_device();
    const bool old_active_no_type4 = native_imf && (old_active.count == 0
        || (active_type_receipt.matches(old_active) && (active_type_receipt.type_mask & (1u << 4)) == 0u));
    const bool launch_imf = native_imf && !old_active_no_type4;
#endif
    if(!count) {
#ifdef GIZMO_DISTRIBUTED_IMF_WITH_NATIVE_DRIFT
        if(launch_imf) {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            using namespace particle_arena;
            FieldMask imf_reads = fields(FG_GEOM) | fields(FG_TIMEBIN);
#ifdef FIRE_SNE_ENERGY_METAL_DEPENDENCE_EXPERIMENT
            imf_reads |= fields(FG_THERM_COOL);
#endif
            auto phase = device_begin(imf_reads, fields(FG_STELLAR), "step_drift_distributed_imf");
            auto *p = phase.p;
            const int *old_ids = old_active.ids;
            const Kokkos::DefaultExecutionSpace exec;
            try {
                gizmo_gpu_kernel_launch_async(exec, "distributed_imf", old_active.count,
                    KOKKOS_LAMBDA(int k) {update_distributed_imf_particle_core(old_ids[k], p);}, __FILE__, __LINE__);
            } catch(const std::exception &) {
                gizmo_request_controlled_stop(7726, "distributed IMF device launch failed", __FILE__, __LINE__, __FUNCTION__);
            }
            exec.fence("step_drift_distributed_imf");
            gpu_finish_first_halfstep_kick(/*drained=*/true);
            gpu_top_bounds_drain_async_ex(/*already_fenced=*/true);
            const bool imf_err = gizmo_gpu_check_last_error("distributed_imf", old_active.count) != 0;
            if(imf_err) {
                gizmo_request_controlled_stop(7726, "distributed IMF device execution failed", __FILE__, __LINE__, __FUNCTION__);
            }
            device_end(phase);
            if(!imf_err && !gizmo_controlled_stop_local_reason()) {
                distributed_imf_receipt = {time, All.NumCurrentTiStep, old_active.layout};
            }
        } else {
            gpu_finish_first_halfstep_kick(false);
            gpu_top_bounds_drain_async();
            if(old_active_no_type4 && !gizmo_controlled_stop_local_reason()) {
                distributed_imf_receipt = {time, All.NumCurrentTiStep, old_active.layout};
            }
        }
#else
        gpu_finish_first_halfstep_kick(false);
        gpu_top_bounds_drain_async();
#endif
        if(!gizmo_controlled_stop_local_reason()) {
            step_drift_buckets_reset_sorted();
            drift_receipt.time = time;
            drift_receipt.step = All.NumCurrentTiStep;
            drift_receipt.layout = particle_arena::layout_stamp();
            drift_receipt.zero_mass = 0;
            drift_receipt.tb_valid = true;
            drift_receipt.active_type_mask = 0u;
            drift_receipt.type_mask_valid = true;
            drift_receipt.type_mask_mutated = false;
            drift_receipt.buckets_valid = true;
            drift_receipt.buckets_star_mask = galsf_stellar_candidate_type_mask(All.ComovingIntegrationOn);
            drift_receipt.buckets_star_count = 0;
            drift_receipt.buckets_sink_count = 0;
#ifdef TRANSPORT_SUBCYCLE
            drift_receipt.min_transport = MAX_REAL_NUMBER;
            drift_receipt.max_hydro = 0.0;
#endif
        }
        return true;  // an empty step allocates nothing
    }
    int *ids = next_drift.ids;
    if(!step_drift_summary_dev || !step_drift_summary_pin) {
        if(!step_drift_summary_dev) {
            step_drift_summary_dev = static_cast<StepDriftSummary *>(gizmo_gpu_alloc_device(sizeof(StepDriftSummary), "step_drift_summary_dev"));
        }
        if(step_drift_summary_dev && !step_drift_summary_pin) {
            step_drift_summary_pin = static_cast<StepDriftSummary *>(gizmo_gpu_alloc_pinned_host(sizeof(StepDriftSummary), "step_drift_summary_pin"));
        }
        if(!step_drift_summary_dev || !step_drift_summary_pin) {
            if(step_drift_summary_dev) {gizmo_gpu_free_device(step_drift_summary_dev); step_drift_summary_dev = nullptr;}
            if(step_drift_summary_pin) {gizmo_gpu_free_pinned_host(step_drift_summary_pin); step_drift_summary_pin = nullptr;}
            gpu_finish_first_halfstep_kick(false);
            gather_bin_members(rows, count, ids);  // a deferred collection is still owed to next_drift
            return false;
        }
    }
    if(!step_drift_buckets_dev || !step_drift_buckets_pin || !step_drift_buckets_zero_pin) {
        if(!step_drift_buckets_dev) {
            step_drift_buckets_dev = static_cast<StepDriftTypeBuckets *>(
                gizmo_gpu_alloc_device(sizeof(StepDriftTypeBuckets), "step_drift_buckets_dev"));
        }
        if(step_drift_buckets_dev && !step_drift_buckets_pin) {
            step_drift_buckets_pin = static_cast<StepDriftTypeBuckets *>(
                gizmo_gpu_alloc_pinned_host(sizeof(StepDriftTypeBuckets), "step_drift_buckets_pin"));
        }
        if(step_drift_buckets_dev && step_drift_buckets_pin && !step_drift_buckets_zero_pin) {
            step_drift_buckets_zero_pin = static_cast<int *>(
                gizmo_gpu_alloc_pinned_host(2u * sizeof(int), "step_drift_buckets_zero_pin"));
            if(step_drift_buckets_zero_pin) {
                step_drift_buckets_zero_pin[0] = 0;
                step_drift_buckets_zero_pin[1] = 0;
            }
        }
        if(!step_drift_buckets_dev || !step_drift_buckets_pin || !step_drift_buckets_zero_pin) {
            if(step_drift_buckets_dev) {gizmo_gpu_free_device(step_drift_buckets_dev); step_drift_buckets_dev = nullptr;}
            if(step_drift_buckets_pin) {gizmo_gpu_free_pinned_host(step_drift_buckets_pin); step_drift_buckets_pin = nullptr;}
            if(step_drift_buckets_zero_pin) {gizmo_gpu_free_pinned_host(step_drift_buckets_zero_pin); step_drift_buckets_zero_pin = nullptr;}
        }
    }
    GIZMO_GPU_ENSURE_ALL_FRESH();
    DriftKickTableView tables;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables) != 0) {
        gpu_finish_first_halfstep_kick(false);
        gather_bin_members(rows, count, ids);  // a deferred collection is still owed to next_drift
        return false;
    }
    const EosTableView eos = eos_tables_view();
    using namespace particle_arena;
    FieldMask drift_fields = fields(FG_GEOM) | fields(FG_TIMEBIN) | fields(FG_HYDRO_PRIM)
                           | fields(FG_THERM_COOL) | fields(FG_RT);
#ifdef GIZMO_DISTRIBUTED_IMF_WITH_NATIVE_DRIFT
    if(launch_imf) {drift_fields |= fields(FG_STELLAR);}
#endif
    auto phase = device_begin(fields(FG_HYDRO_ACCUM), drift_fields, "step_drift");
    auto *p = phase.p;
    auto *cell = phase.cell;
    const double x = DomainCorner[0], y = DomainCorner[1], z = DomainCorner[2], len = DomainLen;
    const auto targets = gpu_dirty_tracker_device_targets(GPU_DIRTY_FIELD_SPATIAL);
    using DriftResult = Kokkos::View<StepDriftSummary, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>;
    using DriftPinResult = Kokkos::View<StepDriftSummary, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryUnmanaged>;
#ifdef KOKKOS_ENABLE_HIP
    using DriftPolicy = Kokkos::RangePolicy<Kokkos::LaunchBounds<64, 1>>;
#else
    using DriftPolicy = Kokkos::RangePolicy<>;
#endif
    const Kokkos::DefaultExecutionSpace drift_exec;
    const int bin_rows = rows.offset[TIMEBINS];
    const auto bins = membership;
    bool compacted_tb_reduced = false;
    const unsigned int star_mask = galsf_stellar_candidate_type_mask(All.ComovingIntegrationOn);
    StepDriftTypeBuckets *const buckets_dev =
        (step_drift_buckets_dev && step_drift_buckets_pin && step_drift_buckets_zero_pin)
            ? step_drift_buckets_dev : nullptr;
    if(buckets_dev) {
        Kokkos::deep_copy(drift_exec,
            Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(&buckets_dev->star_count, 2u),
            Kokkos::View<const int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryUnmanaged>(step_drift_buckets_zero_pin, 2u));
    }
    if(bin_rows == count) {
        // Deferred gather, no deleted entries: each row is a candidate, gathered where it is drifted.
        Kokkos::parallel_reduce("step_drift_gathered", DriftPolicy(0, count), KOKKOS_LAMBDA(int k, StepDriftSummary &acc) {
            const int b = rows.bin(k);
            const int i = bins.entries[bins.index(b, k - rows.offset[b])];
            ids[k] = i;
            step_drift_one(i, time, p, cell, tables, eos, targets, x, y, z, len, acc.outside);
            if(!(p[i].Mass > 0)) {
                ++acc.zero_mass;
            } else {
                const int tp = p[i].Type;
                acc.active_type_mask |= (tp >= 0 && tp < 31) ? (1u << tp) : (1u << 31);
                step_drift_record_type_bucket(buckets_dev, k, i, tp, star_mask);
#ifdef TRANSPORT_SUBCYCLE
                if(tp == 0) {
                    const double hydro_dt = get_particle_timestep_in_physical(i, p);
                    const double transport_dt = cell[i].Transport_Dt_Subcycle;
                    if(hydro_dt > acc.max_hydro) {acc.max_hydro = hydro_dt;}
                    if(transport_dt > 0 && transport_dt < acc.min_transport) {acc.min_transport = transport_dt;}
                }
#endif
            }
        }, StepDriftSummaryReducer(DriftResult(step_drift_summary_dev)));
    } else if(bin_rows) {
        // Deferred gather over rows with deleted entries: the scan compacts the candidates in bin
        // order, exactly as gather_bin_members does, and drifts each once in its final pass.
        StepDriftSummary *summary = step_drift_summary_dev;
        step_drift_summary_pin->init_identity();
        Kokkos::deep_copy(drift_exec, DriftResult(step_drift_summary_dev), DriftPinResult(step_drift_summary_pin));
        Kokkos::parallel_scan("step_drift_compacted", DriftPolicy(0, bin_rows), KOKKOS_LAMBDA(int row, int &sum, bool final) {
            const int b = rows.bin(row);
            const int i = bins.entries[bins.index(b, row - rows.offset[b])];
            if(i < 0) {return;}
            if(final) {
                ids[sum] = i;
                int moved_out = 0;
                step_drift_one(i, time, p, cell, tables, eos, targets, x, y, z, len, moved_out);
                if(moved_out) {Kokkos::atomic_add(&summary->outside, moved_out);}
                if(!(p[i].Mass > 0)) {
                    Kokkos::atomic_add(&summary->zero_mass, 1);
                } else {
                    const int tp = p[i].Type;
                    const unsigned int tbit = (tp >= 0 && tp < 31) ? (1u << tp) : (1u << 31);
                    if((Kokkos::atomic_load(&summary->active_type_mask) & tbit) == 0u) {
                        Kokkos::atomic_fetch_or(&summary->active_type_mask, tbit);
                    }
                    step_drift_record_type_bucket(buckets_dev, sum, i, tp, star_mask);
                }
            }
            ++sum;
        });
#if defined(TRANSPORT_SUBCYCLE)
        if(!step_drift_tb_out_dev) {
            step_drift_tb_out_dev = static_cast<StepTransportBounds *>(
                gizmo_gpu_alloc_device(sizeof(StepTransportBounds), "step_drift_tb_out_dev"));
        }
        if(!step_drift_tb_out_pin) {
            step_drift_tb_out_pin = static_cast<StepTransportBounds *>(
                gizmo_gpu_alloc_pinned_host(sizeof(StepTransportBounds), "step_drift_tb_out_pin"));
        }
        if(step_drift_tb_out_dev && step_drift_tb_out_pin) {
            using TbView = Kokkos::View<StepTransportBounds, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>;
            Kokkos::parallel_reduce("step_drift_compacted_tb", Kokkos::RangePolicy<>(0, count),
                KOKKOS_LAMBDA(int k, StepTransportBounds &tb) {
                    const int i = ids[k];
                    if(p[i].Type != 0 || !(p[i].Mass > 0)) {return;}
                    const double hydro_dt = get_particle_timestep_in_physical(i, p);
                    const double transport_dt = cell[i].Transport_Dt_Subcycle;
                    if(hydro_dt > tb.max_hydro) {tb.max_hydro = hydro_dt;}
                    if(transport_dt > 0 && transport_dt < tb.min_transport) {tb.min_transport = transport_dt;}
                }, StepTransportBoundsReducer(TbView(step_drift_tb_out_dev)));
            compacted_tb_reduced = true;
        }
#endif
    } else {
        Kokkos::parallel_reduce("step_drift_candidates", DriftPolicy(0, count), KOKKOS_LAMBDA(int k, StepDriftSummary &acc) {
            const int i = ids[k];
            step_drift_one(i, time, p, cell, tables, eos, targets, x, y, z, len, acc.outside);
            if(!(p[i].Mass > 0)) {
                ++acc.zero_mass;
            } else {
                const int tp = p[i].Type;
                acc.active_type_mask |= (tp >= 0 && tp < 31) ? (1u << tp) : (1u << 31);
                step_drift_record_type_bucket(buckets_dev, k, i, tp, star_mask);
#ifdef TRANSPORT_SUBCYCLE
                if(tp == 0) {
                    const double hydro_dt = get_particle_timestep_in_physical(i, p);
                    const double transport_dt = cell[i].Transport_Dt_Subcycle;
                    if(hydro_dt > acc.max_hydro) {acc.max_hydro = hydro_dt;}
                    if(transport_dt > 0 && transport_dt < acc.min_transport) {acc.min_transport = transport_dt;}
                }
#endif
            }
        }, StepDriftSummaryReducer(DriftResult(step_drift_summary_dev)));
    }
    const char *completion_site = "step_drift_candidates";
#ifdef GIZMO_DISTRIBUTED_IMF_WITH_NATIVE_DRIFT
    if(launch_imf) {
        completion_site = "step_drift_and_distributed_imf";
        // Evaluate with the new clock and positions but in the old publication's slots.
        // The existing drift completion covers the IMF update before any host tree read.
        const int *old_ids = old_active.ids;
        const Kokkos::DefaultExecutionSpace exec;
        try {
            gizmo_gpu_kernel_launch_async(exec, "distributed_imf", old_active.count,
                KOKKOS_LAMBDA(int k) {update_distributed_imf_particle_core(old_ids[k], p);}, __FILE__, __LINE__);
        } catch(const std::exception &) {
            // The existing drift fence still drains any work submitted before the error.
            gizmo_request_controlled_stop(7726, "distributed IMF device launch failed", __FILE__, __LINE__, __FUNCTION__);
        }
    }
#endif
    Kokkos::deep_copy(drift_exec, DriftPinResult(step_drift_summary_pin), DriftResult(step_drift_summary_dev));
    if(buckets_dev) {
        Kokkos::deep_copy(drift_exec,
            Kokkos::View<StepDriftTypeBuckets, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryUnmanaged>(step_drift_buckets_pin),
            Kokkos::View<const StepDriftTypeBuckets, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(buckets_dev));
    }
#if defined(TRANSPORT_SUBCYCLE)
    if(compacted_tb_reduced && step_drift_tb_out_dev && step_drift_tb_out_pin) {
        using TbDev = Kokkos::View<StepTransportBounds, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>;
        using TbPin = Kokkos::View<StepTransportBounds, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryUnmanaged>;
        Kokkos::deep_copy(drift_exec, TbPin(step_drift_tb_out_pin), TbDev(step_drift_tb_out_dev));
    }
#endif
    const bool shadow_enqueued = host_walk_shadow_enqueue_device_indices(ids, count);
    OTH_CONTROL_SITE(StepDriftFence);
    drift_exec.fence("step_drift_candidates");
    gpu_finish_first_halfstep_kick(/*drained=*/true);
    gpu_top_bounds_drain_async_ex(/*already_fenced=*/true);
    const bool drift_err = gizmo_gpu_check_last_error(completion_site, count) != 0;
    if(drift_err) {
        gizmo_request_controlled_stop(7726, "resident drift or shadow publication failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    device_end(phase);
    gizmo_note_device_geometry_write();
    /* Host walkers may still read the shadow after a resident drift. Publish the
     * advanced rows before they can predict again from the pre-drift state. */
    if(drift_err) {host_walk_shadow_invalidate();}
    else if(shadow_enqueued) {host_walk_shadow_finish_enqueued(count);}
    else {host_walk_shadow_update_device_indices(ids, count);}
    if(!drift_err && !gizmo_controlled_stop_local_reason()) {
        step_drift_buckets_reset_sorted();
        drift_receipt.time = time;
        drift_receipt.step = All.NumCurrentTiStep;
        drift_receipt.layout = particle_arena::layout_stamp();
        drift_receipt.zero_mass = step_drift_summary_pin->zero_mass;
        drift_receipt.active_type_mask = step_drift_summary_pin->active_type_mask;
        drift_receipt.type_mask_valid = true;
        drift_receipt.type_mask_mutated = false;
        drift_receipt.buckets_valid = (buckets_dev != nullptr);
        drift_receipt.buckets_star_mask = star_mask;
        drift_receipt.buckets_star_count = buckets_dev ? step_drift_buckets_pin->star_count : -1;
        drift_receipt.buckets_sink_count = buckets_dev ? step_drift_buckets_pin->sink_count : -1;
        const bool direct_reduce = (bin_rows == count || bin_rows == 0);
        drift_receipt.tb_valid = direct_reduce || compacted_tb_reduced;
#ifdef TRANSPORT_SUBCYCLE
        if(direct_reduce) {
            drift_receipt.min_transport = step_drift_summary_pin->min_transport;
            drift_receipt.max_hydro = step_drift_summary_pin->max_hydro;
        }
        else if(compacted_tb_reduced && step_drift_tb_out_pin) {
            drift_receipt.min_transport = step_drift_tb_out_pin->min_transport;
            drift_receipt.max_hydro = step_drift_tb_out_pin->max_hydro;
        }
#endif
    }
    if(!drift_err && step_drift_summary_pin->outside > 0) {DomainExtentOutgrownLocal = 1;}
#ifdef GIZMO_DISTRIBUTED_IMF_WITH_NATIVE_DRIFT
    if(native_imf && !drift_err && !gizmo_controlled_stop_local_reason()) {
        distributed_imf_receipt = {time, All.NumCurrentTiStep, old_active.layout};
    }
#endif
    return true;
}

/* ======================================================================================== */
/* ===== DEVICE KICKS (FIRST/SECOND HALF-STEP AND PM LONG-RANGE) ========================== */
/* ======================================================================================== */

static int           *g_sfr_filt_in_dev    = NULL;
static int           *g_sfr_filt_out_dev   = NULL;
static unsigned char *g_sfr_filt_flags_dev = NULL;
static int           *g_sfr_filt_cnt_dev   = NULL;
static int            g_sfr_filt_cap       = 0;
struct GpuSfrEvalPacket {
    double stats[1 + TIMEBINS];
    int count;
};
static GpuSfrEvalPacket       *g_sfr_eval_pkt_dev      = NULL;
static GpuSfrEvalPacket       *g_sfr_eval_pkt_pin      = NULL;
static GpuSfrEvalPacket       *g_sfr_eval_pkt_zero_pin = NULL;
static struct GpuSfrFormCand  *g_sfr_eval_cands_dev    = NULL;
static int                     g_sfr_eval_cands_cap    = 0;

static void gpu_sfr_filter_release_(void)
{
    if(g_sfr_eval_cands_dev)    {gizmo_gpu_free_device(g_sfr_eval_cands_dev);       g_sfr_eval_cands_dev    = NULL; g_sfr_eval_cands_cap = 0;}
    if(g_sfr_eval_pkt_dev)      {gizmo_gpu_free_device(g_sfr_eval_pkt_dev);         g_sfr_eval_pkt_dev      = NULL;}
    if(g_sfr_eval_pkt_pin)      {gizmo_gpu_free_pinned_host(g_sfr_eval_pkt_pin);    g_sfr_eval_pkt_pin      = NULL;}
    if(g_sfr_eval_pkt_zero_pin) {gizmo_gpu_free_pinned_host(g_sfr_eval_pkt_zero_pin); g_sfr_eval_pkt_zero_pin = NULL;}
    if(g_sfr_filt_cnt_dev)      {gizmo_gpu_free_device(g_sfr_filt_cnt_dev);         g_sfr_filt_cnt_dev      = NULL;}
    if(g_sfr_filt_flags_dev)    {gizmo_gpu_free_device(g_sfr_filt_flags_dev);       g_sfr_filt_flags_dev    = NULL;}
    if(g_sfr_filt_out_dev)      {gizmo_gpu_free_device(g_sfr_filt_out_dev);         g_sfr_filt_out_dev      = NULL;}
    if(g_sfr_filt_in_dev)       {gizmo_gpu_free_device(g_sfr_filt_in_dev);          g_sfr_filt_in_dev       = NULL;}
    g_sfr_filt_cap = 0;
}

static void *first_kick_event = nullptr;
static bool first_kick_event_recorded = false;
static int pending_first_kick_count = 0;
static void *second_kick_event = nullptr;
static bool second_kick_event_recorded = false;
static int pending_second_kick_count = 0;
static uint64_t pending_second_kick_hf_seq = 0;

void gpu_kicks_release(void)
{
    gpu_finish_first_halfstep_kick(false);
    gpu_finish_second_halfstep_kick();
    hydro_force_finish_final_async();
    gizmo_gpu_stream_event_destroy(first_kick_event);
    first_kick_event = nullptr;
    first_kick_event_recorded = false;
    gizmo_gpu_stream_event_destroy(second_kick_event);
    second_kick_event = nullptr;
    second_kick_event_recorded = false;
    gpu_sfr_filter_release_();
}

struct KickTimeBinActiveCopy {
    int active[TIMEBINS];
};

namespace {

StepIndices wake_blocks, woken_ids, wake_candidates, wake_pending, wake_block_counts;
std::vector<int> woken_host_ids;
int wake_count = 0;

struct DeviceWakeSummary {
    TimestepBinState bins;
    int incoming[TIMEBINS], outside, bad_timestep;
    int moved_count, appended_pages = -1;
    int append_old[TIMEBINS];
    int append_observed[TIMEBINS];
    int append_cursor[TIMEBINS];
};

DeviceWakeSummary *wake_summary_dev = nullptr;
DeviceWakeSummary *wake_summary_pin = nullptr;

#ifdef GIZMO_STEP_DEVICE_WAKE_SUPPORTED
static void invalidate_wake_membership()
{
    bin_membership_valid = false;
    bin_links_dirty = true;
    candidate_layout = {};
    wake_count = 0;
    host_walk_shadow_invalidate();
}

/* The small ordered batch can append directly when no bin needs survivor
 * compaction. At most one page can be needed per move. The caller certifies
 * room for the whole admitted bound before any particle is changed. */
static constexpr int wake_append_limit = 64;
static constexpr int wake_append_fallback = -1;
static constexpr int wake_append_invalid = -2;

KOKKOS_INLINE_FUNCTION
static int append_woken_bins(const BinPages &bins, const int *free_pages,
                             int free_count, DeviceWakeSummary &summary,
                             const int *ids, const particle_data *p, int nlocal)
{
    const int count = summary.moved_count;
    if(count < 0 || count > nlocal) {return wake_append_invalid;}
    if(count == 0 || count > wake_append_limit || gizmo_gpu_device_has_error()) {return wake_append_fallback;}
    int pages = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        const int old_sz = summary.append_old[b];
        const int incoming = summary.incoming[b];
        const int live = summary.bins.count[b] - incoming;
        if(incoming < 0 || incoming > count || live < 0 || live > old_sz) {return wake_append_invalid;}
        if(old_sz > 2LL * live || old_sz > INT_MAX - incoming) {return wake_append_fallback;}
        const int final_sz = old_sz + incoming;
        const int final_pages = bin_page_count(final_sz);
        if(final_pages > bins.stride) {return wake_append_fallback;}
        pages += final_pages - bin_page_count(old_sz);
        summary.append_observed[b] = 0;
        summary.append_cursor[b] = old_sz;
    }
    if(pages > free_count) {return wake_append_fallback;}
    for(int k = 0; k < count; ++k) {
        const int i = ids[k];
        if(i < 0 || i >= nlocal) {return wake_append_invalid;}
        const int bin = p[i].TimeBin;
        if(bin < 0 || bin >= TIMEBINS) {return wake_append_invalid;}
        ++summary.append_observed[bin];
    }
    for(int b = 0; b < TIMEBINS; ++b) {
        if(summary.append_observed[b] != summary.incoming[b]) {return wake_append_invalid;}
    }

    int next_page = free_count - pages;
    for(int b = 0; b < TIMEBINS; ++b) {
        const int old_sz = summary.append_old[b];
        const int before = bin_page_count(old_sz);
        const int after = bin_page_count(old_sz + summary.incoming[b]);
        for(int page = before; page < after; ++page) {
            bins.directory[size_t(b) * bins.stride + page] = free_pages[next_page++];
        }
    }
    for(int k = 0; k < count; ++k) {
        const int i = ids[k], bin = p[i].TimeBin;
        bins.put(bin, summary.append_cursor[bin]++, i);
    }
    return pages;
}

#if !defined(HYDRO_MESHLESS_FINITE_VOLUME) || (HYDRO_FIX_MESH_MOTION >= 5)
KOKKOS_FUNCTION __attribute__((noinline))
static void step_wake_kick(int i, integertime start, integertime end, int mode, particle_data *p,
                           gas_cell_data *cell, const KickTimeBinActiveCopy &active,
                           const DriftKickTableView &tables, const EosTableView &eos)
{
    do_the_kick_impl(i, start, end, p[i].Ti_current, mode, p, cell, active.active, &tables, &eos);
}
#endif

KOKKOS_FUNCTION __attribute__((noinline))
bool step_wake_one(int i, particle_data *p, gas_cell_data *cell, DeviceWakeSummary *summary,
                   const BinPages &bins, int max_next_bin, int floor_bin, int offset, integertime now,
                   const KickTimeBinActiveCopy &active, const DriftKickTableView &tables, const EosTableView &eos,
                   const GpuDirtyDeviceTargets &targets, WakeupDirtyDeviceView dirty,
                   int &moved, double x, double y, double z, double len)
{
#if !defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE)
    if(p[i].Type != 0) {return true;}
#endif
    const int old = p[i].TimeBin;
    if(p[i].Mass <= 0 || active.active[old]) {return true;}
    const int flag = p[i].wakeup;
    const int waker = flag > 0 ? wakeup_timebin_from_flag(flag) : -1;
    int bin = flag > 0 ? IMAX(floor_bin, IMAX(0, waker - offset)) : max_next_bin;
#if !defined(HYDRO_MESHLESS_FINITE_VOLUME) || (HYDRO_FIX_MESH_MOTION >= 5)
    const bool starts_now = p[i].integertime_step() == GET_INTEGERTIME_FROM_TIMEBIN(old);
#endif
#ifndef HYDRO_MESHLESS_FINITE_VOLUME
    const bool hydro_starts_now = flag > 0 && bin < TIMEBINS && active.active[bin] && starts_now;
#else
    const bool hydro_starts_now = false;
#endif
    if(bin > max_next_bin && !hydro_starts_now) {bin = max_next_bin;}
    if(bin >= old) {return true;}
    while(bin > 0 && !active.active[bin]) {--bin;}
#ifdef STOP_WHEN_BELOW_MINTIMESTEP
    if(flag > 0 && (double)GET_INTEGERTIME_FROM_TIMEBIN(bin) * All.Timebase_interval < All.MinSizeTimestep) {
        Kokkos::atomic_fetch_or(&summary->bad_timestep, 1);
    }
#endif
    if(p[i].Ti_current < now) {
        drift_particle_impl<true>(i, now, p, cell, &tables, &eos);
        if(position_outside_domain_extent(p[i].Pos[0], p[i].Pos[1], p[i].Pos[2], x, y, z, len)) {
            Kokkos::atomic_fetch_or(&summary->outside, 1);
        }
    }
    const integertime tstart = IMAX(p[i].Ti_begstep + p[i].integertime_step(), p[i].Ti_current);
#if !defined(HYDRO_MESHLESS_FINITE_VOLUME) || (HYDRO_FIX_MESH_MOTION >= 5)
    const integertime midpoint = p[i].Ti_begstep + p[i].integertime_step() / 2;
#endif
    step_move_timebin(summary->bins, i, bin, p, cell, false);
    // Clear the exact old slot. A later return to the same bin cannot
    // revive a stale reference, even across multiple wake cycles.
    if(bins.entries) {bins.entries[bins.slot[i]] = -1;}
    Kokkos::atomic_add(&summary->incoming[bin], 1);
    moved = i;
    gpu_dirty_mark_device(targets, i);
#if !defined(HYDRO_MESHLESS_FINITE_VOLUME) || (HYDRO_FIX_MESH_MOTION >= 5)
    if(starts_now) {step_wake_kick(i, midpoint, now, 1, p, cell, active, tables, eos);}
#endif
    if(now < tstart) {set_predicted_quantities_for_extra_physics_impl(i, p, cell, &eos);}
    p[i].Ti_begstep = now;
    p[i].dt_step = GET_INTEGERTIME_FROM_TIMEBIN(bin);
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    p[i].TimestepDilationFactor = timestep_live_dilation(i, p);
#endif
#if !defined(HYDRO_MESHLESS_FINITE_VOLUME) || (HYDRO_FIX_MESH_MOTION >= 5)
    if(starts_now) {
#ifndef HYDRO_MESHLESS_FINITE_VOLUME
        step_wake_kick(i, now, now + p[i].integertime_step() / 2, 0, p, cell, active, tables, eos);
#else
        // The time-bin first half-kick opens the new step for MFV gas.
#endif
        if(flag > 0) {p[i].wakeup = 0; dirty.dirty[i] = 0;}
    }
#endif
    (void)dirty;
    return p[i].wakeup != 0;
}

static void step_finish_wake_host_links(const int *ids, int count)
{
    for(int k = 0; k < count; ++k) {
        const int i = ids[k], prev = PrevInTimeBin[i], next = NextInTimeBin[i];
        // Interior nodes need no old-bin metadata. Only a head or tail
        // lookup scans the small time-bin table.
        if(prev >= 0) {NextInTimeBin[prev] = next;}
        else {
            auto *head = std::find(FirstInTimeBin, FirstInTimeBin + TIMEBINS, i);
            if(head == FirstInTimeBin + TIMEBINS) {gizmo_fatal_fast_exit(7726, "woken particle missing from host time-bin heads");}
            *head = next;
        }
        if(next >= 0) {PrevInTimeBin[next] = prev;}
        else {
            auto *tail = std::find(LastInTimeBin, LastInTimeBin + TIMEBINS, i);
            if(tail == LastInTimeBin + TIMEBINS) {gizmo_fatal_fast_exit(7726, "woken particle missing from host time-bin tails");}
            *tail = prev;
        }
        append_host_timebin_link(i, P[i].TimeBin, FirstInTimeBin, LastInTimeBin);
    }
}
#endif

} // namespace

void step_reset_wakeups() {wake_count = 0;}

const int *step_woken_device_ids(int *count)
{
    *count = wake_count;
    return wake_count ? woken_ids.ids : nullptr;
}

void step_release_wakeups()
{
    wake_blocks.release();
    woken_ids.release();
    wake_candidates.release();
    wake_pending.release();
    wake_block_counts.release();
    std::vector<int>().swap(woken_host_ids);
    if(wake_summary_dev) {gizmo_gpu_free_device(wake_summary_dev); wake_summary_dev = nullptr;}
    if(wake_summary_pin) {gizmo_gpu_free_pinned_host(wake_summary_pin); wake_summary_pin = nullptr;}
}

#ifdef GIZMO_STEP_DEVICE_WAKE_SUPPORTED
static bool step_rebuild_wakeup_sidecar_device()
{
    if(!WakeupDirty || !WakeupDirtyBlock || !WakeupDirtyBlockQueue) {return false;}
    const int nlocal = NumPart;
    const int local_blocks = wakeup_sidecar_block_count(nlocal);
    const int capacity_blocks = wakeup_sidecar_block_count(All.MaxPart);
    if(capacity_blocks <= 0 || WakeupDirtyBlockQueueCap < local_blocks) {return false;}
    const auto dirty = wakeup_sidecar_device_view();
    const Kokkos::DefaultExecutionSpace exec;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    using namespace particle_arena;
    auto phase = device_begin(fields(FG_TIMEBIN), 0, "step_wake_rebuild_sidecar");
    const auto *p = phase.p;
    bool ok = false;
    try {
        Kokkos::parallel_for("step_wake_rebuild_clear", Kokkos::RangePolicy<>(exec, 0, capacity_blocks),
            KOKKOS_LAMBDA(int block) {
                dirty.blk[block] = 0;
                if(block == 0) {dirty.queue[0] = dirty.queue[1] = 0;}
            });
        if(nlocal > 0) {
            Kokkos::parallel_for("step_wake_rebuild_scan", Kokkos::RangePolicy<>(exec, 0, nlocal),
                KOKKOS_LAMBDA(int i) {
                    volatile int wake = p[i].wakeup;
                    if(wake) {wakeup_sidecar_mark_device(dirty, i);}
                    else {dirty.dirty[i] = 0;}
                });
        }
        exec.fence("step_wake_rebuild_sidecar");
        ok = !gizmo_gpu_check_last_error("step_wake_rebuild_sidecar", nlocal)
             && !dirty.queue[1] && !gizmo_controlled_stop_local_reason();
    } catch(...) {
        try {exec.fence("step_wake_rebuild_sidecar_recovery");}
        catch(...) {gizmo_fatal_fast_exit(7726, "could not drain failed device wakeup sidecar rebuild");}
        ok = false;
    }
    device_end(phase);
    if(ok) {WakeupDirtyValid = 1;}
    return ok;
}
#endif

bool step_commit_wakeups(int max_next_bin, int floor_bin, int offset, int *moved_out)
{
#ifndef GIZMO_STEP_DEVICE_WAKE_SUPPORTED
    (void)max_next_bin; (void)floor_bin; (void)offset; (void)moved_out;
    return false;
#else
    if(!step_device_available() || !WakeupDirtyBlockQueue || !WakeupDirtyBlock || !WakeupDirty) {return false;}
    const bool host_bins = coherent_host_timebin_links();
    if(!host_bins && !membership_current()) {return false;}
    if(!WakeupDirtyValid && !step_rebuild_wakeup_sidecar_device()) {return false;}
    const auto dirty = wakeup_sidecar_device_view();
    const int blocks_count = dirty.queue[0], local_blocks = wakeup_sidecar_block_count(NumPart);
    const int capacity_blocks = wakeup_sidecar_block_count(All.MaxPart);
    if(dirty.queue[1] || blocks_count > dirty.queue_cap) {return false;}
    if(blocks_count <= 0) {return true;}
    const long long lane_count = (long long)blocks_count * WAKEUP_DIRTY_BLOCK_SIZE;
    if(lane_count > INT_MAX) {return false;}
    const int lanes = int(lane_count);
    const int max_moved = std::min(NumPart, lanes);
    if(!wake_blocks.reserve(blocks_count, "step_wake_blocks") ||
       !wake_pending.reserve(blocks_count, "step_wake_pending") ||
       !wake_block_counts.reserve(blocks_count, "step_wake_block_counts") ||
       !wake_candidates.reserve(lanes, "step_wake_candidates") ||
       !woken_ids.reserve(max_moved, "step_woken_ids") ||
       (!host_bins && !reserve_bin_partition(max_moved))) {return false;}
    if(host_bins) {
        try {woken_host_ids.resize(max_moved);}
        catch(const std::bad_alloc &) {return false;}
    }
    if(!wake_summary_dev) {wake_summary_dev = static_cast<DeviceWakeSummary *>(gizmo_gpu_alloc_device(sizeof(DeviceWakeSummary), "step_wake_summary_dev"));}
    if(!wake_summary_pin) {wake_summary_pin = static_cast<DeviceWakeSummary *>(gizmo_gpu_alloc_pinned_host(sizeof(DeviceWakeSummary), "step_wake_summary_pin"));}
    if(!wake_summary_dev || !wake_summary_pin) {return false;}
    *wake_summary_pin = {};
    wake_summary_pin->bins.load_totals();
    const int available_pages = bin_free_count;
    const bool admit_append = !host_bins && available_pages >= std::min(max_moved, wake_append_limit);
    const int shadow_bound = std::min(max_moved, wake_append_limit);
    if(admit_append) {std::copy_n(bin_sizes, TIMEBINS, wake_summary_pin->append_old);}
    auto *summary = wake_summary_dev;
    const int *free_pages = bin_free_pages;
    const integertime now = All.Ti_Current;
    const int nlocal = NumPart;
    auto *blocks = wake_blocks.ids;
    auto *pending = wake_pending.ids;
    auto *block_counts = wake_block_counts.ids;

    GIZMO_GPU_ENSURE_ALL_FRESH();
    DriftKickTableView tables;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables)) {return false;}
    const EosTableView eos = eos_tables_view();
    using DevBlocks = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const Kokkos::DefaultExecutionSpace wake_exec;
    const bool small_wake_fused = (blocks_count <= 32 && !gizmo_gpu_default_space_is_host());
    const bool mid_wake_sort = (!small_wake_fused && blocks_count <= 4096 && !gizmo_gpu_default_space_is_host());
    try {
        Kokkos::deep_copy(wake_exec,
            Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                reinterpret_cast<char *>(wake_summary_dev), sizeof(DeviceWakeSummary)),
            Kokkos::View<const char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                reinterpret_cast<const char *>(wake_summary_pin), sizeof(DeviceWakeSummary)));
        if(small_wake_fused) {
            if(blocks_count > 1) {
                /* Stream-ordered 1-launch snapshot + insertion sort + pending zero (eliminates Kokkos::sort
                 * internal fence and separate clear_pending launch for 2..32 dirty blocks; blocks_count==1
                 * snapshots inline inside step_wake_commit_small). */
                Kokkos::parallel_for("step_snapshot_sort_wake_blocks", Kokkos::RangePolicy<>(wake_exec, 0, 1),
                    KOKKOS_LAMBDA(int) {
                        for(int k = 0; k < blocks_count; ++k) {
                            blocks[k] = dirty.queue[k + 2];
                            pending[k] = 0;
                        }
                        for(int i = 1; i < blocks_count; ++i) {
                            const int key = blocks[i];
                            int j = i - 1;
                            while(j >= 0 && blocks[j] > key) {
                                blocks[j + 1] = blocks[j];
                                --j;
                            }
                            blocks[j + 1] = key;
                        }
                    });
            }
        } else if(mid_wake_sort) {
            /* Stream-ordered 1-WG queue snapshot + LDS bitonic sort + pending zero (32 < blocks_count <= 4096,
             * <= 16 KiB LDS). Replaces Kokkos::sort (BinSort scalar min/max fences) and clear_pending
             * without changing queue semantics or relying on dirty.blk[] outside the queue. */
#ifdef KOKKOS_ENABLE_HIP
            using SortTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<256, 1>>;
#else
            using SortTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
#endif
            using SortTeamMember = SortTeamPolicy::member_type;
            using SortScratch = Kokkos::View<int *, SortTeamMember::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            int sort_n = 1;
            while(sort_n < blocks_count) {sort_n <<= 1;}
            auto sort_fn = KOKKOS_LAMBDA(const SortTeamMember &team) {
                SortScratch s_blk(team.team_scratch(0), sort_n);
                const int tid = team.team_rank();
                const int tsz = team.team_size();
                for(int i = tid; i < sort_n; i += tsz) {
                    s_blk(i) = (i < blocks_count) ? dirty.queue[i + 2] : INT_MAX;
                }
                team.team_barrier();
                for(int k = 2; k <= sort_n; k <<= 1) {
                    for(int j = k >> 1; j > 0; j >>= 1) {
                        for(int i = tid; i < sort_n; i += tsz) {
                            const int ixj = i ^ j;
                            if(ixj > i) {
                                const bool ascending = ((i & k) == 0);
                                const int a = s_blk(i);
                                const int b = s_blk(ixj);
                                if((ascending && a > b) || (!ascending && a < b)) {
                                    s_blk(i) = b;
                                    s_blk(ixj) = a;
                                }
                            }
                        }
                        team.team_barrier();
                    }
                }
                for(int i = tid; i < blocks_count; i += tsz) {
                    blocks[i] = s_blk(i);
                    pending[i] = 0;
                }
            };
            const size_t sort_shmem = SortScratch::shmem_size(sort_n);
            SortTeamPolicy probe_sort(wake_exec, 1, Kokkos::AUTO);
            probe_sort.set_scratch_size(0, Kokkos::PerTeam(sort_shmem));
            const int max_sort_ts = probe_sort.team_size_max(sort_fn, Kokkos::ParallelForTag());
            const int sort_ts = std::max(1, std::min(256, max_sort_ts > 0 ? max_sort_ts : 1));
            SortTeamPolicy sort_pol(wake_exec, 1, sort_ts);
            sort_pol.set_scratch_size(0, Kokkos::PerTeam(sort_shmem));
            Kokkos::parallel_for("step_snapshot_sort_wake_blocks_mid", sort_pol, sort_fn);
        } else {
            Kokkos::parallel_for("step_snapshot_wake_blocks", Kokkos::RangePolicy<>(wake_exec, 0, blocks_count), KOKKOS_LAMBDA(int k) {
                blocks[k] = dirty.queue[k + 2];
            });
            if(blocks_count > 1) {Kokkos::sort(wake_exec, DevBlocks(blocks, blocks_count));}
        }
    } catch(...) {
        try {Kokkos::fence("step_wake_prepare_failure");}
        catch(...) {gizmo_fatal_fast_exit(7726, "could not drain device wakeup preparation");}
        return false;
    }
    auto *output = woken_ids.ids;
    const auto bins = host_bins ? BinPages{} : membership;
    auto *moved = wake_candidates.ids;
    const double x = DomainCorner[0], y = DomainCorner[1], z = DomainCorner[2], len = DomainLen;
    const auto targets = gpu_dirty_tracker_device_targets(GPU_DIRTY_FIELD_SPATIAL);
    KickTimeBinActiveCopy active{};
    for(int bin = 0; bin < TIMEBINS; ++bin) {active.active[bin] = TimeBinActive[bin];}

    using namespace particle_arena;
    auto phase = device_begin(fields(FG_HYDRO_ACCUM), fields(FG_COLD_ALL), "step_wake_commit");
    auto *p = phase.p;
    auto *cell = phase.cell;
    bool shadow_enqueued = false;
    try {
        if(small_wake_fused) {
            /* 2-launch grid-wide TeamPolicy small-block wakeup path (<=32 dirty blocks):
             *   1) step_wake_commit_small: 1 workgroup per dirty block processes all 4096 lanes in
             *      parallel chunks of team_size (<=64, dynamically queried via team_size_max),
             *      compacting moved lanes in deterministic ascending lane order into
             *      moved[k*4096 .. k*4096+cnt-1] without touching non-moved global slots.
             *   2) step_wake_finalize_small: 1 workgroup requeues pending blocks (honoring
             *      capacity_blocks & duplicate skip), prefix-sums block_counts[], copies moved
             *      slices in parallel into output[], sets summary->moved_count, and runs
             *      append_woken_bins() when admitted. Eliminates 2 parallel_scans + wake_append. */
#ifdef KOKKOS_ENABLE_HIP
            using WakeTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>;
#else
            using WakeTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
#endif
            using WakeTeamMember = WakeTeamPolicy::member_type;
            using WakeScratch = Kokkos::View<int *, WakeTeamMember::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            constexpr int kMaxWakeTeam = 64;
            constexpr int kCommitScratchInts = kMaxWakeTeam + 3; /* [0..63]=s_moved, 64=s_pending, 65=s_any, 66=s_out_count */
            auto commit_fn = KOKKOS_LAMBDA(const WakeTeamMember &team) {
                WakeScratch scr(team.team_scratch(0), kCommitScratchInts);
                const int k = team.league_rank();
                const int tid = team.team_rank();
                const int tsz = team.team_size();
                if(blocks_count == 1 && tid == 0) {
                    blocks[0] = dirty.queue[2];
                    pending[0] = 0;
                }
                if(tid == 0) {
                    scr(64) = 0;
                    scr(65) = 0;
                    scr(66) = 0;
                }
                team.team_barrier();
                const int block = blocks[k];
                const bool active_blk = !((k && block == blocks[k - 1]) || block < 0 || block >= local_blocks || !dirty.blk[block]);
                if(!active_blk) {
                    if(tid == 0) {block_counts[k] = 0;}
                    return;
                }
                const int blk_base = k << WAKEUP_DIRTY_BLOCK_SHIFT;
                for(int base_lane = 0; base_lane < WAKEUP_DIRTY_BLOCK_SIZE; base_lane += tsz) {
                    const int chunk_tag = base_lane + 1;
                    scr(tid) = -1;
                    const int off = base_lane + tid;
                    if(off < WAKEUP_DIRTY_BLOCK_SIZE) {
                        const int i = (block << WAKEUP_DIRTY_BLOCK_SHIFT) + off;
                        if(i < nlocal && dirty.dirty[i]) {
                            if(!p[i].wakeup) {
                                dirty.dirty[i] = 0;
                            } else {
                                int mv = -1;
                                if(step_wake_one(i, p, cell, summary, bins, max_next_bin, floor_bin, offset, now,
                                                 active, tables, eos, targets, dirty, mv, x, y, z, len)) {
                                    Kokkos::atomic_store(&scr(64), 1);
                                }
                                if(mv >= 0) {
                                    scr(tid) = mv;
                                    Kokkos::atomic_store(&scr(65), chunk_tag);
                                }
                            }
                        }
                    }
                    team.team_barrier();
                    if(scr(65) == chunk_tag) {
                        if(tid == 0) {
                            int out_c = scr(66);
                            for(int t = 0; t < tsz; ++t) {
                                if(scr(t) >= 0) {
                                    moved[blk_base + out_c] = scr(t);
                                    ++out_c;
                                }
                            }
                            scr(66) = out_c;
                        }
                        team.team_barrier();
                    }
                }
                if(tid == 0) {
                    if(scr(64)) {pending[k] = 1;}
                    block_counts[k] = scr(66);
                }
            };
            const size_t commit_shmem = WakeScratch::shmem_size(kCommitScratchInts);
            WakeTeamPolicy probe_commit(wake_exec, blocks_count, Kokkos::AUTO);
            probe_commit.set_scratch_size(0, Kokkos::PerTeam(commit_shmem));
            const int max_commit_ts = probe_commit.team_size_max(commit_fn, Kokkos::ParallelForTag());
            const int commit_ts = std::max(1, std::min(kMaxWakeTeam, max_commit_ts > 0 ? max_commit_ts : 1));
            WakeTeamPolicy commit_pol(wake_exec, blocks_count, commit_ts);
            commit_pol.set_scratch_size(0, Kokkos::PerTeam(commit_shmem));
            Kokkos::parallel_for("step_wake_commit_small", commit_pol, commit_fn);

            constexpr int kFinScratchInts = 33; /* [0..32]=prefix offsets */
            auto finalize_fn = KOKKOS_LAMBDA(const WakeTeamMember &team) {
                WakeScratch s_off(team.team_scratch(0), kFinScratchInts);
                const int tid = team.team_rank();
                const int tsz = team.team_size();
                if(tid == 0) {
                    int req_sum = 0;
                    int out_off = 0;
                    for(int k = 0; k < blocks_count; ++k) {
                        const int block = blocks[k];
                        const bool unique = block >= 0 && block < capacity_blocks && !(k && block == blocks[k - 1]);
                        if(unique) {
                            if(pending[k]) {
                                dirty.queue[2 + req_sum] = block;
                                ++req_sum;
                            } else {
                                dirty.blk[block] = 0;
                            }
                        }
                        s_off(k) = out_off;
                        out_off += block_counts[k];
                    }
                    dirty.queue[0] = req_sum;
                    s_off(blocks_count) = out_off;
                    summary->moved_count = out_off;
                }
                team.team_barrier();
                for(int k = 0; k < blocks_count; ++k) {
                    const int dst_base = s_off(k);
                    const int cnt = s_off(k + 1) - dst_base;
                    if(cnt <= 0) {continue;}
                    const int src_base = k << WAKEUP_DIRTY_BLOCK_SHIFT;
                    for(int j = tid; j < cnt; j += tsz) {
                        output[dst_base + j] = moved[src_base + j];
                    }
                }
                Kokkos::memory_fence();
                team.team_barrier();
                if(admit_append && tid == 0) {
                    summary->appended_pages = append_woken_bins(bins, free_pages, available_pages,
                                                               *summary, output, p, nlocal);
                }
            };
            const size_t fin_shmem = WakeScratch::shmem_size(kFinScratchInts);
            WakeTeamPolicy probe_fin(wake_exec, 1, Kokkos::AUTO);
            probe_fin.set_scratch_size(0, Kokkos::PerTeam(fin_shmem));
            const int max_fin_ts = probe_fin.team_size_max(finalize_fn, Kokkos::ParallelForTag());
            const int fin_ts = std::max(1, std::min(kMaxWakeTeam, max_fin_ts > 0 ? max_fin_ts : 1));
            WakeTeamPolicy fin_pol(wake_exec, 1, fin_ts);
            fin_pol.set_scratch_size(0, Kokkos::PerTeam(fin_shmem));
            Kokkos::parallel_for("step_wake_finalize_small", fin_pol, finalize_fn);
        } else {
#ifdef KOKKOS_ENABLE_HIP
            using WakePolicy = Kokkos::RangePolicy<Kokkos::LaunchBounds<64, 1>>;
#else
            using WakePolicy = Kokkos::RangePolicy<>;
#endif
            if(!mid_wake_sort) {
                Kokkos::parallel_for("step_wake_clear_pending", Kokkos::RangePolicy<>(wake_exec, 0, blocks_count), KOKKOS_LAMBDA(int k) {pending[k] = 0;});
            }
            Kokkos::parallel_for("step_wake_commit", WakePolicy(0, lanes), KOKKOS_LAMBDA(int lane) {
                const int k = lane >> WAKEUP_DIRTY_BLOCK_SHIFT;
                const int block = blocks[k];
                moved[lane] = -1;
                if((k && block == blocks[k - 1]) || block < 0 || block >= local_blocks || !dirty.blk[block]) {return;}
                const int i = (block << WAKEUP_DIRTY_BLOCK_SHIFT) + (lane & (WAKEUP_DIRTY_BLOCK_SIZE - 1));
                if(i >= nlocal || !dirty.dirty[i]) {return;}
                if(!p[i].wakeup) {dirty.dirty[i] = 0; return;}
                if(step_wake_one(i, p, cell, summary, bins, max_next_bin, floor_bin, offset, now,
                                 active, tables, eos, targets, dirty, moved[lane], x, y, z, len)) {
                    Kokkos::atomic_fetch_or(&pending[k], 1);
                }
            });
            Kokkos::parallel_scan("step_wake_requeue", blocks_count, KOKKOS_LAMBDA(int k, int &sum, bool final) {
                const int block = blocks[k];
                const bool unique = block >= 0 && block < capacity_blocks && !(k && block == blocks[k - 1]);
                if(unique) {
                    if(pending[k]) {
                        if(final) {dirty.queue[2 + sum] = block;}
                        ++sum;
                    } else if(final) {dirty.blk[block] = 0;}
                }
                if(final && k == blocks_count - 1) {dirty.queue[0] = sum;}
            });
            Kokkos::parallel_scan("step_wake_output", lanes, KOKKOS_LAMBDA(int k, int &sum, bool final) {
                if(moved[k] >= 0) {
                    if(final) {output[sum] = moved[k];}
                    ++sum;
                }
                if(final && k == lanes - 1) {summary->moved_count = sum;}
            });
            if(admit_append) {
                Kokkos::parallel_for("step_wake_append", 1, KOKKOS_LAMBDA(int) {
                    summary->appended_pages = append_woken_bins(bins, free_pages, available_pages,
                                                               *summary, output, p, nlocal);
                });
            }
        }
        shadow_enqueued = host_walk_shadow_enqueue_device_indices(output, shadow_bound, &summary->moved_count);
        Kokkos::deep_copy(wake_exec,
            Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                reinterpret_cast<char *>(wake_summary_pin), sizeof(DeviceWakeSummary)),
            Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                reinterpret_cast<const char *>(wake_summary_dev), sizeof(DeviceWakeSummary)));
        OTH_CONTROL_SITE(WakeCommitFence);
        Kokkos::DefaultExecutionSpace().fence("step_wake_commit");
        if(gizmo_gpu_check_last_error("step_wake_commit", blocks_count)) {
            invalidate_wake_membership();
            gizmo_request_controlled_stop(7726, "device wakeup phase failed", __FILE__, __LINE__, __FUNCTION__);
            device_end(phase);
            return true;
        }
    } catch(...) {
        try {Kokkos::fence("step_wake_commit_failure");}
        catch(...) {gizmo_fatal_fast_exit(7726, "could not drain device wakeup phase");}
        device_end(phase);
        invalidate_wake_membership();
        gizmo_request_controlled_stop(7726, "device wakeup phase failed", __FILE__, __LINE__, __FUNCTION__);
        return true;
    }
    device_end(phase);
    summary = wake_summary_pin;
    int moved_count = 0;
    for(int b = 0; b < TIMEBINS; ++b) {moved_count += summary->incoming[b];}
    bool receipt_valid = summary->appended_pages != wake_append_invalid && summary->moved_count == moved_count;
    char wake_stop_msg[256] = "device wakeup membership receipt disagrees with moved rows";
    if(receipt_valid && moved_count && !host_bins && summary->appended_pages < 0) {
        /* Mirror append_woken_bins's live-count guard before compaction so a corrupted
         * count never passes negative survivors into timebin_pack_wake_survivors. */
        for(int b = 0; b < TIMEBINS; ++b) {
            const int lv = summary->bins.count[b] - summary->incoming[b];
            if(lv < 0 || lv > bin_sizes[b]) {
                receipt_valid = false;
                snprintf(wake_stop_msg, sizeof(wake_stop_msg),
                         "device wakeup compaction live count invalid (bin=%d live=%d size=%d count=%d inc=%d moved=%d)",
                         b, lv, bin_sizes[b], summary->bins.count[b], summary->incoming[b], moved_count);
                break;
            }
        }
    }
    if(!receipt_valid) {
        // Particle writes completed. Advertise no usable membership and trigger controlled
        // stop 7726 below without publishing invalid host bin totals.
        if(summary->appended_pages == wake_append_invalid || summary->moved_count != moved_count) {
            snprintf(wake_stop_msg, sizeof(wake_stop_msg),
                     "device wakeup membership receipt invalid (summary_moved=%d sum_incoming=%d appended_pages=%d)",
                     summary->moved_count, moved_count, summary->appended_pages);
        }
        invalidate_wake_membership();
        gizmo_note_device_geometry_write();
    } else if(moved_count) {
        if(host_bins) {
            if(!gizmo_gpu_copy_from_device_staged(woken_host_ids.data(), output, size_t(moved_count) * sizeof(int))) {
                gizmo_fatal_fast_exit(7726, "could not recover moved wakeup IDs for host time-bin links");
            }
            step_finish_wake_host_links(woken_host_ids.data(), moved_count);
        } else {
            if(summary->appended_pages >= 0) {
                bin_free_count -= summary->appended_pages;
                for(int b = 0; b < TIMEBINS; ++b) {bin_sizes[b] += summary->incoming[b];}
            } else {
                try {
                    // Compact only bins in which deleted entries outnumber the
                    // survivors. Their earlier deletions pay for this pass, and
                    // collection always examines at most twice the live population.
                    int compact[TIMEBINS]{}, live[TIMEBINS]{}, size[TIMEBINS]{};
                    for(int b = 0; b < TIMEBINS; ++b) {
                        live[b] = summary->bins.count[b] - summary->incoming[b];
                        compact[b] = bin_sizes[b] > 2LL * live[b];
                        size[b] = compact[b] ? live[b] : bin_sizes[b];
                    }
                    const auto ranges = bin_ranges(bin_sizes, compact);
                    const auto packed = bin_ranges(live, compact);
                    const int survivors = packed.offset[TIMEBINS];
                    if(survivors && !bin_rebuild_ids.reserve(survivors, "timebin_wake_compaction")) {
                        gizmo_fatal_fast_exit(7726, "could not reserve wakeup bin compaction");
                    }
                    gather_bin_members(ranges, survivors, bin_rebuild_ids.ids);
                    int final_size[TIMEBINS]{};
                    for(int b = 0; b < TIMEBINS; ++b) {final_size[b] = size[b] + summary->incoming[b];}
                    resize_bin_pages(final_size);
                    if(survivors) {
                        const int *ids = bin_rebuild_ids.ids;
                        Kokkos::parallel_for("timebin_pack_wake_survivors", survivors, KOKKOS_LAMBDA(int row) {
                            const int b = packed.bin(row);
                            bins.put(b, row - packed.offset[b], ids[row]);
                        });
                    }
                    scatter_bin_members(output, moved_count, size);
                    /* All membership/bin_free_pages/bin_rebuild_ids operations run on DefaultExecutionSpace
                     * and gizmo_gpu_free_device fences before releasing grown buffers; keep stream-ordered
                     * and check only synchronous launch failure here. */
                    if(gizmo_gpu_check_launch_error("step_wake_membership", moved_count)) {
                        gizmo_fatal_fast_exit(7726, "device wakeup membership launch failed");
                    }
                } catch(...) {
                    gizmo_fatal_fast_exit(7726, "device wakeup membership failed");
                }
            }
            bin_links_dirty = true;
        }
        candidate_layout = {};
        gizmo_note_device_geometry_write();
        /* A wakeup may both drift and kick the particle before it moves bins. */
        if(shadow_enqueued && moved_count <= shadow_bound) {
            host_walk_shadow_finish_enqueued(moved_count);
        } else {
            host_walk_shadow_update_device_indices(output, moved_count);
        }
    }
    if(receipt_valid) {summary->bins.store_totals();}
    wake_count = *moved_out = receipt_valid ? moved_count : 0;
    if(summary->outside) {DomainExtentOutgrownLocal = 1;}
    if(summary->bad_timestep) {
        gizmo_request_controlled_stop(889, "wakeup timestep below MinSizeTimestep", __FILE__, __LINE__, __FUNCTION__);
    }
    if(!receipt_valid) {
        gizmo_request_controlled_stop(7726, wake_stop_msg,
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    return true;
#endif
}

bool step_discrete_particle_storage()
{
    return !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent()
        && gizmo_particle_storage_device_reads_in_place();
}

void gpu_finish_first_halfstep_kick(bool drained)
{
    if(!pending_first_kick_count) {return;}
    // The SIDX motion reduction may have completed the kick even when the
    // tree bounds path is a no-op. An event tests completion without waiting.
    if(!drained && first_kick_event_recorded) {
        const int q = gizmo_gpu_stream_event_query(first_kick_event);
        if(q < 0) {
            gizmo_request_controlled_stop(90001025, "gpu_kick_first_half: async event query failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        drained = (q == 1);
    }
    first_kick_event_recorded = false;
    if(!drained) {
        OTH_CONTROL_SITE(KickHandoffFence);
        Kokkos::DefaultExecutionSpace().fence("gpu_first_kick_handoff");
    }
    gizmo_gpu_check_last_error("gpu_kick_first_half", pending_first_kick_count, 0);
    pending_first_kick_count = 0;
}

void gpu_finish_second_halfstep_kick(bool drained)
{
    if(!pending_second_kick_count) {return;}
    if(!drained && second_kick_event_recorded) {
        const int q = gizmo_gpu_stream_event_query(second_kick_event);
        if(q < 0) {
            gizmo_request_controlled_stop(90001025, "gpu_kick_second_half: async event query failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        drained = (q == 1);
    }
    second_kick_event_recorded = false;
    if(!drained) {
        OTH_CONTROL_SITE(KickHandoffFence);
        Kokkos::DefaultExecutionSpace().fence("gpu_second_kick_handoff");
    }
    gizmo_gpu_check_last_error("gpu_kick_second_half", pending_second_kick_count, 0);
    const uint64_t hf_seq = pending_second_kick_hf_seq;
    pending_second_kick_count = 0;
    pending_second_kick_hf_seq = 0;
    if(hf_seq != 0ULL) {hydro_force_finish_final_async(hf_seq);}
}

bool gpu_second_halfstep_kick_try_finish_if_ready(void)
{
    if(!pending_second_kick_count) {return true;}
    if(!second_kick_event_recorded) {return false;}
    const int q = gizmo_gpu_stream_event_query(second_kick_event);
    if(q < 0) {
        second_kick_event_recorded = false;
        gizmo_request_controlled_stop(90001025, "gpu_kick_second_half: async event query failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return false;
    }
    if(q != 1) {return false;}
    second_kick_event_recorded = false;
    gizmo_gpu_check_last_error("gpu_kick_second_half", pending_second_kick_count, 0);
    const uint64_t hf_seq = pending_second_kick_hf_seq;
    pending_second_kick_count = 0;
    pending_second_kick_hf_seq = 0;
    if(hf_seq != 0ULL) {hydro_force_finish_final_async(hf_seq);}
    return true;
}

int gpu_kicks_run(bool all_particles, int mode, bool defer_completion)
{
    gpu_finish_second_halfstep_kick();
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) || defined(CBE_INTEGRATOR_RAD_OWN_MESH)
    /* Gas-mesh and packet CBE kicks invoke host-side moment bridges. */
    (void)all_particles; (void)mode; (void)defer_completion;
    return 0;
#else
    StepActiveDeviceView active;
    const bool have_device_active = !all_particles && step_borrow_active_device(active);
    if(!all_particles && !have_device_active) {step_materialize_active();}
    const int n_active = all_particles ? NumPart : have_device_active ? active.count : int(ActiveParticleList.size());
    if(n_active == 0) {
        if(mode != 0) {hydro_force_finish_final_async();}
        return 1;
    }
    const bool discrete_active = have_device_active && step_discrete_particle_storage();
    if(!all_particles && !discrete_active && n_active < 256) {return 0;}
    if(gizmo_particle_storage_is_host_resident()) {return 0;}
    if(gizmo_gpu_memory_is_host_coherent() && !gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, n_active)) {return 0;}
    if(gizmo_gpu_default_space_is_host()) {return 0;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return 0;}
    if(!Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible) {return 0;}

    GIZMO_GPU_ENSURE_ALL_FRESH();

    struct EosTableView eos_tables = eos_tables_view();
    /* Note: drift_kick_table_mirror_refresh() updates 4 fixed slots with idempotent
     * cosmology table values; keep it idempotent while deferred kicks read the table. */
    struct DriftKickTableView tables;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables) != 0) {return 0;}

    KickTimeBinActiveCopy ktb = {};
    for(int b = 0; b < TIMEBINS; b++) {ktb.active[b] = TimeBinActive[b];}

    const Kokkos::DefaultExecutionSpace exec;
    const int *kidx = NULL;
    if(!all_particles) {
        kidx = have_device_active ? active.ids : step_active_device_ids();
        if(!kidx) {return 0;}
    }

    const uint64_t kick_hf_seq = (mode != 0) ? hydro_force_final_pending_seq() : 0ULL;
    using namespace particle_arena;
    auto phase = device_begin(fields(FG_TIMEBIN) | fields(FG_GRAD) | fields(FG_HYDRO_ACCUM),
                              fields(FG_GEOM) | fields(FG_HYDRO_PRIM) | fields(FG_THERM_COOL) | fields(FG_RT),
                              "step_kick");
    auto *kp = phase.p;
    auto *kc = phase.cell;
    const int kmode = mode;
    const bool kregular_closing = (mode != 0);
    int shadow_n = 0;
    HostWalkShadowParticle *shadow_d = nullptr;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(GENERAL_RELATIVITY) || defined(DM_FUZZY) || BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE || defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
    if constexpr (Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible) {
        shadow_d = host_walk_shadow_writable_ptr(&shadow_n);
    }
#endif
    (void) shadow_n;

    Kokkos::parallel_for(
        (kmode == 0) ? "gpu_kick_first_half" : "gpu_kick_second_half",
        Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(int k) {
            const int i = kidx ? kidx[k] : k;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(HYDRO_EXPLICIT_SWEPT_VOLUME)
            if(!(ktb.active[kp[i].TimeBin] || kp[i].Type == 0)) {return;}
#endif
            if(kp[i].Mass <= 0) {return;}
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(GENERAL_RELATIVITY) || defined(DM_FUZZY) || BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
            const double old_mass = kp[i].Mass;
#if defined(DM_FUZZY) || BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
            const bool track_pos = ktb.active[kp[i].TimeBin] != 0;
            const double old_p0 = track_pos ? kp[i].Pos[0] : 0.0;
            const double old_p1 = track_pos ? kp[i].Pos[1] : 0.0;
            const double old_p2 = track_pos ? kp[i].Pos[2] : 0.0;
#endif
#endif
            const integertime ti_step = kp[i].integertime_step();
            const integertime tstart = (kmode == 0) ? kp[i].Ti_begstep : (kp[i].Ti_begstep + ti_step / 2);
            const integertime tend   = (kmode == 0) ? (kp[i].Ti_begstep + ti_step / 2) : (kp[i].Ti_begstep + ti_step);
            do_the_kick_impl(i, tstart, tend, kp[i].Ti_current, kmode, kp, kc, ktb.active, &tables, &eos_tables, kregular_closing);
            if(kmode != 0) {
                set_predicted_quantities_for_extra_physics_impl(i, kp, kc, &eos_tables);
            }
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
            if(shadow_d && i < shadow_n) {
                for(int k = 0; k < 3; ++k) {shadow_d[i].Vel[k] = kp[i].Vel[k];}
            }
#endif
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(GENERAL_RELATIVITY) || defined(DM_FUZZY) || BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
            if(shadow_d && i < shadow_n) {
                const bool mass_changed = (kp[i].Mass != old_mass);
#if defined(DM_FUZZY) || BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
                const bool pos_changed = track_pos && (kp[i].Pos[0] != old_p0 || kp[i].Pos[1] != old_p1 || kp[i].Pos[2] != old_p2);
#else
                const bool pos_changed = false;
#endif
                if(mass_changed || pos_changed) {
                    shadow_d[i].Mass = kp[i].Mass;
                    if(pos_changed) {
                        shadow_d[i].Pos[0] = kp[i].Pos[0];
                        shadow_d[i].Pos[1] = kp[i].Pos[1];
                        shadow_d[i].Pos[2] = kp[i].Pos[2];
                    }
                    if(kp[i].Mass != kp[i].GravitatingMass()) {shadow_d[i].Flags |= HOST_WALK_SHADOW_FLAG_GRAV_FALLBACK;}
                }
            }
#endif
        });
    device_end(phase);
    if(defer_completion && kmode == 0 && discrete_active) {
#ifndef USE_TIMESTEP_DILATION_FOR_ZOOMS
        if(!first_kick_event) {first_kick_event = gizmo_gpu_stream_event_create();}
        first_kick_event_recorded = first_kick_event && gizmo_gpu_stream_event_record(first_kick_event) == 0;
#endif
        pending_first_kick_count = n_active;
        return 1;
    }
    if(defer_completion && kmode == 1 && discrete_active && shadow_d == nullptr) {
        if(!second_kick_event) {second_kick_event = gizmo_gpu_stream_event_create();}
        second_kick_event_recorded = second_kick_event && gizmo_gpu_stream_event_record(second_kick_event) == 0;
        pending_second_kick_count = n_active;
        pending_second_kick_hf_seq = kick_hf_seq;
        return 1;
    }
    OTH_CONTROL_SITE(KickFence);
    exec.fence("gpu_kicks_done");
    gizmo_gpu_check_last_error((kmode == 0) ? "gpu_kick_first_half" : "gpu_kick_second_half", n_active, 0);
    if(kick_hf_seq != 0ULL) {hydro_force_finish_final_async(kick_hf_seq);}
    return 1;
#endif
}

#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
bool step_consume_distributed_imf_update()
{
    if(gizmo_controlled_stop_local_reason() || gizmo_controlled_stop_code()) {return true;}
#ifdef GIZMO_DISTRIBUTED_IMF_WITH_NATIVE_DRIFT
    const auto receipt = distributed_imf_receipt;
    distributed_imf_receipt = {};
    if(receipt.step >= 0) {
        if(receipt.step != All.NumCurrentTiStep || receipt.time != All.Ti_Current
           || receipt.layout.generation != particle_arena::layout_stamp().generation) {
            gizmo_fatal_hard_exit_reviewed(7726, "completed distributed IMF used after a phase change",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        return true;
    }
#endif
    return false;
}
#endif

#ifdef PMGRID
int gpu_pm_kick_run(int n_part, double dt_gravkick, int mode)
{
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) || defined(CBE_INTEGRATOR_RAD_OWN_MESH) || defined(STELLAR_DILATION_LOCAL_FRAME)
    (void)n_part; (void)dt_gravkick; (void)mode;
    return 0;
#else
    if(gizmo_particle_storage_is_host_resident()) {return 0;}
    if(!gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, n_part)) {return 0;}
    if(gizmo_gpu_default_space_is_host()) {return 0;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return 0;}
    if(!Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible) {return 0;}

    using namespace particle_arena;
    auto phase = device_begin(fields(FG_TIMEBIN), fields(FG_GEOM), "gpu_pm_kick");
    auto *kp = phase.p;
    auto *kc = phase.cell;
    KickTimeBinActiveCopy ktb = {};
    for(int b = 0; b < TIMEBINS; b++) {ktb.active[b] = TimeBinActive[b];}
    (void)kc; (void)ktb;
    const double kdt = dt_gravkick;
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
    int shadow_n = 0;
    HostWalkShadowParticle *shadow_d = host_walk_shadow_writable_ptr(&shadow_n);
#endif
    const int kmode = mode;
    (void)kmode;
    Kokkos::parallel_for(
        "gpu_pm_kick",
        Kokkos::RangePolicy<int>(0, n_part),
        KOKKOS_LAMBDA(int i) {
            if(kp[i].Mass > 0) {
                const Vec3<double> dvel = kp[i].GravPM * kdt;
                kp[i].Vel += dvel;
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
                if(shadow_d && i < shadow_n) {
                    for(int k = 0; k < 3; ++k) {shadow_d[i].Vel[k] = kp[i].Vel[k];}
                }
#endif
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
                if((kp[i].Type == 0) && ((kmode == 0) || !ktb.active[kp[i].TimeBin])) {kc[i].ParticleVel += dvel;}
#endif
                kp[i].dp += dvel * kp[i].Mass;
            }
        });
    device_end(phase);
    Kokkos::fence("gpu_pm_kick_done");
    gizmo_gpu_check_last_error("gpu_pm_kick", n_part, 0);
    return 1;
#endif
}
#else
int gpu_pm_kick_run(int n_part, double dt_gravkick, int mode)
{
    (void)n_part; (void)dt_gravkick; (void)mode;
    return 0;
}
#endif

/* =========================================================================
 * gizmo_gpu_sfr_filter_active — GPU fast-filter for star_formation_parent_routine().
 *
 * When P[]/CellP[] live in device HBM, evaluates the exact early-exit density
 * thresholds of evaluate_sf_particle() on the GPU, clears CellP[idx].Sfr = 0
 * for every active gas cell with Mass > 0, and stably compacts ONLY the tiny
 * subset of cells that can pass the threshold (or require DelayTimeCoolingSNe
 * decay under GALSF_FB_TURNOFF_COOLING) into *candidates_out (caller frees
 * with free()). Preserves 100% bitwise parity across all GALSF_* configs while
 * eliminating ~99% of host Infinity Fabric reads.
 *
 * Excluded under GALSF_SUBGRID_WINDS because non-comoving runs call
 * assign_wind_kick_from_sf_routine() even when flag == 1.
 * ========================================================================= */
int gizmo_gpu_sfr_filter_active(const int *active_list, int n_active, int **candidates_out, int *n_candidates_out)
{
    if(candidates_out) {*candidates_out = NULL;}
    if(n_candidates_out) {*n_candidates_out = 0;}
#if defined(GALSF) && !defined(GALSF_SUBGRID_WINDS)
    StepActiveDeviceView sfr_filt_active;
    const bool borrowed_sfr_filt = step_discrete_particle_storage()
        && step_borrow_active_device(sfr_filt_active) && sfr_filt_active.count == n_active
        && (active_list == NULL || active_list == ActiveParticleList.data());
    if((!borrowed_sfr_filt && !active_list) || n_active <= 0 || !candidates_out || !n_candidates_out || !P || !CellP) {return 0;}
    if(gizmo_gpu_default_space_is_host() || gizmo_particle_storage_is_host_resident() ||
       !gizmo_particle_storage_device_reads_in_place()) {return 0;}
    const bool allow_discrete_sfr = step_discrete_particle_storage()
        && n_active >= 256
        && All.GPUParticleLoopOffloadMinCount != INT_MAX;
    if(!allow_discrete_sfr &&
       !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long)n_active)) {return 0;}

    static const int SFR_FILT_RETAIN_CAP = 2 * 1024 * 1024;
    int transient = 0;
    int *d_in = NULL;
    int *d_out = NULL;
    unsigned char *d_flags = NULL;
    int *d_count = NULL;
    if(n_active <= SFR_FILT_RETAIN_CAP) {
        if(n_active > g_sfr_filt_cap || !g_sfr_filt_in_dev || !g_sfr_filt_out_dev || !g_sfr_filt_flags_dev || !g_sfr_filt_cnt_dev) {
            gpu_sfr_filter_release_();
            const int grow = (n_active + (n_active >> 3) <= SFR_FILT_RETAIN_CAP)
                ? (n_active + (n_active >> 3)) : SFR_FILT_RETAIN_CAP;
            g_sfr_filt_in_dev    = (int *) gizmo_gpu_alloc_device((size_t) grow * sizeof(int), "sfr_filt_in");
            g_sfr_filt_out_dev   = g_sfr_filt_in_dev ? (int *) gizmo_gpu_alloc_device((size_t) grow * sizeof(int), "sfr_filt_out") : NULL;
            g_sfr_filt_flags_dev = g_sfr_filt_out_dev ? (unsigned char *) gizmo_gpu_alloc_device((size_t) grow * sizeof(unsigned char), "sfr_filt_flags") : NULL;
            g_sfr_filt_cnt_dev   = g_sfr_filt_flags_dev ? (int *) gizmo_gpu_alloc_device(sizeof(int), "sfr_filt_cnt") : NULL;
            if(!g_sfr_filt_cnt_dev) {
                gpu_sfr_filter_release_();
                return 0;
            }
            g_sfr_filt_cap = grow;
        }
        d_in = g_sfr_filt_in_dev;
        d_out = g_sfr_filt_out_dev;
        d_flags = g_sfr_filt_flags_dev;
        d_count = g_sfr_filt_cnt_dev;
    } else {
        transient = 1;
        d_in = (int *) gizmo_gpu_alloc_device((size_t) n_active * sizeof(int), "sfr_filt_in");
        d_out = d_in ? (int *) gizmo_gpu_alloc_device((size_t) n_active * sizeof(int), "sfr_filt_out") : NULL;
        d_flags = d_out ? (unsigned char *) gizmo_gpu_alloc_device((size_t) n_active * sizeof(unsigned char), "sfr_filt_flags") : NULL;
        d_count = d_flags ? (int *) gizmo_gpu_alloc_device(sizeof(int), "sfr_filt_cnt") : NULL;
        if(!d_count) {
            if(d_flags) {gizmo_gpu_free_device(d_flags);}
            if(d_out)   {gizmo_gpu_free_device(d_out);}
            if(d_in)    {gizmo_gpu_free_device(d_in);}
            return 0;
        }
    }

    const Kokkos::DefaultExecutionSpace exec;
    const struct particle_data *kp = P;
    struct gas_cell_data *kc = CellP;
    const double k_cf_a3inv = All.cf_a3inv;
    const double k_phys_dens_thresh = All.PhysDensThresh;
    const int k_comoving = All.ComovingIntegrationOn;
    const double k_over_dens_thresh = All.OverDensThresh;
    int *h_cands = NULL;
    int h_count = 0;
    bool ok = false;
    const int *ids = borrowed_sfr_filt ? sfr_filt_active.ids : d_in;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        if(!borrowed_sfr_filt) { Kokkos::deep_copy(exec,
                          Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_in, (size_t) n_active),
                          Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(active_list, (size_t) n_active)); }
        Kokkos::parallel_for("gpu_sfr_filter_eval", Kokkos::RangePolicy<>(exec, 0, n_active),
                             KOKKOS_LAMBDA(const int k) {
            const int idx = ids[k];
            unsigned char keep = 0;
            if((kp[idx].Type == 0) && (kp[idx].Mass > 0)) {
                if(kc[idx].Sfr != 0) {kc[idx].Sfr = 0;}
                int flag = 1;
                if(kc[idx].Density * k_cf_a3inv >= k_phys_dens_thresh) {flag = 0;}
                if(k_comoving && (kc[idx].Density < k_over_dens_thresh)) {flag = 1;}
                if(flag == 0) {keep = 1;}
#ifdef GALSF_FB_TURNOFF_COOLING
                if(kc[idx].DelayTimeCoolingSNe > 0) {keep = 1;}
#endif
#ifdef GALSF_RESOLVEDISM_SF_CRITERION
                if((kc[idx].SingleStarSFCooldown > 0) || kc[idx].SingleStarSpawnBlock) {keep = 1;} /* the cool-down clock and spawn block advance at every density */
#endif
            }
            d_flags[k] = keep;
        });
        Kokkos::parallel_scan("gpu_sfr_filter_compact", Kokkos::RangePolicy<>(exec, 0, n_active),
                              KOKKOS_LAMBDA(const int k, int &before, const bool final_pass) {
            const int f = (int) d_flags[k];
            if(final_pass) {
                if(f) {d_out[before] = ids[k];}
                if(k == n_active - 1) {d_count[0] = before + f;}
            }
            before += f;
        });
        Kokkos::deep_copy(exec,
                          Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&h_count),
                          Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_count));
        exec.fence("gpu_sfr_filter_count");
        if(h_count >= 0 && h_count <= n_active) {
            if(h_count > 0) {
                h_cands = (int *) malloc((size_t) h_count * sizeof(int));
                if(h_cands) {
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_cands, (size_t) h_count),
                                      Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_out, (size_t) h_count));
                    exec.fence("gpu_sfr_filter_d2h");
                    if(!gizmo_gpu_check_last_error("gpu_sfr_filter", n_active, 0)) {
                        ok = true;
                    }
                }
            } else if(!gizmo_gpu_check_last_error("gpu_sfr_filter", n_active, 0)) {
                ok = true;
            }
        }
    } catch(const std::exception &) {
        try { exec.fence("gpu_sfr_filter_err"); }
        catch(const std::exception &) {}
        ok = false;
    }

    if(transient) {
        gizmo_gpu_free_device(d_count);
        gizmo_gpu_free_device(d_flags);
        gizmo_gpu_free_device(d_out);
        gizmo_gpu_free_device(d_in);
    }

    if(!ok) {
        free(h_cands);
        return 0;
    }
    *candidates_out = h_cands;
    *n_candidates_out = h_count;
    return 1;
#else
    (void)active_list; (void)n_active;
    return 0;
#endif
}

int gizmo_gpu_sfr_evaluate_active(const int *active_list, int n_active, unsigned int bits,
                                  double *sum_sm_out, double *tb_sfr_out,
                                  struct GpuSfrFormCand **cands_out, int *n_cands_out)
{
    if(sum_sm_out)  {*sum_sm_out = 0.0;}
    if(cands_out)   {*cands_out  = NULL;}
    if(n_cands_out) {*n_cands_out = 0;}
#if defined(GIZMO_GPU_SFR_EVAL_SUPPORTED)
    StepActiveDeviceView sfr_eval_active;
    const bool borrowed_sfr_eval = step_discrete_particle_storage()
        && step_borrow_active_device(sfr_eval_active) && sfr_eval_active.count == n_active
        && (active_list == NULL || active_list == ActiveParticleList.data());
    if((!borrowed_sfr_eval && !active_list) || n_active <= 0 || !sum_sm_out || !tb_sfr_out || !cands_out || !n_cands_out || !P || !CellP) {return 0;}
    if(gizmo_gpu_default_space_is_host()) {return 0;}
    if(gizmo_gpu_memory_is_host_coherent()) {return 0;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return 0;}

    static const int SFR_FILT_RETAIN_CAP = 2 * 1024 * 1024;
    static const int SFR_EVAL_INIT_CAND_CAP = 4096;
    int transient = 0;
    int *d_in = NULL;
    unsigned char *d_flags = NULL;
    int *d_count = NULL;
    if(n_active <= SFR_FILT_RETAIN_CAP) {
        if(n_active > g_sfr_filt_cap || !g_sfr_filt_in_dev || !g_sfr_filt_out_dev || !g_sfr_filt_flags_dev || !g_sfr_filt_cnt_dev) {
            gpu_sfr_filter_release_();
            const int grow = (n_active + (n_active >> 3) <= SFR_FILT_RETAIN_CAP)
                ? (n_active + (n_active >> 3)) : SFR_FILT_RETAIN_CAP;
            g_sfr_filt_in_dev    = (int *) gizmo_gpu_alloc_device((size_t) grow * sizeof(int), "sfr_filt_in");
            g_sfr_filt_out_dev   = g_sfr_filt_in_dev ? (int *) gizmo_gpu_alloc_device((size_t) grow * sizeof(int), "sfr_filt_out") : NULL;
            g_sfr_filt_flags_dev = g_sfr_filt_out_dev ? (unsigned char *) gizmo_gpu_alloc_device((size_t) grow * sizeof(unsigned char), "sfr_filt_flags") : NULL;
            g_sfr_filt_cnt_dev   = g_sfr_filt_flags_dev ? (int *) gizmo_gpu_alloc_device(sizeof(int), "sfr_filt_cnt") : NULL;
            if(!g_sfr_filt_cnt_dev) {
                gpu_sfr_filter_release_();
                return 0;
            }
            g_sfr_filt_cap = grow;
        }
        d_in    = g_sfr_filt_in_dev;
        d_flags = g_sfr_filt_flags_dev;
        d_count = g_sfr_filt_cnt_dev;
    } else {
        transient = 1;
        d_in    = (int *) gizmo_gpu_alloc_device((size_t) n_active * sizeof(int), "sfr_filt_in");
        d_flags = d_in ? (unsigned char *) gizmo_gpu_alloc_device((size_t) n_active * sizeof(unsigned char), "sfr_filt_flags") : NULL;
        d_count = d_flags ? (int *) gizmo_gpu_alloc_device(sizeof(int), "sfr_filt_cnt") : NULL;
        if(!d_count) {
            if(d_flags) {gizmo_gpu_free_device(d_flags);}
            if(d_in)    {gizmo_gpu_free_device(d_in);}
            return 0;
        }
    }
    if(!g_sfr_eval_pkt_dev) {
        g_sfr_eval_pkt_dev = (GpuSfrEvalPacket *) gizmo_gpu_alloc_device(sizeof(GpuSfrEvalPacket), "sfr_eval_pkt");
    }
    if(!g_sfr_eval_pkt_pin) {
        g_sfr_eval_pkt_pin = (GpuSfrEvalPacket *) gizmo_gpu_alloc_pinned_host(sizeof(GpuSfrEvalPacket), "sfr_eval_pkt_pin");
    }
    if(!g_sfr_eval_pkt_zero_pin) {
        g_sfr_eval_pkt_zero_pin = (GpuSfrEvalPacket *) gizmo_gpu_alloc_pinned_host(sizeof(GpuSfrEvalPacket), "sfr_eval_pkt_zero_pin");
        if(g_sfr_eval_pkt_zero_pin) {memset(g_sfr_eval_pkt_zero_pin, 0, sizeof(GpuSfrEvalPacket));}
    }
    if(!g_sfr_eval_cands_dev || g_sfr_eval_cands_cap < SFR_EVAL_INIT_CAND_CAP) {
        if(g_sfr_eval_cands_dev) {gizmo_gpu_free_device(g_sfr_eval_cands_dev); g_sfr_eval_cands_dev = NULL; g_sfr_eval_cands_cap = 0;}
        g_sfr_eval_cands_dev = (struct GpuSfrFormCand *) gizmo_gpu_alloc_device((size_t) SFR_EVAL_INIT_CAND_CAP * sizeof(struct GpuSfrFormCand), "sfr_eval_cands");
        if(g_sfr_eval_cands_dev) {g_sfr_eval_cands_cap = SFR_EVAL_INIT_CAND_CAP;}
    }
    if(!g_sfr_eval_pkt_dev || !g_sfr_eval_pkt_pin || !g_sfr_eval_pkt_zero_pin || !g_sfr_eval_cands_dev) {
        if(transient) {
            gizmo_gpu_free_device(d_count);
            gizmo_gpu_free_device(d_flags);
            gizmo_gpu_free_device(d_in);
        }
        return 0;
    }

    try { GIZMO_GPU_ENSURE_ALL_FRESH(); } catch(...) {
        if(transient) {
            gizmo_gpu_free_device(d_count);
            gizmo_gpu_free_device(d_flags);
            gizmo_gpu_free_device(d_in);
        }
        return 0;
    }

    const Kokkos::DefaultExecutionSpace exec;
    struct particle_data *kp = P;
    struct gas_cell_data *kc = CellP;
    GpuSfrEvalPacket *d_pkt = g_sfr_eval_pkt_dev;
    struct GpuSfrFormCand *d_cands = g_sfr_eval_cands_dev;
    const int cand_cap = g_sfr_eval_cands_cap;
    const uint64_t ti_cur = (uint64_t) gizmo_host_all_ptr()->Ti_Current;
    static constexpr uint64_t STAR_FORMATION_RNG_SALT = gizmo_loop_rng_salt("star_formation");

    int h_count = 0;
    struct GpuSfrFormCand *h_cands = NULL;
    bool ok = false;
    bool mutated = false;
    const int *ids = borrowed_sfr_eval ? sfr_eval_active.ids : d_in;
    using DevPkt = Kokkos::View<GpuSfrEvalPacket, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using PinPkt = Kokkos::View<GpuSfrEvalPacket, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using ConstPinPkt = Kokkos::View<const GpuSfrEvalPacket, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    try {
        if(!borrowed_sfr_eval) { Kokkos::deep_copy(exec,
                          Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_in, (size_t) n_active),
                          Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(active_list, (size_t) n_active)); }
        mutated = true;
        auto eval_row = KOKKOS_LAMBDA(const int k) {
            const int idx = ids[k];
            unsigned char form = 0;
            if((kp[idx].Type == 0) && (kp[idx].Mass > 0)) {
                int flag = 1;
                if(kc[idx].Sfr != 0) {kc[idx].Sfr = 0;}
                const double dtime = get_particle_timestep_in_physical(idx, kp);
                if(kc[idx].Density * All.cf_a3inv >= All.PhysDensThresh) {flag = 0;}
                if(All.ComovingIntegrationOn && (kc[idx].Density < All.OverDensThresh)) {flag = 1;}
#ifdef GALSF_FB_TURNOFF_COOLING
                if(kc[idx].DelayTimeCoolingSNe > 0) {flag = 1; kc[idx].DelayTimeCoolingSNe -= dtime;}
#endif
                if((flag == 0) && (dtime > 0)) {
                    const double sm = get_starformation_rate_gpu_core(idx, 0, kp, kc) * dtime;
                    const double p_i = sm / kp[idx].Mass;
                    const double pfac = (p_i < 0.1) ? (p_i * (1. - 0.5 * p_i * (1. - p_i / 3.))) : (1. - exp(-p_i));
                    const double sm_added = kp[idx].Mass * pfac;
                    const int n_gen = (bits == 0) ? 0 : (int)(kp[idx].ID >> (sizeof(MyIDType) * 8 - bits));
                    const double mass_of_star = (n_gen >= GALSF_GENERATIONS - 1) ? kp[idx].Mass : (kp[idx].Mass / (GALSF_GENERATIONS - n_gen));
                    const double sfr_val = sm / dtime * UNIT_MASS_IN_SOLAR / UNIT_TIME_IN_YR;
                    kc[idx].Sfr = sfr_val;
                    if(sm_added != 0.0) {Kokkos::atomic_add(&d_pkt->stats[0], sm_added);}
                    const int tb = kp[idx].TimeBin;
                    if(sfr_val != 0.0 && tb >= 0 && tb < TIMEBINS) {Kokkos::atomic_add(&d_pkt->stats[1 + tb], sfr_val);}
                    const double prob_i = kp[idx].Mass / mass_of_star * pfac;
                    if(prob_i > 0.0) {
                        const double u = gizmo_gpu_rand_double(gizmo_rng_particle_event_key(kp[idx]),
                                                               gizmo_rng_event_counter(STAR_FORMATION_RNG_SALT, ti_cur, 0));
                        if(u < prob_i) {
                            form = 1;
                            const int pos = Kokkos::atomic_fetch_add(&d_pkt->count, 1);
                            if(pos < cand_cap) {
                                d_cands[pos].order        = k;
                                d_cands[pos].i            = idx;
                                d_cands[pos].n_gen        = n_gen;
                                d_cands[pos].mass_of_star = mass_of_star;
                            }
                        }
                    }
                }
            }
            d_flags[k] = form;
        };
        static constexpr int SFR_EVAL_SINGLE_TEAM_MAX = 1024;
        if(n_active <= SFR_EVAL_SINGLE_TEAM_MAX) {
            /* Single fused 1-team launch to avoid separate zero-fill launch overhead on
             * tiny-N active steps: zeroes stats+count, barriers, then evaluates all rows. */
            using SfrTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
            using SfrMember = SfrTeamPolicy::member_type;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
            const SfrTeamPolicy policy(exec, 1, 64);
#else
            const SfrTeamPolicy policy(exec, 1, Kokkos::AUTO);
#endif
            Kokkos::parallel_for("gpu_sfr_evaluate_active_small", policy,
                                 KOKKOS_LAMBDA(const SfrMember &team) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 1 + TIMEBINS), [&](const int q) {
                    d_pkt->stats[q] = 0.0;
                });
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    d_pkt->count = 0;
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_active), [&](const int k) {
                    eval_row(k);
                });
            });
        } else {
            Kokkos::deep_copy(exec, DevPkt(d_pkt), ConstPinPkt(g_sfr_eval_pkt_zero_pin));
            Kokkos::parallel_for("gpu_sfr_evaluate_active", Kokkos::RangePolicy<>(exec, 0, n_active),
                                 KOKKOS_LAMBDA(const int k) {
                eval_row(k);
            });
        }
        Kokkos::deep_copy(exec, PinPkt(g_sfr_eval_pkt_pin), DevPkt(d_pkt));
        exec.fence("gpu_sfr_eval_count");
        h_count = g_sfr_eval_pkt_pin->count;
        if(!gizmo_gpu_check_last_error("gpu_sfr_evaluate_active", n_active, 0)
           && h_count >= 0 && h_count <= n_active)
        {
            if(h_count == 0) {
                ok = true;
            } else {
                h_cands = (struct GpuSfrFormCand *) malloc((size_t) h_count * sizeof(struct GpuSfrFormCand));
                if(h_cands) {
                    if(h_count <= cand_cap) {
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<struct GpuSfrFormCand*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_cands, (size_t) h_count),
                                          Kokkos::View<const struct GpuSfrFormCand*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cands, (size_t) h_count));
                        exec.fence("gpu_sfr_eval_cands_d2h");
                        if(!gizmo_gpu_check_last_error("gpu_sfr_eval_cands_d2h", h_count, 0)) {ok = true;}
                    } else {
                        struct GpuSfrFormCand *d_big = (struct GpuSfrFormCand *) gizmo_gpu_alloc_device((size_t) h_count * sizeof(struct GpuSfrFormCand), "sfr_eval_cands_big");
                        if(d_big) {
                            Kokkos::deep_copy(exec,
                                              Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_count, 1),
                                              0);
                            Kokkos::parallel_for("gpu_sfr_eval_gather_overflow", Kokkos::RangePolicy<>(exec, 0, n_active),
                                                 KOKKOS_LAMBDA(const int k) {
                                if(!d_flags[k]) {return;}
                                const int idx = ids[k];
                                const int n_gen = (bits == 0) ? 0 : (int)(kp[idx].ID >> (sizeof(MyIDType) * 8 - bits));
                                const double mass_of_star = (n_gen >= GALSF_GENERATIONS - 1) ? kp[idx].Mass : (kp[idx].Mass / (GALSF_GENERATIONS - n_gen));
                                const int pos = Kokkos::atomic_fetch_add(d_count, 1);
                                if(pos < h_count) {
                                    d_big[pos].order        = k;
                                    d_big[pos].i            = idx;
                                    d_big[pos].n_gen        = n_gen;
                                    d_big[pos].mass_of_star = mass_of_star;
                                }
                            });
                            Kokkos::deep_copy(exec,
                                              Kokkos::View<struct GpuSfrFormCand*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_cands, (size_t) h_count),
                                              Kokkos::View<const struct GpuSfrFormCand*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_big, (size_t) h_count));
                            exec.fence("gpu_sfr_eval_overflow_d2h");
                            if(!gizmo_gpu_check_last_error("gpu_sfr_eval_overflow_d2h", h_count, 0)) {ok = true;}
                            gizmo_gpu_free_device(d_big);
                        }
                    }
                }
            }
        }
    } catch(const std::exception &) {
        try { exec.fence("gpu_sfr_eval_err"); }
        catch(const std::exception &) {}
        ok = false;
    }

    if(transient) {
        gizmo_gpu_free_device(d_count);
        gizmo_gpu_free_device(d_flags);
        gizmo_gpu_free_device(d_in);
    }

    if(!ok) {
        free(h_cands);
        if(mutated) {
            gizmo_request_controlled_stop(8890, "gizmo_gpu_sfr_evaluate_active: device evaluation failed after mutating cell SF state",
                                          __FILE__, __LINE__, __FUNCTION__);
            return 1; /* do not replay mutated state on host */
        }
        return 0;
    }
    *sum_sm_out = g_sfr_eval_pkt_pin->stats[0];
    for(int b = 0; b < TIMEBINS; b++) {tb_sfr_out[b] += g_sfr_eval_pkt_pin->stats[1 + b];}
    *cands_out   = h_cands;
    *n_cands_out = h_count;
    return 1;
#else
    (void)active_list; (void)n_active; (void)bits; (void)sum_sm_out; (void)tb_sfr_out;
    return 0;
#endif
}

/* =========================================================================
 * gizmo_gpu_filter_active_sinks — GPU active-sink filter for sink_start().
 *
 * When P[] lives in device HBM, evaluates the exact sink_isactive() predicate
 * on GPU and stably compacts the small subset of active sinks in exact
 * ActiveParticleList order, avoiding host-fabric sweeps over millions of P[].
 * ========================================================================= */
#ifdef SINK_PARTICLES
extern void sink_feed_release_swallow_tracker(void);

namespace {
struct GpuSinkFilterScratch {
    static constexpr int kInlineCap = 64;
    int *d_in = nullptr;
    int *d_out = nullptr;
    int *d_staged = nullptr;   /* [0]=count, [1..kInlineCap]=inline compacted indices */
    int *h_staged = nullptr;   /* pinned host mirror of d_staged */
    int cap_in = 0;
    int cap_out = 0;

    void release()
    {
        if(h_staged) {gizmo_gpu_free_pinned_host(h_staged);     h_staged = nullptr;}
        if(d_staged) {gizmo_gpu_free_device_unfenced(d_staged); d_staged = nullptr;}
        if(d_out)    {gizmo_gpu_free_device_unfenced(d_out);    d_out = nullptr;}
        if(d_in)     {gizmo_gpu_free_device_unfenced(d_in);     d_in = nullptr;}
        cap_in = 0;
        cap_out = 0;
    }

    bool reserve(int n_active, bool need_in)
    {
        if(!d_staged) {
            d_staged = (int *)gizmo_gpu_alloc_device((size_t)(kInlineCap + 1) * sizeof(int), "sink_filt_staged");
            if(!d_staged) {return false;}
        }
        if(!h_staged) {
            h_staged = (int *)gizmo_gpu_alloc_pinned_host((size_t)(kInlineCap + 1) * sizeof(int), "sink_filt_staged_h");
        }
        if(n_active > cap_out) {
            const int want = (cap_out > 0 && n_active < cap_out * 2) ? (cap_out * 2) : n_active;
            int *new_out = (int *)gizmo_gpu_alloc_device((size_t)want * sizeof(int), "sink_filt_out");
            if(!new_out) {return false;}
            if(d_out) {
                try { Kokkos::DefaultExecutionSpace().fence("sink_filt_grow"); } catch(...) {}
                gizmo_gpu_free_device_unfenced(d_out);
            }
            d_out = new_out;
            cap_out = want;
        }
        if(need_in && n_active > cap_in) {
            const int want = (cap_in > 0 && n_active < cap_in * 2) ? (cap_in * 2) : n_active;
            int *new_in = (int *)gizmo_gpu_alloc_device((size_t)want * sizeof(int), "sink_filt_in");
            if(!new_in) {return false;}
            if(d_in) {
                try { Kokkos::DefaultExecutionSpace().fence("sink_filt_in_grow"); } catch(...) {}
                gizmo_gpu_free_device_unfenced(d_in);
            }
            d_in = new_in;
            cap_in = want;
        }
        return true;
    }
};
GpuSinkFilterScratch g_sink_filter_scratch;
} // namespace
#endif

void step_release_sink_filter_scratch()
{
#ifdef SINK_PARTICLES
    g_sink_filter_scratch.release();
    sink_feed_release_swallow_tracker();
#endif
}

int gizmo_gpu_filter_active_sinks(const int *active_list, int n_active, int **sinks_out, int *n_sinks_out)
{
    if(sinks_out) {*sinks_out = NULL;}
    if(n_sinks_out) {*n_sinks_out = 0;}
#ifdef SINK_PARTICLES
    if(n_active <= 0 || !sinks_out || !n_sinks_out || !P) {return 0;}
    if(!gizmo_particle_storage_is_device_resident()) {return 0;}
    const bool allow_discrete_sink = step_discrete_particle_storage()
        && n_active >= 256
        && All.GPUParticleLoopOffloadMinCount != INT_MAX;
    if(!allow_discrete_sink
       && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_active)) {return 0;}

    StepActiveDeviceView sink_active;
    const bool borrowed_sink = step_discrete_particle_storage()
        && step_borrow_active_device(sink_active) && sink_active.count == n_active
        && (active_list == NULL || active_list == ActiveParticleList.data());
    if(!borrowed_sink && !active_list) {return 0;}

    if(!g_sink_filter_scratch.reserve(n_active, !borrowed_sink)) {return 0;}
    int *d_in = borrowed_sink ? NULL : g_sink_filter_scratch.d_in;
    int *d_out = g_sink_filter_scratch.d_out;
    int *d_staged = g_sink_filter_scratch.d_staged;
    int h_staged_fallback[GpuSinkFilterScratch::kInlineCap + 1];
    int *h_staged = g_sink_filter_scratch.h_staged ? g_sink_filter_scratch.h_staged : h_staged_fallback;
    constexpr int kInlineCap = GpuSinkFilterScratch::kInlineCap;

    const Kokkos::DefaultExecutionSpace exec;
    const struct particle_data *kp = P;
    int *h_sinks = NULL;
    int h_count = 0;
    bool ok = false;
    const int *ids = borrowed_sink ? sink_active.ids : d_in;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        if(!borrowed_sink) { Kokkos::deep_copy(exec,
                          Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_in, (size_t) n_active),
                          Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(active_list, (size_t) n_active)); }
        Kokkos::parallel_scan("gpu_sink_filter_fused", Kokkos::RangePolicy<>(exec, 0, n_active),
                              KOKKOS_LAMBDA(const int k, int &before, const bool final_pass) {
            const int i = ids[k];
            const int f = (kp[i].Type == 5 && kp[i].KernelRadius > 0 && kp[i].Mass > 0
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
                           && kp[i].do_gas_search_this_timestep
#endif
                          ) ? 1 : 0;
            if(final_pass) {
                if(f) {
                    d_out[before] = i;
                    if(before < kInlineCap) {d_staged[1 + before] = i;}
                }
                if(k == n_active - 1) {d_staged[0] = before + f;}
            }
            before += f;
        });
        Kokkos::deep_copy(exec,
                          Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_staged, (size_t)(kInlineCap + 1)),
                          Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_staged, (size_t)(kInlineCap + 1)));
        exec.fence("gpu_sink_filter_staged");
        h_count = h_staged[0];
        if(h_count >= 0 && h_count <= n_active) {
            if(h_count == 0) {
                ok = !gizmo_gpu_check_last_error("gpu_sink_filter", n_active, 0);
            } else if(h_count <= kInlineCap) {
                if(!gizmo_gpu_check_last_error("gpu_sink_filter", n_active, 0)) {
                    h_sinks = (int *) malloc((size_t) h_count * sizeof(int));
                    if(h_sinks) {
                        memcpy(h_sinks, &h_staged[1], (size_t) h_count * sizeof(int));
                        ok = true;
                    }
                }
            } else {
                h_sinks = (int *) malloc((size_t) h_count * sizeof(int));
                if(h_sinks) {
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_sinks, (size_t) h_count),
                                      Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_out, (size_t) h_count));
                    exec.fence("gpu_sink_filter_d2h");
                    ok = !gizmo_gpu_check_last_error("gpu_sink_filter", n_active, 0);
                }
            }
        }
    } catch(const std::exception &) {
        try { exec.fence("gpu_sink_filter_err"); }
        catch(const std::exception &) {}
        ok = false;
    }

    if(!ok) {
        free(h_sinks);
        return 0;
    }
    *sinks_out = h_sinks;
    *n_sinks_out = h_count;
    return 1;
#else
    (void)active_list; (void)n_active;
    return 0;
#endif
}

#if defined(SINK_PARTICLES) && defined(SINK_WIND_SPAWN)
int gizmo_gpu_filter_spawn_candidates(const int *active_list, int n_active, int **cands_out, int *n_cands_out)
{
    if(cands_out) {*cands_out = NULL;} if(n_cands_out) {*n_cands_out = 0;}
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4)
    (void)active_list; (void)n_active; return 0;
#else
    if(n_active <= 0 || !cands_out || !n_cands_out || !P) {return 0;}
#ifndef GALSF_FB_MECHANICAL_SNE_SPAWN
    {
        long long active_sinks_est = 0;
        for(int b = 0; b < TIMEBINS; ++b) {
            if(TimeBinActive[b]) {active_sinks_est += TimeBinCountSink[b];}
        }
        if(active_sinks_est == 0 && !gizmo_controlled_stop_local_reason()) {
            *cands_out = NULL;
            *n_cands_out = 0;
            return 1;
        }
    }
#endif
    const bool allow_discrete_spawn = step_discrete_particle_storage()
        && n_active >= 256
        && All.GPUParticleLoopOffloadMinCount != INT_MAX;
    if(!gizmo_particle_storage_is_device_resident() ||
       (!allow_discrete_spawn
        && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long)n_active))) {return 0;}
    StepActiveDeviceView spawn_active;
    const bool borrowed_spawn = step_discrete_particle_storage()
        && step_borrow_active_device(spawn_active) && spawn_active.count == n_active
        && (active_list == NULL || active_list == ActiveParticleList.data());
    if(!borrowed_spawn && !active_list) {return 0;}
    if(!g_sink_filter_scratch.reserve(n_active, !borrowed_spawn)) {return 0;}
    int *d_in = borrowed_spawn ? NULL : g_sink_filter_scratch.d_in;
    int *d_out = g_sink_filter_scratch.d_out;
    int *d_staged = g_sink_filter_scratch.d_staged;
    int h_staged_fallback[GpuSinkFilterScratch::kInlineCap + 1];
    int *h_staged = g_sink_filter_scratch.h_staged ? g_sink_filter_scratch.h_staged : h_staged_fallback;
    constexpr int kInlineCap = GpuSinkFilterScratch::kInlineCap;
    const Kokkos::DefaultExecutionSpace exec; const struct particle_data *kp = P; int *h_out = NULL, h_count = 0; bool ok = false;
    const int *ids = borrowed_spawn ? spawn_active.ids : d_in;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        if(!borrowed_spawn) { Kokkos::deep_copy(exec, Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_in, n_active),
                          Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(active_list, n_active)); }
        Kokkos::parallel_scan("gpu_spawn_filter_fused", Kokkos::RangePolicy<>(exec, 0, n_active),
                              KOKKOS_LAMBDA(const int k, int &before, const bool final_pass) {
            const int i = ids[k];
            int f = (kp[i].Type == 5) ? 1 : 0;
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
            if(kp[i].Type == 4) {f = 1;}
#endif
            if(final_pass) {
                if(f) {
                    d_out[before] = i;
                    if(before < kInlineCap) {d_staged[1 + before] = i;}
                }
                if(k == n_active - 1) {d_staged[0] = before + f;}
            }
            before += f;
        });
        Kokkos::deep_copy(exec,
                          Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_staged, (size_t)(kInlineCap + 1)),
                          Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_staged, (size_t)(kInlineCap + 1)));
        exec.fence("gpu_spawn_filter_staged");
        h_count = h_staged[0];
        if(h_count >= 0 && h_count <= n_active) {
            if(h_count == 0) {
                ok = !gizmo_gpu_check_last_error("gpu_spawn_filter", n_active, 0);
            } else if(h_count <= kInlineCap) {
                if(!gizmo_gpu_check_last_error("gpu_spawn_filter", n_active, 0)) {
                    h_out = (int *)malloc((size_t)h_count * sizeof(int));
                    if(h_out) {
                        memcpy(h_out, &h_staged[1], (size_t)h_count * sizeof(int));
                        ok = true;
                    }
                }
            } else {
                h_out = (int *)malloc((size_t)h_count*sizeof(int));
                if(h_out) {
                    Kokkos::deep_copy(exec, Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_out, h_count),
                                      Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_out, h_count));
                    exec.fence("gpu_spawn_filter_d2h");
                    ok = !gizmo_gpu_check_last_error("gpu_spawn_filter", n_active, 0);
                }
            }
        }
    } catch(...) {
        try { exec.fence("gpu_spawn_filter_err"); } catch(...) {}
        ok = false;
    }
    if(!ok) {free(h_out); return 0;} *cands_out = h_out; *n_cands_out = h_count; return 1;
#endif
}
#else
int gizmo_gpu_filter_spawn_candidates(const int *active_list, int n_active, int **cands_out, int *n_cands_out)
{(void)active_list; (void)n_active; if(cands_out) {*cands_out = NULL;} if(n_cands_out) {*n_cands_out = 0;} return 0;}
#endif

#if defined(SINK_PARTICLES) && defined(SINK_WIND_SPAWN)
struct NearestGasCandidates {
    SinkWindTemplate first;
    SinkWindTemplate second;

    KOKKOS_INLINE_FUNCTION void consider(const SinkWindTemplate &candidate)
    {
        if(candidate.better_than(first)) {
            second = first;
            first = candidate;
        } else if(candidate.better_than(second)) {
            second = candidate;
        }
    }
};

struct NearestGasMinReducer {
    using reducer = NearestGasMinReducer;
    using value_type = NearestGasCandidates;
    using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace>;
    value_type *val;
    KOKKOS_INLINE_FUNCTION NearestGasMinReducer(value_type &v) : val(&v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const {
        dst.consider(src.first);
        dst.consider(src.second);
    }
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const { v = {}; }
    KOKKOS_INLINE_FUNCTION value_type &reference() const { return *val; }
    KOKKOS_INLINE_FUNCTION result_view_type view() const { return result_view_type(val); }
};
#endif

int gizmo_gpu_find_nearest_gas(double px, double py, double pz, int n_gas, MyIDType wind_template_id, int *best_j_out)
{
#if defined(SINK_PARTICLES) && defined(SINK_WIND_SPAWN)
    if(!best_j_out || n_gas <= 0 || !P || !CellP) {return 0;}
    if(!gizmo_particle_storage_is_device_resident()) {return 0;}
    // Wind spawning already requires a nearest-gas search over these same rows.
    if(!(step_discrete_particle_storage() && n_gas >= 256)
       && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_gas)) {return 0;}
    GIZMO_GPU_ENSURE_ALL_FRESH();

    const Kokkos::DefaultExecutionSpace exec;
    const struct particle_data *kp = P;
    const struct gas_cell_data *kc = CellP;
    NearestGasCandidates res;
    bool ok = false;
    try {
        Kokkos::parallel_reduce("gpu_find_nearest_gas", Kokkos::RangePolicy<>(exec, 0, n_gas),
                                KOKKOS_LAMBDA(const int j, NearestGasCandidates &best) {
            if(kp[j].Type == 0 && kp[j].Mass > 0 && kc[j].Density > 0 && kc[j].recent_refinement_flag == 0) {
                Vec3<double> separation{kp[j].Pos[0] - px, kp[j].Pos[1] - py, kp[j].Pos[2] - pz};
                nearest_xyz(separation, -1);
                const SinkWindTemplate candidate{separation.norm_sq(), j, wind_template_id != 0 && kp[j].ID == wind_template_id};
                best.consider(candidate);
            }
        }, NearestGasMinReducer(res));
        if(!gizmo_gpu_check_last_error("gpu_find_nearest_gas", n_gas, 0)) {
            ok = true;
        }
    } catch(const std::exception &) {
        try { exec.fence("gpu_find_nearest_gas_err"); }
        catch(const std::exception &) {}
        ok = false;
    }
    if(!ok) {return 0;}
    /* Match the Frontier retry bound within the winning template class.
     * A wind cell cannot displace an ambient cell by rounding its distance. */
    const double tolerance = 8 * (DBL_EPSILON * res.first.r2 + DBL_MIN);
    if(res.second.index >= 0 && res.second.is_wind == res.first.is_wind &&
       (res.second.r2 == res.first.r2 || res.second.r2 - res.first.r2 <= tolerance)) {return 0;}
    *best_j_out = res.first.index;
    return 1;
#else
    (void)px; (void)py; (void)pz; (void)n_gas; (void)wind_template_id; (void)best_j_out;
    return 0;
#endif
}

int gizmo_gpu_do_box_wrapping(long long *n_wrapped_out)
{
    if(n_wrapped_out) {*n_wrapped_out = 0;}
#if defined(BOX_PERIODIC) && !defined(BOX_SHEARING)
    if(NumPart <= 0 || !P) {return 0;}
    if(gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_is_device_resident()) {return 0;}
    if(host_walk_shadow_is_populated()) {return 0;}
    if(!gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, NumPart)) {return 0;}
    const Kokkos::DefaultExecutionSpace exec;
    struct particle_data *kp = P;
    bool ok = false;
    bool launched = false;
    long long n_wrapped = 0;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        launched = true;
        if(n_wrapped_out) {
            Kokkos::parallel_reduce("gpu_do_box_wrapping", Kokkos::RangePolicy<>(exec, 0, NumPart),
                KOKKOS_LAMBDA(const int i, long long &wrapped) {
                    const Vec3<MyDouble> pos_before_wrap = kp[i].Pos;
                    struct box_wrap_x_folds folds = box_wrap_position_to_primary_image(kp[i].Pos);
#if defined(HERMITE_INTEGRATION)
                    if((1 << kp[i].Type) & HERMITE_INTEGRATION) {kp[i].OldPos += kp[i].Pos - pos_before_wrap;}
#endif
                    if(folds.up_from_below || folds.down_from_above ||
                       kp[i].Pos[0] != pos_before_wrap[0] || kp[i].Pos[1] != pos_before_wrap[1] || kp[i].Pos[2] != pos_before_wrap[2]) {
                        wrapped += 1;
                    }
                }, n_wrapped);
            exec.fence("gpu_do_box_wrapping");
        } else {
            Kokkos::parallel_for("gpu_do_box_wrapping", Kokkos::RangePolicy<>(exec, 0, NumPart),
                KOKKOS_LAMBDA(const int i) {
                    const Vec3<MyDouble> pos_before_wrap = kp[i].Pos;
                    struct box_wrap_x_folds folds = box_wrap_position_to_primary_image(kp[i].Pos);
#if defined(HERMITE_INTEGRATION)
                    if((1 << kp[i].Type) & HERMITE_INTEGRATION) {kp[i].OldPos += kp[i].Pos - pos_before_wrap;}
#else
                    (void)pos_before_wrap;
#endif
                    (void)folds;
                });
            exec.fence("gpu_do_box_wrapping");
        }
        if(!gizmo_gpu_check_last_error("gpu_do_box_wrapping", NumPart, 0)) {
            ok = true;
            if(n_wrapped_out) {*n_wrapped_out = n_wrapped;}
        }
    } catch(const std::exception &) {
        try {
            exec.fence("gpu_do_box_wrapping_err");
        } catch(const std::exception &) {
            if(launched) {
                gizmo_fatal_hard_exit_reviewed(90001013,
                    "gizmo_gpu_do_box_wrapping: recovery fence failed with writes in flight",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        ok = false;
    }
    if(launched && !ok) {
        /* Kernel may have partially folded Pos in place without completing OldPos; do not
         * re-run host wrapping on partially mutated state. Drain cleanly via controlled stop. */
        gizmo_request_controlled_stop(90001013, "gizmo_gpu_do_box_wrapping: post-launch failure",
                                      __FILE__, __LINE__, __FUNCTION__);
        if(n_wrapped_out) {*n_wrapped_out = 1;}
        return 1;
    }
    return ok ? 1 : 0;
#else
    return 0;
#endif
}

struct MergeSplitOverlapBatch {
    double p[64][3];
    int n;
};

int gizmo_gpu_merge_split_collect_candidates(int **out_cands, int *out_n_cands)
{
    if(!out_cands || !out_n_cands) {return 0;}
    *out_cands = NULL;
    *out_n_cands = 0;
#ifdef PREVENT_PARTICLE_MERGE_SPLIT
    return 1;
#else
    if(NumPart <= 0) {return 1;}
    if(!P || (N_gas > 0 && !CellP)) {return 0;}
    if(gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_is_device_resident()) {return 0;}
    if(!membership_current()) {return 0;}
    const int count = bin_ranges(TimeBinCount, TimeBinActive).offset[TIMEBINS];
    if(count <= 0) {return 1;}
    if(!gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, count)) {return 0;}
    if(!bin_rebuild_ids.reserve(count, "ms_active_gather")) {return 0;}
    const size_t cand_bytes = size_t(count) * sizeof(int);
    if(!gizmo_device_has_room(cand_bytes, 0.5)) {return 0;}
    int *d_cands = static_cast<int *>(gizmo_gpu_alloc_device(cand_bytes, "ms_cand_ids"));
    if(!d_cands) {return 0;}

    const Kokkos::DefaultExecutionSpace exec;
    struct particle_data *kp = P;
    const struct gas_cell_data *kc = CellP;
    const int n_gas_loc = N_gas;
    const int num_part_loc = NumPart;
    int n_cand = 0;
    bool ok = false;
    bool launched = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        launched = true;
        gather_bin_members(bin_ranges(bin_sizes, TimeBinActive), count, bin_rebuild_ids.ids);
        const int *active_ids = bin_rebuild_ids.ids;
        Kokkos::parallel_scan("gpu_merge_split_collect_cands", Kokkos::RangePolicy<>(exec, 0, count),
            KOKKOS_LAMBDA(const int k, int &running_pos, const bool final_pass) {
                const int ip = active_ids[k];
                const int take = (ip >= 0 && ip < num_part_loc)
                                 ? merge_split_candidate_eligible_core(ip, kp, kc, n_gas_loc)
                                 : 0;
                if(final_pass && take) {d_cands[running_pos] = ip;}
                running_pos += take;
            }, n_cand);
        if(!gizmo_gpu_check_last_error("gpu_merge_split_collect_cands", count, 0)
           && n_cand >= 0 && n_cand <= count) {
            ok = true;
        }
    } catch(const std::exception &) {
        try {
            exec.fence("gpu_merge_split_collect_cands_err");
        } catch(const std::exception &) {
            if(launched) {
                gizmo_fatal_hard_exit_reviewed(90001014,
                    "gizmo_gpu_merge_split_collect_candidates: recovery fence failed with reads in flight",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        ok = false;
    }
    if(ok && n_cand > 0) {
        int *h_cands = static_cast<int *>(malloc(size_t(n_cand) * sizeof(int)));
        if(!h_cands) {
            ok = false;
        } else if(!gizmo_gpu_copy_from_device_staged(h_cands, d_cands, size_t(n_cand) * sizeof(int))) {
            free(h_cands);
            ok = false;
        } else {
            *out_cands = h_cands;
            *out_n_cands = n_cand;
        }
    }
    gizmo_gpu_free_device(d_cands);
    return ok ? 1 : 0;
#endif
}

int gizmo_gpu_check_positions_overlap_type(const double *pos_xyz, int n_pos, int local_count,
                                           int target_type, int *out_any_overlap)
{
    if(!out_any_overlap) {return 0;}
    if(n_pos <= 0 || local_count <= 0) {*out_any_overlap = 0; return 1;}
    if(!pos_xyz || !P) {return 0;}
    if(gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_is_device_resident()) {return 0;}
    if(!gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, local_count)) {return 0;}

    const Kokkos::DefaultExecutionSpace exec;
    const struct particle_data *kp = P;
    const integertime ti_now = All.Ti_Current;
    int any_hit = 0;
    bool ok = false;
    bool launched = false;

    if(n_pos <= 64) {
        MergeSplitOverlapBatch batch = {};
        batch.n = n_pos;
        for(int m = 0; m < n_pos; m++) {
            batch.p[m][0] = pos_xyz[3 * m + 0];
            batch.p[m][1] = pos_xyz[3 * m + 1];
            batch.p[m][2] = pos_xyz[3 * m + 2];
        }
        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            launched = true;
            Kokkos::parallel_reduce("gpu_ms_overlap_type", Kokkos::RangePolicy<>(exec, 0, local_count),
                KOKKOS_LAMBDA(const int k, int &lmax) {
                    if(lmax > 0) {return;}
                    if(kp[k].Type != target_type || !(kp[k].Mass > 0)) {return;}
                    if(kp[k].Ti_current != ti_now) {lmax = 1; return;}
                    const Vec3<MyDouble> pos_k = kp[k].Pos;
                    for(int m = 0; m < batch.n; m++) {
                        Vec3<double> dk = { (double)pos_k[0] - batch.p[m][0],
                                            (double)pos_k[1] - batch.p[m][1],
                                            (double)pos_k[2] - batch.p[m][2] };
                        nearest_xyz(dk, -1);
                        if(dk.norm_sq() == 0) {lmax = 1; return;}
                    }
                }, Kokkos::Max<int>(any_hit));
            if(!gizmo_gpu_check_last_error("gpu_ms_overlap_type", local_count, 0)) {
                ok = true;
            }
        } catch(const std::exception &) {
            try {
                exec.fence("gpu_ms_overlap_type_err");
            } catch(const std::exception &) {
                if(launched) {
                    gizmo_fatal_hard_exit_reviewed(90001016,
                        "gizmo_gpu_check_positions_overlap_type: recovery fence failed with reads in flight",
                        __FILE__, __LINE__, __FUNCTION__);
                }
            }
            ok = false;
        }
    } else {
#if defined(BOX_SHEARING)
        return 0; /* shearing periodic images use combined fallback when n_pos > 64 */
#else
        /* Single-pass O(N_local * log(n_pos)) check for large merge batches: sort primary-box
         * canonicalized coordinates on host, upload once, and binary-search on device (1 launch, 1 fence). */
        std::vector<std::array<double, 3>> sorted_pos;
        sorted_pos.resize(static_cast<size_t>(n_pos));
        for(int m = 0; m < n_pos; m++) {
            for(int d = 0; d < 3; d++) {
                const double v = pos_xyz[3 * m + d];
                sorted_pos[size_t(m)][size_t(d)] = (v == 0.0) ? 0.0 : v;
            }
        }
        std::sort(sorted_pos.begin(), sorted_pos.end());
        const size_t pos_bytes = size_t(n_pos) * 3u * sizeof(double);
        if(!gizmo_device_has_room(pos_bytes, 0.5)) {return 0;}
        double *d_pos = static_cast<double *>(gizmo_gpu_alloc_device(pos_bytes, "ms_overlap_pos"));
        if(!d_pos) {return 0;}
        if(!gizmo_gpu_copy_to_device_staged(d_pos, sorted_pos.data(), pos_bytes)) {
            gizmo_gpu_free_device(d_pos);
            return 0;
        }
        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            launched = true;
            const double *kpos = d_pos;
            const int n_sorted = n_pos;
            Kokkos::parallel_reduce("gpu_ms_overlap_type_bsearch", Kokkos::RangePolicy<>(exec, 0, local_count),
                KOKKOS_LAMBDA(const int k, int &lmax) {
                    if(lmax > 0) {return;}
                    if(kp[k].Type != target_type || !(kp[k].Mass > 0)) {return;}
                    if(kp[k].Ti_current != ti_now) {lmax = 1; return;}
                    Vec3<MyDouble> pos_k = kp[k].Pos;
                    box_wrap_position_to_primary_image(pos_k);
                    const double qx = ((double)pos_k[0] == 0.0) ? 0.0 : (double)pos_k[0];
                    const double qy = ((double)pos_k[1] == 0.0) ? 0.0 : (double)pos_k[1];
                    const double qz = ((double)pos_k[2] == 0.0) ? 0.0 : (double)pos_k[2];
                    int lo = 0, hi = n_sorted;
                    while(lo < hi) {
                        const int mid = lo + ((hi - lo) >> 1);
                        const double mx = kpos[3 * mid + 0];
                        const double my = kpos[3 * mid + 1];
                        const double mz = kpos[3 * mid + 2];
                        int cmp = 0;
                        if(mx < qx) {cmp = -1;}
                        else if(mx > qx) {cmp = 1;}
                        else if(my < qy) {cmp = -1;}
                        else if(my > qy) {cmp = 1;}
                        else if(mz < qz) {cmp = -1;}
                        else if(mz > qz) {cmp = 1;}
                        if(cmp == 0) {lmax = 1; return;}
                        if(cmp < 0) {lo = mid + 1;} else {hi = mid;}
                    }
                }, Kokkos::Max<int>(any_hit));
            if(!gizmo_gpu_check_last_error("gpu_ms_overlap_type_bsearch", local_count, 0)) {
                ok = true;
            }
        } catch(const std::exception &) {
            try {
                exec.fence("gpu_ms_overlap_type_bsearch_err");
            } catch(const std::exception &) {
                if(launched) {
                    gizmo_fatal_hard_exit_reviewed(90001016,
                        "gizmo_gpu_check_positions_overlap_type: recovery fence failed with reads in flight",
                        __FILE__, __LINE__, __FUNCTION__);
                }
            }
            ok = false;
        }
        gizmo_gpu_free_device(d_pos);
#endif
    }
    if(!ok) {return 0;}
    *out_any_overlap = any_hit;
    return 1;
}

int gizmo_gpu_merge_split_max_star_softening(double *out_max_eps)
{
    if(!out_max_eps) {return 0;}
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    if(NumPart <= 0) {*out_max_eps = 0.0; return 1;}
    if(!P) {return 0;}
    if(gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_is_device_resident()) {return 0;}
    if(!gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, NumPart)) {return 0;}

    const Kokkos::DefaultExecutionSpace exec;
    const struct particle_data *kp = P;
    double max_eps = 0.0;
    bool ok = false;
    bool launched = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        launched = true;
        Kokkos::parallel_reduce("gpu_merge_split_max_star_eps", Kokkos::RangePolicy<>(exec, 0, NumPart),
            KOKKOS_LAMBDA(const int ip, double &lmax) {
                if(kp[ip].Type == 4) {
                    const double eps = ForceSoftening_KernelRadius_P(ip, kp);
                    if(eps > lmax) {lmax = eps;}
                }
            }, Kokkos::Max<double>(max_eps));
        if(!gizmo_gpu_check_last_error("gpu_merge_split_max_star_eps", NumPart, 0)) {
            ok = true;
        }
    } catch(const std::exception &) {
        try {
            exec.fence("gpu_merge_split_max_star_eps_err");
        } catch(const std::exception &) {
            if(launched) {
                gizmo_fatal_hard_exit_reviewed(90001015,
                    "gizmo_gpu_merge_split_max_star_softening: recovery fence failed with reads in flight",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        ok = false;
    }
    if(!ok) {return 0;}
    *out_max_eps = (max_eps > 0.0) ? max_eps : 0.0;
    return 1;
#else
    return 0;
#endif
}

int gizmo_gpu_dedner_fastest_wavespeed(double *out_fastwavespeed, double *out_fastwavedecay)
{
    if(!out_fastwavespeed || !out_fastwavedecay) {return 0;}
#ifdef DIVBCLEANING_DEDNER
    if(N_gas <= 0) {
        *out_fastwavespeed = 0.0;
        *out_fastwavedecay = 0.0;
        return 1;
    }
    if(!P || !CellP) {return 0;}
    if(gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_is_device_resident()) {return 0;}
    if(!gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, N_gas)) {return 0;}

    const double fac_magnetic_pressure = 1. / All.cf_atime;
    const int n_gas = N_gas;
    const Kokkos::DefaultExecutionSpace exec;
    using namespace particle_arena;
    FieldMask reads = fields(FG_GEOM) | fields(FG_HYDRO_PRIM)
                    | fields(FG_HYDRO_ACCUM) | fields(FG_THERM_COOL);
#if defined(HYDRO_PRESSURE_SPH) || defined(COOL_MOLECFRAC_NONEQM) || defined(GENERAL_RELATIVITY)
    reads |= fields(FG_COLD_ALL);
#endif
    DevicePhase phase = device_begin(reads, 0, "dedner_wavespeed");
    const struct particle_data *kp = phase.p;
    const struct gas_cell_data *kc = phase.cell;
    double max_vsig = 0.0;
    double max_decay = 0.0;
    bool ok = false;
    bool launched = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        launched = true;
        Kokkos::parallel_reduce("gpu_dedner_wavespeed", Kokkos::RangePolicy<>(exec, 0, n_gas),
            KOKKOS_LAMBDA(const int i, double &l_vsig, double &l_decay) {
                if(kp[i].Type == 0) {
                    double vsig0 = 0.0, decay0 = 0.0;
                    dedner_cell_wavespeed_core(i, kp, kc, fac_magnetic_pressure, &vsig0, &decay0);
                    if(vsig0 > l_vsig) {l_vsig = vsig0;}
                    if(decay0 > l_decay) {l_decay = decay0;}
                }
            }, Kokkos::Max<double>(max_vsig), Kokkos::Max<double>(max_decay));
        if(!gizmo_gpu_check_last_error("gpu_dedner_wavespeed", n_gas, 0)) {
            ok = true;
        }
    } catch(const std::exception &) {
        try {
            exec.fence("gpu_dedner_wavespeed_err");
        } catch(const std::exception &) {
            if(launched) {
                gizmo_fatal_hard_exit_reviewed(90001017,
                    "gizmo_gpu_dedner_fastest_wavespeed: recovery fence failed with reads in flight",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        ok = false;
    }
    device_end(phase);
    if(!ok) {return 0;}
    *out_fastwavespeed = (max_vsig > 0.0) ? max_vsig : 0.0;
    *out_fastwavedecay = (max_decay > 0.0) ? max_decay : 0.0;
    return 1;
#else
    return 0;
#endif
}

#if defined(SINK_WIND_SPAWN) && defined(GALSF_FB_MECHANICAL_SNE_SPAWN)
int gpu_sink_check_mech_sne_spawn_ready(double cell_mass, double sn_cc_max_age_gyr, int *any_ready_out)
{
    if(!any_ready_out) {return 0;}
    *any_ready_out = 0;
#if defined(GIZMO_TIMESTEP_STELLAR_AGE_DEVICE) \
    && !(defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES) && (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 3))
    if(gizmo_gpu_is_host_backend() || gizmo_gpu_default_space_is_host()
       || !gizmo_particle_storage_device_reads_in_place()) {
        return 0;
    }
    StepActiveDeviceView active;
    if(!step_borrow_active_device(active)) {return 0;}
    if(active.count == 0) {return 1;}

    const Kokkos::DefaultExecutionSpace exec;
    using namespace particle_arena;
    const FieldMask reads = fields(FG_GEOM) | fields(FG_SINK) | fields(FG_STELLAR);
    DevicePhase phase = device_begin(reads, 0, "sink:sne_spawn");
    const struct particle_data *kp = phase.p;
    const int *d_ids = active.ids;
    const size_t n_act = active.count;
    int any_ready = 0;
    bool ok = false;
    bool launched = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        launched = true;
        Kokkos::parallel_reduce("sink_mech_sne_spawn_ready",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<size_t>>(exec, 0, n_act),
            KOKKOS_LAMBDA(const size_t idx, int &l_ready) {
                if(l_ready) {return;}
                const int i = d_ids[idx];
                if(fire_sn_spawn_ready_impl(i, kp, cell_mass, sn_cc_max_age_gyr,
                                            [&]() { return evaluate_stellar_age_Gyr_core(i, kp); })) {
                    l_ready = 1;
                }
            }, Kokkos::LOr<int>(any_ready));
        if(gizmo_gpu_check_last_error("sink_mech_sne_spawn_ready", (int)std::min(n_act, (size_t)INT_MAX), 0) == 0) {
            ok = true;
        }
    } catch(const std::exception &) {
        try {
            exec.fence("sink_mech_sne_spawn_ready_err");
        } catch(...) {
            if(launched) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gpu_sink_check_mech_sne_spawn_ready: recovery fence failed with reads in flight",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        ok = false;
    } catch(...) {
        try {
            exec.fence("sink_mech_sne_spawn_ready_err");
        } catch(...) {
            if(launched) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gpu_sink_check_mech_sne_spawn_ready: recovery fence failed with reads in flight",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        ok = false;
    }
    device_end(phase);
    if(!ok) {
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009001,
                "gpu_sink_check_mech_sne_spawn_ready: device reduction failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return -1;
    }
    /* When a deferred second half-kick was queued on the default execution space,
     * the blocking reduction above has drained it; query non-blockingly to clear bookkeeping. */
    (void)gpu_second_halfstep_kick_try_finish_if_ready();
    *any_ready_out = any_ready ? 1 : 0;
    return 1;
#else
    (void)cell_mass; (void)sn_cc_max_age_gyr;
    return 0;
#endif
}
#endif

/* ============================================================================
 * Cross-Step Persistent Boundary Halo Device Certificate Engine
 * ============================================================================ */
#if GIZMO_S2_HALO_CONFIG_OK && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
#define GIZMO_S2_HALO_ELIGIBLE 1
#else
#define GIZMO_S2_HALO_ELIGIBLE 0
#endif

#if GIZMO_S2_HALO_ELIGIBLE
namespace {

static_assert(TIMEBINS <= 64, "persistent boundary halo certificate assumes TIMEBINS <= 64");

struct GhostS2DeviceCert {
    bool active = false;
    integertime t_cert = -1;
    int n_gas_snap = 0;
    uint32_t halo_gen = 0;
    double safety_base = 1.0;
    double alpha = 0.0;
    double skin_limit = 0.0;

    /* Device-resident reference geometry at halo build T0 (O(N_gas) allocated once). */
    double   *d_pos0 = nullptr;       /* [3 * cap_gas] */
    double   *d_h0 = nullptr;         /* [cap_gas] */
    uint32_t *d_halo_q_gen = nullptr; /* [cap_gas] */
    int       cap_gas = 0;

    /* Reusable device build query buffer (O(N_queries_halo)). */
    gx_query_t *d_build_queries = nullptr;
    int         cap_queries = 0;

    /* Device-resident per-bin monotone bounds:
     *   [0..63]   = D_b (max normalized displacement delta)
     *   [64..127] = U_b (max normalized drift speed |v|/(safety_base * h0))
     *   [128..191]= R_b (max radius ratio h/h0)
     *   [192..255]= G_b (max positive Particle_DivVel) */
    double *d_bins = nullptr;
    /* [0]=violated, [1]=all_contained, [2]=unused, [3]=build_q_count */
    int    *d_flags = nullptr;
    /* Pinned 1-int host flag for zero-fence outside_extent readback after pack/unpack fence. */
    int    *h_outside_pin = nullptr;

    /* Deduplicated unique send-slot indices for zero-dedup canonical drift on S2 hits. */
    int      *d_unique_send = nullptr;
    int       cap_unique_send = 0;
    int       n_unique_send = 0;
    uint32_t *d_seen_gen = nullptr;
    int       cap_seen_gen = 0;
    uint32_t  seen_gen = 0;

    /* Reusable device ID scratch for batched O(K) host-side velocity-kick merges. */
    int      *d_host_kick_ids = nullptr;
    int       cap_host_kick_ids = 0;

    void free_all_device() {
        if(d_pos0 || d_h0 || d_halo_q_gen || d_build_queries || d_bins || d_flags || h_outside_pin || d_unique_send || d_seen_gen || d_host_kick_ids) {
            try { Kokkos::fence("s2_cert_release_all"); } catch(...) {}
        }
        if(d_pos0)          {gizmo_gpu_free_device_unfenced(d_pos0);          d_pos0 = nullptr;}
        if(d_h0)            {gizmo_gpu_free_device_unfenced(d_h0);            d_h0 = nullptr;}
        if(d_halo_q_gen)    {gizmo_gpu_free_device_unfenced(d_halo_q_gen);    d_halo_q_gen = nullptr;}
        if(d_build_queries) {gizmo_gpu_free_device_unfenced(d_build_queries); d_build_queries = nullptr;}
        if(d_bins)          {gizmo_gpu_free_device_unfenced(d_bins);          d_bins = nullptr;}
        if(d_flags)         {gizmo_gpu_free_device_unfenced(d_flags);         d_flags = nullptr;}
        if(h_outside_pin)   {gizmo_gpu_free_pinned_host(h_outside_pin);       h_outside_pin = nullptr;}
        if(d_unique_send)   {gizmo_gpu_free_device_unfenced(d_unique_send);   d_unique_send = nullptr;}
        if(d_seen_gen)      {gizmo_gpu_free_device_unfenced(d_seen_gen);      d_seen_gen = nullptr;}
        if(d_host_kick_ids) {gizmo_gpu_free_device_unfenced(d_host_kick_ids); d_host_kick_ids = nullptr;}
        cap_gas = cap_queries = cap_unique_send = n_unique_send = cap_seen_gen = cap_host_kick_ids = 0;
        seen_gen = 0;
        active = false;
        t_cert = -1;
        n_gas_snap = 0;
    }
};

static GhostS2DeviceCert g_s2_cert;

/* Fast-math & CUDA-portable IEEE-754 finiteness test. */
KOKKOS_INLINE_FUNCTION bool s2_is_finite(double x)
{
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(double));
    return (u & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

KOKKOS_INLINE_FUNCTION void s2_atomic_max_double(double *addr, double val)
{
    if(!s2_is_finite(val)) {return;}
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_u = Kokkos::atomic_load(uaddr);
    while(true) {
        double old_d = 0.0;
        memcpy(&old_d, &old_u, sizeof(double));
        if(old_d >= val) {return;}
        unsigned long long new_u = 0;
        memcpy(&new_u, &val, sizeof(double));
        const unsigned long long prev = Kokkos::atomic_compare_exchange(uaddr, old_u, new_u);
        if(prev == old_u) {return;}
        old_u = prev;
    }
}

KOKKOS_INLINE_FUNCTION double s2_min_image_dist(double x, double y, double z,
                                                double x0, double y0, double z0,
                                                double bx, double by, double bz,
                                                double hx, double hy, double hz)
{
    double dx = x - x0, dy = y - y0, dz = z - z0;
#ifdef BOX_PERIODIC
    if(bx > 0.0) { if(dx > hx) dx -= bx; else if(dx < -hx) dx += bx; }
    if(by > 0.0) { if(dy > hy) dy -= by; else if(dy < -hy) dy += by; }
    if(bz > 0.0) { if(dz > hz) dz -= bz; else if(dz < -hz) dz += bz; }
#else
    (void)bx; (void)by; (void)bz; (void)hx; (void)hy; (void)hz;
#endif
    return sqrt(dx * dx + dy * dy + dz * dz);
}

static void s2_advance_bins_to_time(const Kokkos::DefaultExecutionSpace &exec, integertime ti_now)
{
    auto &c = g_s2_cert;
    if(!c.active || !c.d_bins || !c.d_flags || ti_now <= c.t_cert) {return;}

    const double dt = get_drift_factor(c.t_cert, ti_now, -1, 0);
    if(!s2_is_finite(dt) || dt < 0.0) {
        c.active = false;
        return;
    }
    double *d_bins = c.d_bins;
    int *d_flags = c.d_flags;
    const double max_r_ceil = 1.0e30;
    try {
        Kokkos::parallel_for("s2_advance_bins",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, TIMEBINS),
            KOKKOS_LAMBDA(const int b) {
                if(dt > 0.0) {
                    const double d_new = d_bins[b] + d_bins[64 + b] * dt;
                    if(!s2_is_finite(d_new)) {Kokkos::atomic_store(&d_flags[0], 1);}
                    else {d_bins[b] = d_new;}
#if (HYDRO_FIX_MESH_MOTION > 0)
                    int inv = 0;
                    const double r_new = aggregate_radius_bound(d_bins[128 + b], d_bins[192 + b], dt, max_r_ceil, &inv);
                    if(inv || !s2_is_finite(r_new)) {Kokkos::atomic_store(&d_flags[0], 1);}
                    else {d_bins[128 + b] = r_new;}
#else
                    (void)max_r_ceil;
#endif
                }
            });
        c.t_cert = ti_now;
    } catch(...) {
        c.active = false;
    }
}

} // namespace

int gpu_s2_snapshot_and_build_queries(int n_gas, integertime t0, int b_halo, uint32_t halo_gen,
                                      double safety_base, double safety_inflated, double alpha,
                                      int max_q_cap, const struct gx_query_t **d_queries_out,
                                      int *n_queries_out)
{
    if(d_queries_out) {*d_queries_out = nullptr;}
    if(n_queries_out) {*n_queries_out = 0;}
    auto &c = g_s2_cert;
    c.active = false;

    constexpr bool shared_accessible =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible;
    if(!shared_accessible || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host() || n_gas < 0 || max_q_cap <= 0
       || safety_base <= 0.0 || safety_inflated < safety_base || alpha <= 0.0) {
        return 0;
    }

    struct DriftKickTableView tables;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables, /*stop_on_oom=*/false) != 0) {
        return 0;
    }

    const Kokkos::DefaultExecutionSpace exec;
    const int need_gas = (n_gas > 0) ? n_gas : 1;
    if(c.cap_gas < need_gas) {
        const int new_cap = need_gas + need_gas / 8 + 256;
        const size_t bytes = (size_t)new_cap * (3u * sizeof(double) + sizeof(double) + sizeof(uint32_t));
        if(!gizmo_device_has_room(bytes + (64ULL << 20), 0.1)) {return 0;}
        if(c.cap_gas > 0) {
            try { exec.fence("s2_cert_grow_gas"); } catch(...) { return 0; }
            if(c.d_pos0)       {gizmo_gpu_free_device_unfenced(c.d_pos0);       c.d_pos0 = nullptr;}
            if(c.d_h0)         {gizmo_gpu_free_device_unfenced(c.d_h0);         c.d_h0 = nullptr;}
            if(c.d_halo_q_gen) {gizmo_gpu_free_device_unfenced(c.d_halo_q_gen); c.d_halo_q_gen = nullptr;}
            c.cap_gas = 0;
        }
        c.d_pos0       = (double *)gizmo_gpu_alloc_device((size_t)new_cap * 3u * sizeof(double), "s2_pos0");
        c.d_h0         = (double *)gizmo_gpu_alloc_device((size_t)new_cap * sizeof(double), "s2_h0");
        c.d_halo_q_gen = (uint32_t *)gizmo_gpu_alloc_device((size_t)new_cap * sizeof(uint32_t), "s2_qgen");
        if(!c.d_pos0 || !c.d_h0 || !c.d_halo_q_gen) {
            if(c.d_pos0)       {gizmo_gpu_free_device_unfenced(c.d_pos0);       c.d_pos0 = nullptr;}
            if(c.d_h0)         {gizmo_gpu_free_device_unfenced(c.d_h0);         c.d_h0 = nullptr;}
            if(c.d_halo_q_gen) {gizmo_gpu_free_device_unfenced(c.d_halo_q_gen); c.d_halo_q_gen = nullptr;}
            return 0;
        }
        c.cap_gas = new_cap;
    }
    if(c.cap_queries < max_q_cap) {
        const int new_cap = max_q_cap;
        const size_t bytes = (size_t)new_cap * sizeof(gx_query_t);
        if(!gizmo_device_has_room(bytes + (32ULL << 20), 0.1)) {return 0;}
        if(c.d_build_queries) {
            try { exec.fence("s2_cert_grow_q"); } catch(...) { return 0; }
            gizmo_gpu_free_device_unfenced(c.d_build_queries);
            c.d_build_queries = nullptr;
            c.cap_queries = 0;
        }
        c.d_build_queries = (gx_query_t *)gizmo_gpu_alloc_device(bytes, "s2_build_q");
        if(!c.d_build_queries) {return 0;}
        c.cap_queries = new_cap;
    }
    if(!c.d_bins) {
        c.d_bins = (double *)gizmo_gpu_alloc_device(256u * sizeof(double), "s2_bins");
        if(!c.d_bins) {return 0;}
    }
    if(!c.d_flags) {
        c.d_flags = (int *)gizmo_gpu_alloc_device(4u * sizeof(int), "s2_flags");
        if(!c.d_flags) {return 0;}
    }
    if(!c.h_outside_pin) {
        c.h_outside_pin = (int *)gizmo_gpu_alloc_pinned_host(sizeof(int), "s2_outside_pin");
        if(c.h_outside_pin) {*c.h_outside_pin = 0;}
    }

    using namespace particle_arena;
    DevicePhase phase{};
    bool phase_open = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN) | fields(FG_HYDRO_PRIM), 0, "s2_snapshot");
        phase_open = true;
        const auto *kp = phase.p;
        const auto *kc = phase.cell;
        double *d_pos0 = c.d_pos0;
        double *d_h0 = c.d_h0;
        uint32_t *d_qgen = c.d_halo_q_gen;
        gx_query_t *d_qout = c.d_build_queries;
        double *d_bins = c.d_bins;
        int *d_flags = c.d_flags;

        Kokkos::parallel_for("s2_init_bins",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, 64),
            KOKKOS_LAMBDA(const int b) {
                d_bins[b] = 0.0;
                d_bins[64 + b] = 0.0;
                d_bins[128 + b] = 1.0;
                d_bins[192 + b] = 0.0;
                if(b < 4) {d_flags[b] = 0;}
            });

#ifdef BOX_PERIODIC
        double min_box = boxSize_X;
        if(boxSize_Y > 0.0 && (min_box <= 0.0 || boxSize_Y < min_box)) {min_box = boxSize_Y;}
        if(boxSize_Z > 0.0 && (min_box <= 0.0 || boxSize_Z < min_box)) {min_box = boxSize_Z;}
        const double half_box_lim = 0.5 * min_box;
#else
        const double half_box_lim = 0.0;
#endif
        const double h_min_lim = All.MinKernelRadius;
        const double h_max_lim = All.MaxKernelRadius;

        if(n_gas > 0) {
            Kokkos::parallel_for("s2_snapshot_gas",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_gas),
                KOKKOS_LAMBDA(const int k) {
                    d_qgen[k] = 0u;
                    if(kp[k].Type != 0 || kp[k].Mass <= 0.0) {return;}
                    if(kp[k].Ti_current > t0) {
                        Kokkos::atomic_store(&d_flags[0], 1);
                        return;
                    }
                    const double dt0 = (kp[k].Ti_current == t0)
                        ? 0.0 : get_drift_factor_impl(kp[k].Ti_current, t0, 1.0, &tables);
                    Vec3<double> pos0 = kp[k].Pos + drift_straight_displacement(k, kp, kc, dt0);
                    drift_position_finish(k, kp, dt0, pos0);
                    double h0 = (double)kp[k].KernelRadius;
#if (HYDRO_FIX_MESH_MOTION > 0)
                    if(dt0 != 0.0) {
                        h0 *= kernel_radius_drift_factor(kp[k].Particle_DivVel * dt0);
                        if(h0 < h_min_lim) {h0 = h_min_lim;}
                        if(h0 > h_max_lim) {h0 = h_max_lim;}
                    }
#else
                    (void)h_min_lim; (void)h_max_lim;
#endif
                    const Vec3<double> vd = particle_drift_velocity(k, kp, kc);
                    const double vmag = sqrt(vd[0]*vd[0] + vd[1]*vd[1] + vd[2]*vd[2]);
                    const double divv = (double)kp[k].Particle_DivVel;
                    const int b = kp[k].TimeBin;
                    if(!s2_is_finite(pos0[0]) || !s2_is_finite(pos0[1]) || !s2_is_finite(pos0[2])
                       || !s2_is_finite(h0) || !(h0 > 0.0) || !s2_is_finite(vmag) || !s2_is_finite(divv)
                       || b < 0 || b >= TIMEBINS) {
                        Kokkos::atomic_store(&d_flags[0], 1);
                        return;
                    }
#ifdef BOX_PERIODIC
                    if(half_box_lim > 0.0 && h0 * safety_inflated >= half_box_lim) {
                        Kokkos::atomic_store(&d_flags[0], 1);
                        return;
                    }
#else
                    (void)half_box_lim;
#endif
                    d_pos0[3 * k + 0] = pos0[0];
                    d_pos0[3 * k + 1] = pos0[1];
                    d_pos0[3 * k + 2] = pos0[2];
                    d_h0[k] = h0;

                    const double u_k = vmag / (safety_base * h0);
                    s2_atomic_max_double(&d_bins[64 + b], u_k);
#if (HYDRO_FIX_MESH_MOTION > 0)
                    if(divv > 0.0) {s2_atomic_max_double(&d_bins[192 + b], divv);}
#endif
                    if(b <= b_halo) {
                        d_qgen[k] = halo_gen;
                        const int slot = Kokkos::atomic_fetch_add(&d_flags[3], 1);
                        if(slot < max_q_cap) {
                            gx_query_t q{};
                            q.pos[0] = pos0[0]; q.pos[1] = pos0[1]; q.pos[2] = pos0[2];
                            q.h = h0 * safety_inflated;
                            q.type = 0;
                            q._pad = 0;
                            d_qout[slot] = q;
                        } else {
                            Kokkos::atomic_store(&d_flags[0], 1);
                        }
                    }
                });
        }

        int h_flags[4] = {0, 0, 0, 0};
        Kokkos::deep_copy(exec,
            Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_flags, 4),
            Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_flags, 4));
        exec.fence("s2_snapshot_readback");
        device_end(phase);
        phase_open = false;

        if(gizmo_gpu_check_last_error("s2_snapshot_gas", n_gas, 0) != 0 || h_flags[0] != 0 || h_flags[3] > max_q_cap) {
            return 0;
        }
        c.active = true;
        c.t_cert = t0;
        c.n_gas_snap = n_gas;
        c.halo_gen = halo_gen;
        c.safety_base = safety_base;
        c.alpha = alpha;
        c.skin_limit = 0.5 * alpha - 1.0e-5;
        if(d_queries_out) {*d_queries_out = c.d_build_queries;}
        if(n_queries_out) {*n_queries_out = h_flags[3];}
        return 1;
    } catch(...) {
        try { exec.fence("s2_snapshot_err"); } catch(...) {}
        if(phase_open) {device_end(phase);}
        return 0;
    }
}

int gpu_s2_set_unique_send_slots(const int *d_send_home, int n_send, int n_local)
{
    auto &c = g_s2_cert;
    c.n_unique_send = 0;
    if(n_send <= 0) {return 1;}
    if(!d_send_home || n_local <= 0 || !c.d_flags) {return 0;}
    const Kokkos::DefaultExecutionSpace exec;

    if(c.cap_unique_send < n_send) {
        const int new_cap = n_send + 256;
        if(!gizmo_device_has_room((size_t)new_cap * sizeof(int) + (16ULL << 20), 0.1)) {return 0;}
        if(c.d_unique_send) {
            try { exec.fence("s2_grow_usend"); } catch(...) { return 0; }
            gizmo_gpu_free_device_unfenced(c.d_unique_send);
            c.d_unique_send = nullptr;
            c.cap_unique_send = 0;
        }
        c.d_unique_send = (int *)gizmo_gpu_alloc_device((size_t)new_cap * sizeof(int), "s2_usend");
        if(!c.d_unique_send) {return 0;}
        c.cap_unique_send = new_cap;
    }
    if(c.cap_seen_gen < n_local) {
        const int new_cap = n_local + n_local / 8 + 256;
        if(!gizmo_device_has_room((size_t)new_cap * sizeof(uint32_t) + (16ULL << 20), 0.1)) {return 0;}
        if(c.d_seen_gen) {
            try { exec.fence("s2_grow_seen"); } catch(...) { return 0; }
            gizmo_gpu_free_device_unfenced(c.d_seen_gen);
            c.d_seen_gen = nullptr;
            c.cap_seen_gen = 0;
        }
        c.d_seen_gen = (uint32_t *)gizmo_gpu_alloc_device((size_t)new_cap * sizeof(uint32_t), "s2_seen_gen");
        if(!c.d_seen_gen) {return 0;}
        c.seen_gen = 0;
        try {
            uint32_t *ds = c.d_seen_gen;
            Kokkos::parallel_for("s2_zero_seen",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, new_cap),
                KOKKOS_LAMBDA(const int i) { ds[i] = 0u; });
            c.cap_seen_gen = new_cap;
        } catch(...) {
            try { exec.fence("s2_zero_seen_err"); } catch(...) {}
            gizmo_gpu_free_device_unfenced(c.d_seen_gen);
            c.d_seen_gen = nullptr;
            c.cap_seen_gen = 0;
            return 0;
        }
    }
    if(++c.seen_gen == 0u) {
        c.seen_gen = 1u;
        try {
            uint32_t *ds = c.d_seen_gen;
            const int cap = c.cap_seen_gen;
            Kokkos::parallel_for("s2_wrap_seen",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, cap),
                KOKKOS_LAMBDA(const int i) { ds[i] = 0u; });
        } catch(...) { return 0; }
    }

    try {
        uint32_t *d_seen = c.d_seen_gen;
        int *d_out = c.d_unique_send;
        int *d_flags = c.d_flags;
        const uint32_t gen = c.seen_gen;
        Kokkos::parallel_for("s2_zero_usend_cnt",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, 1),
            KOKKOS_LAMBDA(const int) { d_flags[3] = 0; });
        Kokkos::parallel_for("s2_dedup_send",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_send),
            KOKKOS_LAMBDA(const int k) {
                const int j = d_send_home[k];
                if(j < 0 || j >= n_local) {return;}
                if(Kokkos::atomic_exchange(&d_seen[j], gen) != gen) {
                    const int slot = Kokkos::atomic_fetch_add(&d_flags[3], 1);
                    d_out[slot] = j;
                }
            });
        int n_u = 0;
        Kokkos::deep_copy(exec,
            Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&n_u),
            Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&d_flags[3]));
        exec.fence("s2_dedup_send_fence");
        if(gizmo_gpu_check_last_error("s2_dedup_send", n_send, 0) != 0 || n_u < 0 || n_u > n_send) {
            return 0;
        }
        c.n_unique_send = n_u;
        return 1;
    } catch(...) {
        try { exec.fence("s2_dedup_send_err"); } catch(...) {}
        return 0;
    }
}

void gpu_s2_cert_advance_time(integertime ti_now)
{
    if(!g_s2_cert.active) {return;}
    const Kokkos::DefaultExecutionSpace exec;
    s2_advance_bins_to_time(exec, ti_now);
}

int gpu_s2_cert_note_kicked_device(const int *ids_dev, int count)
{
    auto &c = g_s2_cert;
    if(!c.active) {return 0;}
    if(!ids_dev || count <= 0) {return 1;}
    if(!c.d_pos0 || !c.d_h0 || !c.d_bins || !c.d_flags) {c.active = false; return 0;}
    const Kokkos::DefaultExecutionSpace exec;
    s2_advance_bins_to_time(exec, All.Ti_Current);
    if(!c.active) {return 0;}

    using namespace particle_arena;
    DevicePhase phase{};
    bool phase_open = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN) | fields(FG_HYDRO_PRIM), 0, "s2_kicked_dev");
        phase_open = true;
        const auto *kp = phase.p;
        const auto *kc = phase.cell;
        const double *d_pos0 = c.d_pos0;
        const double *d_h0 = c.d_h0;
        double *d_bins = c.d_bins;
        int *d_flags = c.d_flags;
        const int n_gas_snap = c.n_gas_snap;
        const double safety_base = c.safety_base;
#ifdef BOX_PERIODIC
        const double bx = boxSize_X, by = boxSize_Y, bz = boxSize_Z;
        const double hx = boxHalf_X, hy = boxHalf_Y, hz = boxHalf_Z;
#else
        const double bx = 0.0, by = 0.0, bz = 0.0, hx = 0.0, hy = 0.0, hz = 0.0;
#endif
        Kokkos::parallel_for("s2_note_kicked",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, count),
            KOKKOS_LAMBDA(const int k) {
                const int i = ids_dev[k];
                if(i < 0 || i >= n_gas_snap || kp[i].Type != 0 || kp[i].Mass <= 0.0) {return;}
                const double h0 = d_h0[i];
                const int b = kp[i].TimeBin;
                if(!(h0 > 0.0) || b < 0 || b >= TIMEBINS) {Kokkos::atomic_store(&d_flags[0], 1); return;}
                const double dist = s2_min_image_dist(kp[i].Pos[0], kp[i].Pos[1], kp[i].Pos[2],
                                                      d_pos0[3*i], d_pos0[3*i+1], d_pos0[3*i+2],
                                                      bx, by, bz, hx, hy, hz);
                const double delta = dist / (safety_base * h0);
                const double r_val = (double)kp[i].KernelRadius / h0;
                const Vec3<double> vd = particle_drift_velocity(i, kp, kc);
                const double u_val = sqrt(vd[0]*vd[0] + vd[1]*vd[1] + vd[2]*vd[2]) / (safety_base * h0);
                const double divv = (double)kp[i].Particle_DivVel;
                if(!s2_is_finite(delta) || !s2_is_finite(r_val) || !s2_is_finite(u_val) || !s2_is_finite(divv)) {
                    Kokkos::atomic_store(&d_flags[0], 1);
                    return;
                }
                s2_atomic_max_double(&d_bins[b], delta);
                s2_atomic_max_double(&d_bins[64 + b], u_val);
                s2_atomic_max_double(&d_bins[128 + b], r_val);
#if (HYDRO_FIX_MESH_MOTION > 0)
                if(divv > 0.0) {s2_atomic_max_double(&d_bins[192 + b], divv);}
#endif
            });
        device_end(phase);
        phase_open = false;
        return c.active ? 1 : 0;
    } catch(...) {
        try { exec.fence("s2_note_kicked_err"); } catch(...) {}
        if(phase_open) {device_end(phase);}
        c.active = false;
        return 0;
    }
}

static int s2_note_kicked_host_impl(const int *ids_host, int count)
{
    auto &c = g_s2_cert;
    if(!c.active || !ids_host || count <= 0) {return c.active ? 1 : 0;}
    static constexpr int kMaxHostKickMerge = 16384;
    static constexpr int kMaxHostKickChunks = 4; /* up to 65536 host IDs before deactivating S2 */
    if(count > kMaxHostKickMerge * kMaxHostKickChunks) {
        c.active = false;
        return 0;
    }
    const int alloc_n = (count < kMaxHostKickMerge) ? count : kMaxHostKickMerge;
    if(c.cap_host_kick_ids < alloc_n) {
        int new_cap = (c.cap_host_kick_ids > 0) ? c.cap_host_kick_ids : 256;
        while(new_cap < alloc_n) {new_cap *= 2;}
        if(new_cap > kMaxHostKickMerge) {new_cap = kMaxHostKickMerge;}
        const size_t bytes = (size_t)new_cap * sizeof(int);
        if(!gizmo_device_has_room(bytes, 0.5)) {
            c.active = false;
            return 0;
        }
        int *nb = static_cast<int *>(gizmo_gpu_alloc_device(bytes, "s2_host_kick_ids"));
        if(!nb) {
            c.active = false;
            return 0;
        }
        if(c.d_host_kick_ids) {
            try { Kokkos::DefaultExecutionSpace{}.fence("s2_grow_host_ids"); } catch(...) {}
            gizmo_gpu_free_device_unfenced(c.d_host_kick_ids);
        }
        c.d_host_kick_ids = nb;
        c.cap_host_kick_ids = new_cap;
    }
    for(int off = 0; off < count; off += kMaxHostKickMerge) {
        const int chunk = (count - off > kMaxHostKickMerge) ? kMaxHostKickMerge : (count - off);
        if(!gizmo_gpu_copy_to_device_staged(c.d_host_kick_ids, ids_host + off, (size_t)chunk * sizeof(int))) {
            c.active = false;
            return 0;
        }
        if(!gpu_s2_cert_note_kicked_device(c.d_host_kick_ids, chunk)) {return 0;}
    }
    return c.active ? 1 : 0;
}

int gpu_s2_cert_note_kicked_host(const int *ids_host, int count)
{
    return s2_note_kicked_host_impl(ids_host, count);
}

int gpu_s2_cert_note_gas_vel_mutated_host(const int *ids_host, int count)
{
    return s2_note_kicked_host_impl(ids_host, count);
}

int gpu_s2_check_active_and_certify_send(const int *device_gas_ids, int n_act,
                                         integertime ti_now, int *violated_out,
                                         int *all_contained_out, int *drift_ok_out)
{
    if(violated_out)      {*violated_out = 1;}
    if(all_contained_out) {*all_contained_out = 0;}
    if(drift_ok_out)      {*drift_ok_out = 0;}
    auto &c = g_s2_cert;
    if(!c.active || !c.d_pos0 || !c.d_h0 || !c.d_halo_q_gen || !c.d_bins || !c.d_flags) {return 0;}
    if(n_act > 0 && !device_gas_ids) {return 0;}

    const Kokkos::DefaultExecutionSpace exec;
    s2_advance_bins_to_time(exec, ti_now);
    if(!c.active) {return 0;}

    using namespace particle_arena;
    DevicePhase phase{};
    bool phase_open = false;
    int h_flags[4] = {1, 0, 0, 0};
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN) | fields(FG_HYDRO_PRIM), 0, "s2_check_act");
        phase_open = true;
        const auto *kp = phase.p;
        const double *d_pos0 = c.d_pos0;
        const double *d_h0 = c.d_h0;
        const uint32_t *d_qgen = c.d_halo_q_gen;
        double *d_bins = c.d_bins;
        int *d_flags = c.d_flags;
        const int n_gas_snap = c.n_gas_snap;
        const uint32_t halo_gen = c.halo_gen;
        const double safety_base = c.safety_base;
        const double skin_lim = c.skin_limit;
#ifdef BOX_PERIODIC
        const double bx = boxSize_X, by = boxSize_Y, bz = boxSize_Z;
        const double hx = boxHalf_X, hy = boxHalf_Y, hz = boxHalf_Z;
#else
        const double bx = 0.0, by = 0.0, bz = 0.0, hx = 0.0, hy = 0.0, hz = 0.0;
#endif
        /* Reset [1]=all_contained=1 and [2]=outside_extent=0; preserve [0]=violated! */
        Kokkos::parallel_for("s2_prep_check",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, 1),
            KOKKOS_LAMBDA(const int) {
                d_flags[1] = 1;
                d_flags[2] = 0;
            });

        if(n_act > 0) {
            Kokkos::parallel_for("s2_check_active_gas",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_act),
                KOKKOS_LAMBDA(const int k) {
                    const int i = device_gas_ids[k];
                    if(i < 0 || i >= n_gas_snap || kp[i].Type != 0 || kp[i].Mass <= 0.0) {return;}
                    const double h0 = d_h0[i];
                    const int b = kp[i].TimeBin;
                    if(!(h0 > 0.0) || b < 0 || b >= TIMEBINS) {
                        Kokkos::atomic_store(&d_flags[0], 1);
                        Kokkos::atomic_store(&d_flags[1], 0);
                        return;
                    }
                    if(d_qgen[i] != halo_gen) {Kokkos::atomic_store(&d_flags[1], 0);}
                    const double dist = s2_min_image_dist(kp[i].Pos[0], kp[i].Pos[1], kp[i].Pos[2],
                                                          d_pos0[3*i], d_pos0[3*i+1], d_pos0[3*i+2],
                                                          bx, by, bz, hx, hy, hz);
                    const double delta = dist / (safety_base * h0);
                    const double r_val = (double)kp[i].KernelRadius / h0;
                    const double divv = (double)kp[i].Particle_DivVel;
                    const double r_exc = (r_val > 1.0) ? (r_val - 1.0) : 0.0;
                    if(!s2_is_finite(delta) || !s2_is_finite(r_val) || !s2_is_finite(divv)
                       || (delta + r_exc > skin_lim)) {
                        Kokkos::atomic_store(&d_flags[0], 1);
                        return;
                    }
                    s2_atomic_max_double(&d_bins[b], delta);
                    s2_atomic_max_double(&d_bins[128 + b], r_val);
#if (HYDRO_FIX_MESH_MOTION > 0)
                    if(divv > 0.0) {s2_atomic_max_double(&d_bins[192 + b], divv);}
#endif
                });
        }

        /* Check ALL occupied/inactive bins against skin_lim on device. */
        Kokkos::parallel_for("s2_check_bins_skin",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, TIMEBINS),
            KOKKOS_LAMBDA(const int b) {
                const double d_b = d_bins[b];
                const double r_b = d_bins[128 + b];
                const double r_exc = (r_b > 1.0) ? (r_b - 1.0) : 0.0;
                if(!s2_is_finite(d_b) || !s2_is_finite(r_b) || (d_b + r_exc > skin_lim)) {
                    Kokkos::atomic_store(&d_flags[0], 1);
                }
            });

        Kokkos::deep_copy(exec,
            Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_flags, 2),
            Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_flags, 2));
        exec.fence("s2_check_readback");
        device_end(phase);
        phase_open = false;

        if(gizmo_gpu_check_last_error("s2_check_active_gas", n_act, 0) != 0) {
            c.active = false;
            return 0;
        }
    } catch(...) {
        try { exec.fence("s2_check_err"); } catch(...) {}
        if(phase_open) {device_end(phase);}
        c.active = false;
        return 0;
    }

    const int violated = (h_flags[0] != 0) ? 1 : 0;
    const int contained = (h_flags[1] != 0) ? 1 : 0;
    if(violated_out)      {*violated_out = violated;}
    if(all_contained_out) {*all_contained_out = contained;}
    if(violated) {
        c.active = false;
        return 1;
    }
    if(!contained || !drift_ok_out) {
        /* Bypass-without-destroy (e.g. hibin > B_halo): certificate remains valid and send drift is skipped! */
        return 1;
    }

    /* Certify unique send slots before the collective preflight vote using the canonical
     * stream-ordered drift_particles_device_unique_async on the default execution space. */
    int drift_ok = 1;
    if(c.n_unique_send > 0 && gizmo_full_drift_ti() != ti_now) {
        constexpr bool pin_accessible =
            Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
        int *out_flag_ptr = (pin_accessible && c.h_outside_pin) ? c.h_outside_pin : &c.d_flags[2];
        if(pin_accessible && c.h_outside_pin) {*c.h_outside_pin = 0;}
        const int rc = drift_particles_device_unique_async(
            c.d_unique_send, c.n_unique_send, ti_now, out_flag_ptr,
            /*mark_dirty_spatial=*/true, nullptr, /*defer_shadow_dirty=*/false, 0, nullptr);
        if(rc != 0) {drift_ok = 0;}
    }
    *drift_ok_out = drift_ok;
    return 1;
}

void gpu_s2_propagate_outside_extent_after_fence(void)
{
    auto &c = g_s2_cert;
    if(c.n_unique_send <= 0) {return;}
    constexpr bool pin_accessible =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    if(pin_accessible && c.h_outside_pin) {
        /* Callers invoke this after pack/unpack or discovery already fenced the default stream. */
        if(*c.h_outside_pin != 0) {DomainExtentOutgrownLocal = 1;}
        *c.h_outside_pin = 0;
        return;
    }
    if(!c.d_flags) {return;}
    int outside = 0;
    try {
        const Kokkos::DefaultExecutionSpace exec;
        Kokkos::deep_copy(exec,
            Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&outside),
            Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&c.d_flags[2]));
        exec.fence("s2_outside_flag");
        if(outside != 0) {DomainExtentOutgrownLocal = 1;}
    } catch(...) {}
}

void gpu_s2_cert_invalidate(void)
{
    g_s2_cert.active = false;
}

void gpu_s2_cert_release_all(void)
{
    g_s2_cert.free_all_device();
}

#else

int gpu_s2_snapshot_and_build_queries(int, integertime, int, uint32_t, double, double, double, int,
                                      const struct gx_query_t **d_queries_out, int *n_queries_out)
{
    if(d_queries_out) {*d_queries_out = nullptr;}
    if(n_queries_out) {*n_queries_out = 0;}
    return 0;
}
int  gpu_s2_set_unique_send_slots(const int *, int, int) { return 0; }
int  gpu_s2_check_active_and_certify_send(const int *, int, integertime, int *v, int *c, int *d)
{
    if(v) *v = 1;
    if(c) *c = 0;
    if(d) *d = 0;
    return 0;
}
void gpu_s2_propagate_outside_extent_after_fence(void) {}
void gpu_s2_cert_advance_time(integertime) {}
int  gpu_s2_cert_note_kicked_device(const int *, int) { return 0; }
int  gpu_s2_cert_note_kicked_host(const int *, int) { return 0; }
int  gpu_s2_cert_note_gas_vel_mutated_host(const int *, int) { return 0; }
void gpu_s2_cert_invalidate(void) {}
void gpu_s2_cert_release_all(void) {}

#endif /* GIZMO_S2_HALO_ELIGIBLE */
