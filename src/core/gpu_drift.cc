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
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../system/gpu_particles_arena.h"
#include "drift_particle_functions.h"
#include "kick_functions.h"
#ifdef TRANSPORT_SUBCYCLE
#include "../hydro/hydro_pair_types.h"
#include "transport_subcycle.h"
#endif

/* Device-visible copy of the drift and gravkick tables for this translation unit.
   Per-TU because a device symbol cannot be shared across TUs without relocatable
   device code; the allocate-and-fill policy is shared, in the arena. */
static double *drift_kick_table_dev_ = NULL;

/* Batch size, the same cap the cooling loop uses. What it buys is a bounded staging
   footprint: the helper holds this many compact structs on the host and again on the
   device while a call runs. Device stack depth is not the binding reason here -- the
   drift's equation-of-state call reads a cached composition rather than running
   cooling's iterative solve, so this chain is the shallower of the two, and a cap that
   is safe for cooling is safe for it. */
static const int GPU_DRIFT_BATCH_SIZE = 32768;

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

#if defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY && \
    (defined(RADTRANSFER) || defined(COSMIC_RAY_FLUID) || defined(GENERAL_RELATIVITY) || \
     defined(EOS_ELASTIC) || defined(MHD_NON_IDEAL_EVOLVED_FLUX))
#define GIZMO_DRIFT_USE_HBM_SLABS 1
#else
#define GIZMO_DRIFT_USE_HBM_SLABS 0
#endif

#if GIZMO_DRIFT_USE_HBM_SLABS
/* Chunked HBM slab streaming for heavy multi-field drift bodies under system-memory particle
 * storage (131k slots = ~380 MB transient HBM, allocated via gizmo_gpu_alloc_device and released
 * on return). Lightweight physics builds (e.g. FIRE-3 hydro/MHD, REG:60-76) touch only a small
 * fraction of P/CellP and are faster in-place over coherent C2C (~24-45 ns/part vs ~69 ns/part
 * full-struct HBM copy); multi-field physics (RT/CR/GR/elastic/non-ideal MHD, REG:142) touch broad
 * swaths of CellP and stall over strided C2C (~129 ns/part), where coalesced 16-byte HBM streaming
 * is ~1.7-2x faster. Dispatch is purely structural (physics flags + >=50% slab occupancy). */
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

/* Unified HBM-streamed slab drift under system-memory particle storage:
 * Given compacted `needs_data[0..n_need)` (distinct particle indices needing a drift), if
 * n_need >= DRIFT_HBM_MIN_N and n_need covers at least 50% of [min_i, max_i], partition into
 * contiguous DRIFT_HBM_SLAB_N slabs, stream P[lo..hi) into transient HBM via coalesced 16-byte
 * loads, detect the exact highest gas slot in each slab so DM/star slabs transfer zero CellP bytes
 * (while still covering grain-promoted gas at i >= N_gas), run unchanged drift_particle_impl in
 * HBM, and stream back with full error checking. Returns 1 if handled, 0 to fall back in-place. */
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
    if(span <= 0 || (long long) n_need * 2LL < span) {return 0;}   /* sparse: stay in-place O(n_need) */

    const int slab_n = (span < (long long) DRIFT_HBM_SLAB_N) ? (int) span : DRIFT_HBM_SLAB_N;
    const int n_slabs = (int) ((span + (long long) slab_n - 1LL) / (long long) slab_n);
    /* Callers supply distinct particle indices, so span == n_need guarantees [min_i, max_i] is
     * completely full and every slab can use the contiguous path without building local_idx. */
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
    const int has_gas_storage = (All.MaxPartGas > 0 && CellP != NULL) ? 1 : 0;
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

        /* Find the highest Type == 0 slot inside this slab so DM/star slabs skip CellP traffic
         * and never fault demand-zeroed tail CellP pages, while still covering promoted gas. */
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
        if(drift_batch_status_() != 0) {break;}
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
    gpu_particles_arena_invalidate();
    return 1;
}
#endif

/* Drift idx[0..n_idx) to time1 on the host, the way the callers did before this
   entry existed. Threaded because all four bulk sites already threaded their loops
   and routing through here must not quietly serialise them; the body acts on one
   particle with no pair coupling and no random draws, so the indices being distinct
   is the whole of the argument. */
static void drift_particles_host_(const int *idx, int n_idx, integertime time1)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_idx))
#endif
    for(int k = 0; k < n_idx; k++) {drift_particle(idx[k], time1);}
}

/* A null idx means the contiguous range [0, n_idx), which is what the full-drift
   site hands over: materialising an identity array there would be an extra
   allocation and an extra pass to say nothing. */
int drift_particles_batch(const int *idx, int n_idx, integertime time1,
                          int *out_drifted, int *out_n_drifted)
{
    if(out_n_drifted) {*out_n_drifted = 0;}
    if(n_idx <= 0) {return drift_batch_status_();}

    /* Compact to the particles that are not already at time1 via GizmoOrderedSelection,
       preserving ascending input order on any thread count without a full-n_idx scratch array.
       Both the tiny block-prefix allocation and the compacted output vector sit inside the
       try/catch so an OOM becomes controlled stop 7739 rather than an uncaught throw inside a
       collective-free window. */
    auto keep = [&](long k) -> bool {
        const int i = idx ? idx[k] : (int) k;
        return P[i].Ti_current != time1;
    };
    GizmoOrderedSelection sel;
    std::vector<int> needs_drift;
    try {
        const long n_kept = sel.count((long) n_idx, HOST_THREAD_BOOKKEEPING, keep);
        needs_drift.resize((size_t) n_kept);
        if(n_kept > 0) {
            int *dst = needs_drift.data();
            sel.fill(keep, [&](long k, long slot) -> int {
                dst[slot] = idx ? idx[k] : (int) k;
                return 0;
            });
        }
    } catch(const std::bad_alloc &) {
        printf("drift_particles_batch: task %d could not reserve the work list for %d particles\n", ThisTask, n_idx);
        fflush(stdout);
        gizmo_request_controlled_stop(7739, "drift_particles_batch: could not allocate its work list",
                                      __FILE__, __LINE__, __FUNCTION__);
        return drift_batch_status_();
    }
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

    /* Tiny-N and everything below the offload threshold stays exactly as it was. */
    if(!gizmo_gpu_offload_takes(GPU_OFFLOAD_DRIFT, n_need)) {
        drift_particles_host_(needs_drift.data(), n_need, time1);
        return drift_batch_status_();
    }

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
        if(drift_particles_hbm_slabs_(needs_drift.data(), n_need, time1, tables, eos_tables)) {
            return drift_batch_status_();
        }
#endif
        int *idx_dev = (int *) gizmo_gpu_alloc_shared_cached((size_t)n_need * sizeof(int), "drift_inplace_idx");
        if(!idx_dev) {   /* no shared memory for the index list: the particles still
                            have to be drifted, so the host loop takes them. */
            drift_particles_host_(needs_drift.data(), n_need, time1);
            return drift_batch_status_();
        }
#if defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY
        gizmo_gpu_place_shared_host(idx_dev, (size_t)n_need * sizeof(int), "drift_inplace_idx");
#endif
        memcpy(idx_dev, needs_drift.data(), (size_t)n_need * sizeof(int));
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
        gizmo_gpu_free_shared_cached(idx_dev);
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
           particle whose Ti_current has advanced while its fields have not. */
        particle_staging_scatter(&batch, P, CellP);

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

    gpu_particles_arena_invalidate();   /* host P/CellP scattered; arena stale */
    particle_staging_release(&batch);
    return drift_batch_status_();
}

/* ======================================================================================== */
/* ===== DEVICE KICKS (FIRST/SECOND HALF-STEP, PM LONG-RANGE, TRANSPORT SUBCYCLE) ========= */
/* ======================================================================================== */

static int *g_kick_active_dev = NULL;
static int  g_kick_active_cap = 0;

void gpu_kicks_release(void)
{
    if(g_kick_active_dev) {
        gizmo_gpu_free_device(g_kick_active_dev);
        g_kick_active_dev = NULL;
    }
    g_kick_active_cap = 0;
}

static int gpu_kicks_stage_indices_(const int *active_list, int n_active)
{
    if(n_active <= 0 || !active_list) {return 0;}
    if(n_active > g_kick_active_cap) {
        gpu_kicks_release();
        g_kick_active_dev = (int *) gizmo_gpu_alloc_device((size_t)n_active * sizeof(int), "gpu_kick_active");
        if(!g_kick_active_dev) {return 0;}
        g_kick_active_cap = n_active;
    }
    Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(active_list, (size_t)n_active);
    Kokkos::View<int *, Kokkos::DefaultExecutionSpace::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(g_kick_active_dev, (size_t)n_active);
    Kokkos::deep_copy(d_v, h_v);
    return 1;
}

struct KickTimeBinActiveCopy {
    int active[TIMEBINS];
};

int gpu_kicks_run(const int *active_list, int n_active, int mode)
{
#if defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY
    /* On coherent system-memory GPUs, host OpenMP over local DRAM outperforms both
     * strided C2C in-place kicks and full-struct HBM slab copies across FIRE/FIF. */
    (void)active_list; (void)n_active; (void)mode;
    return 0;
#else
    static const int GPU_KICK_MIN_N = 4096;
    if(n_active < GPU_KICK_MIN_N) {return 0;}
    if(gizmo_gpu_default_space_is_host()) {return 0;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return 0;}
    if(!Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible) {return 0;}

    GIZMO_GPU_ENSURE_ALL_FRESH();

    struct EosTableView eos_tables = eos_tables_view();
    struct DriftKickTableView tables;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables) != 0) {return 0;}

    KickTimeBinActiveCopy ktb = {};
    for(int b = 0; b < TIMEBINS; b++) {ktb.active[b] = TimeBinActive[b];}

    const int *kidx = NULL;
    if(active_list != NULL) {
        if(!gpu_kicks_stage_indices_(active_list, n_active)) {return 0;}
        kidx = g_kick_active_dev;
    }

    struct particle_data *kp = P;
    struct gas_cell_data *kc = CellP;
    const int kmode = mode;

    Kokkos::parallel_for(
        (kmode == 0) ? "gpu_kick_first_half" : "gpu_kick_second_half",
        Kokkos::RangePolicy<int>(0, n_active),
        KOKKOS_LAMBDA(int k) {
            const int i = kidx ? kidx[k] : k;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            if(!(ktb.active[kp[i].TimeBin] || kp[i].Type == 0)) {return;}
#endif
            if(kp[i].Mass <= 0) {return;}
            const integertime ti_step = kp[i].integertime_step();
            const integertime tstart = (kmode == 0) ? kp[i].Ti_begstep : (kp[i].Ti_begstep + ti_step / 2);
            const integertime tend   = (kmode == 0) ? (kp[i].Ti_begstep + ti_step / 2) : (kp[i].Ti_begstep + ti_step);
            do_the_kick_impl(i, tstart, tend, kp[i].Ti_current, kmode, kp, kc, ktb.active, &tables, &eos_tables);
            if(kmode != 0) {
                set_predicted_quantities_for_extra_physics_impl(i, kp, kc, &eos_tables);
            }
        });
    Kokkos::fence("gpu_kicks_done");
    gizmo_gpu_check_last_error((kmode == 0) ? "gpu_kick_first_half" : "gpu_kick_second_half", n_active, 0);
    return 1;
#endif
}

#ifdef PMGRID
int gpu_pm_kick_run(int n_part, double dt_gravkick)
{
#if defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY
    (void)n_part; (void)dt_gravkick;
    return 0;
#else
    static const int GPU_PM_KICK_MIN_N = 16384;
    if(n_part < GPU_PM_KICK_MIN_N) {return 0;}
    if(gizmo_gpu_default_space_is_host()) {return 0;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return 0;}
    if(!Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible) {return 0;}

    struct particle_data *kp = P;
    const double kdt = dt_gravkick;
    Kokkos::parallel_for(
        "gpu_pm_kick",
        Kokkos::RangePolicy<int>(0, n_part),
        KOKKOS_LAMBDA(int i) {
            if(kp[i].Mass > 0) {
                const Vec3<double> dvel = kp[i].GravPM * kdt;
                kp[i].Vel += dvel;
                kp[i].dp += dvel * kp[i].Mass;
            }
        });
    Kokkos::fence("gpu_pm_kick_done");
    gizmo_gpu_check_last_error("gpu_pm_kick", n_part, 0);
    return 1;
#endif
}
#else
int gpu_pm_kick_run(int n_part, double dt_gravkick)
{
    (void)n_part; (void)dt_gravkick;
    return 0;
}
#endif

#ifdef TRANSPORT_SUBCYCLE
int transport_subcycle_kick_gpu(const int *active_indices_host, int n_act, double sub_frac,
                                const struct transport_level_rows *levels, int use_levels)
{
#if defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY
    (void)active_indices_host; (void)n_act; (void)sub_frac; (void)levels; (void)use_levels;
    return 0;
#else
    static const int GPU_TSUB_KICK_MIN_N = 4096;
    if(n_act < GPU_TSUB_KICK_MIN_N || !active_indices_host) {return 0;}
    if(gizmo_gpu_default_space_is_host()) {return 0;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return 0;}
    if(!Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible) {return 0;}

    GIZMO_GPU_ENSURE_ALL_FRESH();
    if(!gpu_kicks_stage_indices_(active_indices_host, n_act)) {return 0;}

    const int *kidx = g_kick_active_dev;
    struct particle_data *kp = P;
    struct gas_cell_data *kc = CellP;
    const double ksub_frac = sub_frac;
    const struct transport_level_rows klevels = levels ? *levels : transport_level_rows{0, 1, {0}};
    const int kuse_levels = use_levels;

    Kokkos::parallel_for(
        "gpu_transport_subcycle_kick",
        Kokkos::RangePolicy<int>(0, n_act),
        KOKKOS_LAMBDA(int aa) {
            const int i = kidx[aa];
            if(kp[i].Type != 0 || kp[i].Mass <= 0) {return;}
            const int span = kuse_levels ? transport_level_span_of_row(klevels, aa) : 1;
            const double sub_dt = get_particle_timestep_in_physical(i, kp) * ksub_frac;
            if(sub_dt <= 0) {return;}

#ifdef RADTRANSFER
            rt_update_driftkick(i, sub_dt * span, 0, kp, kc);
            rt_eddington_update_calculation(i, kp, kc);
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {kc[i].Rad_Kappa[kf] = rt_kappa(i, kf, kp, kc);}
#elif defined(RT_INFRARED)
            kc[i].Rad_Kappa[RT_FREQ_BIN_INFRARED] = rt_kappa(i, RT_FREQ_BIN_INFRARED, kp, kc);
#endif
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                kc[i].Rad_E_gamma_Pred[kf] = kc[i].Rad_E_gamma[kf];
#ifdef RT_EVOLVE_FLUX
                kc[i].Rad_Flux_Pred[kf] = kc[i].Rad_Flux[kf];
#endif
#ifdef RT_EVOLVE_INTENSITIES
                for(int ka = 0; ka < N_RT_INTENSITY_BINS; ka++) {
                    kc[i].Rad_Intensity_Pred[kf][ka] = kc[i].Rad_Intensity[kf][ka];
                }
#endif
            }
#endif

#ifdef COSMIC_RAY_FLUID
            for(int s_cov = 0; s_cov < span; s_cov++) {
                CosmicRay_Update_DriftKick(i, sub_dt, 0, kp, kc);
                for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
                    kc[i].CosmicRayEnergyPred[kb] = kc[i].CosmicRayEnergy[kb];
                    kc[i].CosmicRayFluxPred[kb] = kc[i].CosmicRayFlux[kb];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                    for(int kAlf = 0; kAlf < 2; kAlf++) {
                        kc[i].CosmicRayAlfvenEnergyPred[kb][kAlf] = kc[i].CosmicRayAlfvenEnergy[kb][kAlf];
                    }
#endif
                }
            }
#endif
        });
    Kokkos::fence("gpu_transport_subcycle_kick_done");
    gizmo_gpu_check_last_error("gpu_transport_subcycle_kick", n_act, 0);
    return 1;
#endif
}
#endif
