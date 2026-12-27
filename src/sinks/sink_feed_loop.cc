/* sinks/sink_feed_loop.cc — host-only hooks for SinkFeedSpec.
 *
 * KOKKOS_INLINE_FUNCTION hooks (load_active, load_neighbor, pair_kernel,
 * zero_accum) and the inline pair body (sink_feed_pair_kernel) live in
 * sink_feed_loop.h so they inline from device kernels (Mode A) and host
 * walkers (Mode B). This translation unit holds host-only hooks: per-active
 * radius, per-call scalars capture (with sink_feed-unique RNG shift),
 * populate/cleanup_device_context (UVM staging for per-active
 * SinkFeedLocalIn), apply_active_writeback, merge_accum, and the
 * ghost-writeback manifest + lifecycle hooks.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"  /* MUST precede allvars.h: installs device-pass `#define All AllDeviceMirror` redirect before cell_data.h is parsed */
#include "../declarations/allvars.h"
#include "../declarations/gpu_numeric_macros.h"
#include "../declarations/gpu_error_check.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"               /* MUST precede sink_feed_loop.h */
#include "../mesh/ghost_writeback.h"      /* scaffold + detector */
#include "../mesh/ghost_writeback_ops.h"  /* manifest macros */
#include "../mesh/ghost_symlist_lifecycle.h"
#include "sink_feed_loop.h"

#ifdef SINK_PARTICLES

/* ============================================================================
 * BOUNDED SWALLOWID DIRTY TRACKER + PERSISTENT SINK_FEED CONTEXT POOL
 * Records every local particle slot whose SwallowID is raised by sink_feed
 * (Mode A device, Mode-B device eval, Mode-B host local/remote, and Mode-A
 * ghost writeback apply) plus a 1-bit flag when any Type-5 sink is claimed.
 * On discrete non-coherent GPUs, separates plain-host and DeviceSpace/PinnedHost
 * dirty trackers + persistent DeviceSpace/PinnedHost per_active_local staging
 * (eliminating per-call UVM alloc/hipFree syncs and HMM XNACK faults).
 * ========================================================================== */
namespace {
constexpr int kSinkSwallowDirtyCap = 4096;
constexpr size_t kSinkCtxPoolRetainCapBytes = 16ULL * 1024ULL * 1024ULL;

/* Legacy SharedSpace tracker (used on coherent APUs & host-only Kokkos backends). */
int *g_swallow_dirty_idx = nullptr;
int *g_swallow_dirty_hdr = nullptr;   /* [0]=count, [1]=overflow, [2]=type5_claimed */

/* Discrete non-coherent GPU split tracker: pure host + pure DeviceSpace + PinnedHost staging. */
int *g_swallow_dirty_idx_dev = nullptr; /* sized 2*kSinkSwallowDirtyCap: [0..n_dev) device, [n_dev..n_dev+n_host) host stage */
int *g_swallow_dirty_idx_pin = nullptr; /* sized kSinkSwallowDirtyCap: async H2D stage for host-recorded indices */
int *g_swallow_dirty_hdr_dev = nullptr;
int *g_swallow_dirty_hdr_pin = nullptr;
int  g_swallow_dirty_idx_host[kSinkSwallowDirtyCap];
int  g_swallow_dirty_hdr_host[3] = {0, 0, 0};
int  g_swallow_dev_hdr_mirror[3] = {0, 0, 0};
bool g_swallow_using_discrete    = false;
bool g_swallow_dev_used_step     = false;
bool g_swallow_tracker_armed     = false;

/* Persistent DeviceSpace + PinnedHost staging for SinkFeedLocalIn on discrete GPUs. */
SinkFeedLocalIn *g_sf_local_dev         = nullptr;
SinkFeedLocalIn *g_sf_local_pin         = nullptr;
size_t           g_sf_local_cap         = 0;
bool             g_sf_local_in_use      = false;
bool             g_sf_local_h2d_pending = false;

bool sink_feed_discrete_hbm(void)
{
    return !gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent();
}

void sink_feed_release_local_pool(void)
{
    if(g_sf_local_dev || g_sf_local_pin) {
        try { Kokkos::DefaultExecutionSpace().fence("sf_local_pool_release"); } catch(...) {}
        if(g_sf_local_dev) {
            gizmo_gpu_free_device_unfenced(g_sf_local_dev);
            g_sf_local_dev = nullptr;
        }
        if(g_sf_local_pin) {
            gizmo_gpu_free_pinned_host(g_sf_local_pin);
            gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)(g_sf_local_cap * sizeof(SinkFeedLocalIn)));
            g_sf_local_pin = nullptr;
        }
        g_sf_local_cap = 0;
    }
    g_sf_local_in_use = false;
    g_sf_local_h2d_pending = false;
}

bool sink_feed_ensure_local_pool(size_t need)
{
    if(need == 0) {return true;}
    if(g_sf_local_dev && g_sf_local_pin && g_sf_local_cap >= need) {return true;}
    const size_t cap = std::max(need, g_sf_local_cap ? (g_sf_local_cap * 2u) : (size_t)64u);
    const size_t bytes = cap * sizeof(SinkFeedLocalIn);
    SinkFeedLocalIn *new_dev = (SinkFeedLocalIn *)gizmo_gpu_alloc_device(bytes, "sf_local_dev");
    if(!new_dev) {return false;}
    SinkFeedLocalIn *new_pin = (SinkFeedLocalIn *)gizmo_gpu_alloc_pinned_host(bytes, "sf_local_pin");
    if(!new_pin) {
        gizmo_gpu_free_device_unfenced(new_dev);
        return false;
    }
    gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, (long long)bytes);
    sink_feed_release_local_pool();
    g_sf_local_dev = new_dev;
    g_sf_local_pin = new_pin;
    g_sf_local_cap = cap;
    return true;
}

bool sink_feed_ensure_swallow_tracker(void)
{
    if(sink_feed_discrete_hbm()) {
        if(g_swallow_dirty_idx_dev && g_swallow_dirty_idx_pin &&
           g_swallow_dirty_hdr_dev && g_swallow_dirty_hdr_pin) {
            g_swallow_using_discrete = true;
            return true;
        }
        if(!g_swallow_dirty_idx_dev) {
            g_swallow_dirty_idx_dev = (int *)gizmo_gpu_alloc_device((size_t)(2 * kSinkSwallowDirtyCap) * sizeof(int), "sink_swallow_dirty_idx_dev");
        }
        if(!g_swallow_dirty_idx_pin) {
            g_swallow_dirty_idx_pin = (int *)gizmo_gpu_alloc_pinned_host((size_t)kSinkSwallowDirtyCap * sizeof(int), "sink_swallow_dirty_idx_pin");
            if(g_swallow_dirty_idx_pin) {
                gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, (long long)((size_t)kSinkSwallowDirtyCap * sizeof(int)));
            }
        }
        if(!g_swallow_dirty_hdr_dev) {
            g_swallow_dirty_hdr_dev = (int *)gizmo_gpu_alloc_device(3u * sizeof(int), "sink_swallow_dirty_hdr_dev");
        }
        if(!g_swallow_dirty_hdr_pin) {
            g_swallow_dirty_hdr_pin = (int *)gizmo_gpu_alloc_pinned_host(3u * sizeof(int), "sink_swallow_dirty_hdr_pin");
            if(g_swallow_dirty_hdr_pin) {
                gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, (long long)(3u * sizeof(int)));
            }
        }
        if(g_swallow_dirty_idx_dev && g_swallow_dirty_idx_pin &&
           g_swallow_dirty_hdr_dev && g_swallow_dirty_hdr_pin) {
            g_swallow_using_discrete = true;
            return true;
        }
        if(g_swallow_dirty_idx_dev) {gizmo_gpu_free_device_unfenced(g_swallow_dirty_idx_dev); g_swallow_dirty_idx_dev = nullptr;}
        if(g_swallow_dirty_idx_pin) {
            gizmo_gpu_free_pinned_host(g_swallow_dirty_idx_pin);
            gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)((size_t)kSinkSwallowDirtyCap * sizeof(int)));
            g_swallow_dirty_idx_pin = nullptr;
        }
        if(g_swallow_dirty_hdr_dev) {gizmo_gpu_free_device_unfenced(g_swallow_dirty_hdr_dev); g_swallow_dirty_hdr_dev = nullptr;}
        if(g_swallow_dirty_hdr_pin) {
            gizmo_gpu_free_pinned_host(g_swallow_dirty_hdr_pin);
            gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)(3u * sizeof(int)));
            g_swallow_dirty_hdr_pin = nullptr;
        }
        g_swallow_using_discrete = false;
        return false;
    }
    g_swallow_using_discrete = false;
    if(g_swallow_dirty_idx && g_swallow_dirty_hdr) {return true;}
    if(!g_swallow_dirty_idx) {
        g_swallow_dirty_idx = (int *)gizmo_gpu_alloc_shared((size_t)kSinkSwallowDirtyCap * sizeof(int), "sink_swallow_dirty_idx");
    }
    if(!g_swallow_dirty_hdr) {
        g_swallow_dirty_hdr = (int *)gizmo_gpu_alloc_shared(3u * sizeof(int), "sink_swallow_dirty_hdr");
    }
    if(!g_swallow_dirty_idx || !g_swallow_dirty_hdr) {
        if(g_swallow_dirty_idx) {gizmo_gpu_free_shared(g_swallow_dirty_idx); g_swallow_dirty_idx = nullptr;}
        if(g_swallow_dirty_hdr) {gizmo_gpu_free_shared(g_swallow_dirty_hdr); g_swallow_dirty_hdr = nullptr;}
        return false;
    }
    return true;
}

/* Called only from the serial ghost-writeback apply loop (ghost_writeback.cc);
 * atomic update still protects against any future concurrent caller. */
void sink_feed_record_swallow_dirty_host(int home_idx, bool is_type5)
{
    if(!g_swallow_tracker_armed) {return;}
    if(g_swallow_using_discrete) {
        const int slot = Kokkos::atomic_fetch_add(&g_swallow_dirty_hdr_host[0], 1);
        if(slot >= 0 && slot < kSinkSwallowDirtyCap) {
            g_swallow_dirty_idx_host[slot] = home_idx;
        } else {
            Kokkos::atomic_store(&g_swallow_dirty_hdr_host[1], 1);
        }
        if(is_type5) {Kokkos::atomic_store(&g_swallow_dirty_hdr_host[2], 1);}
        return;
    }
    if(!g_swallow_dirty_hdr) {return;}
    const int slot = Kokkos::atomic_fetch_add(&g_swallow_dirty_hdr[0], 1);
    if(slot >= 0 && slot < kSinkSwallowDirtyCap && g_swallow_dirty_idx) {
        g_swallow_dirty_idx[slot] = home_idx;
    } else {
        Kokkos::atomic_store(&g_swallow_dirty_hdr[1], 1);
    }
    if(is_type5) {Kokkos::atomic_store(&g_swallow_dirty_hdr[2], 1);}
}
} // namespace

void sink_feed_reset_swallow_tracker(void)
{
    g_swallow_dirty_hdr_host[0] = 0;
    g_swallow_dirty_hdr_host[1] = 0;
    g_swallow_dirty_hdr_host[2] = 0;
    g_swallow_dev_hdr_mirror[0] = 0;
    g_swallow_dev_hdr_mirror[1] = 0;
    g_swallow_dev_hdr_mirror[2] = 0;
    g_swallow_dev_used_step     = false;
    if(sink_feed_ensure_swallow_tracker()) {
        if(g_swallow_using_discrete) {
            g_swallow_dirty_hdr_pin[0] = 0;
            g_swallow_dirty_hdr_pin[1] = 0;
            g_swallow_dirty_hdr_pin[2] = 0;
            try {
                const Kokkos::DefaultExecutionSpace exec;
                Kokkos::deep_copy(
                    exec,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        g_swallow_dirty_hdr_dev, 3u),
                    Kokkos::View<const int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        g_swallow_dirty_hdr_pin, 3u));
                g_swallow_tracker_armed = true;
            } catch(...) {
                g_swallow_tracker_armed = false;
            }
        } else {
            g_swallow_dirty_hdr[0] = 0;
            g_swallow_dirty_hdr[1] = 0;
            g_swallow_dirty_hdr[2] = 0;
            g_swallow_tracker_armed = true;
        }
    } else {
        g_swallow_tracker_armed = false;
    }
}

bool sink_feed_swallow_tracker_type5_or_overflow(void)
{
    if(!g_swallow_tracker_armed) {return true;}
    if(g_swallow_using_discrete) {
        return (g_swallow_dirty_hdr_host[1] != 0) || (g_swallow_dirty_hdr_host[2] != 0)
            || (g_swallow_dev_hdr_mirror[1] != 0) || (g_swallow_dev_hdr_mirror[2] != 0);
    }
    if(!g_swallow_dirty_hdr) {return true;}
    return (g_swallow_dirty_hdr[1] != 0) || (g_swallow_dirty_hdr[2] != 0);
}

int sink_feed_clear_tracked_swallow_ids(void)
{
    if(!g_swallow_tracker_armed || !P) {return 0;}
    const int n_part = NumPart;
    if(g_swallow_using_discrete) {
        if(g_swallow_dirty_hdr_host[1] != 0 || g_swallow_dev_hdr_mirror[1] != 0) {return 0;}
        const int n_host = g_swallow_dirty_hdr_host[0];
        const int n_dev  = g_swallow_dev_hdr_mirror[0];
        if(n_host < 0 || n_host > kSinkSwallowDirtyCap || n_dev < 0 || n_dev > kSinkSwallowDirtyCap) {return 0;}
        if(n_dev == 0 && n_host == 0) {return 1;}
        const bool dev_res = gizmo_particle_storage_is_device_resident();
        const int n_gpu = dev_res ? (n_dev + n_host) : n_dev;
        if(n_gpu > 0) {
            if(!g_swallow_dirty_idx_dev) {return 0;}
            const Kokkos::DefaultExecutionSpace exec;
            struct particle_data *kp = P;
            const int *d_idx = g_swallow_dirty_idx_dev;
            try {
                if(dev_res && n_host > 0) {
                    if(!g_swallow_dirty_idx_pin) {return 0;}
                    std::memcpy(g_swallow_dirty_idx_pin, g_swallow_dirty_idx_host, (size_t)n_host * sizeof(int));
                    Kokkos::deep_copy(
                        exec,
                        Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            g_swallow_dirty_idx_dev + n_dev, (size_t)n_host),
                        Kokkos::View<const int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            g_swallow_dirty_idx_pin, (size_t)n_host));
                }
                Kokkos::parallel_for("sink_swallow_clear_dirty_dev", Kokkos::RangePolicy<>(exec, 0, n_gpu),
                    KOKKOS_LAMBDA(const int k) {
                        const int idx = d_idx[k];
                        if(idx >= 0 && idx < n_part) {kp[idx].SwallowID = 0;}
                    });
                exec.fence("sink_swallow_clear_dirty_dev");
                if(gizmo_gpu_check_last_error("sink_swallow_clear_dirty_dev", n_gpu, 0) != 0) {return 0;}
            } catch(...) {
                try { exec.fence("sink_swallow_clear_dirty_dev_err"); } catch(...) {}
                return 0;
            }
        }
        if(!dev_res) {
            for(int k = 0; k < n_host; ++k) {
                const int idx = g_swallow_dirty_idx_host[k];
                if(idx >= 0 && idx < n_part) {P[idx].SwallowID = 0;}
            }
        }
        return 1;
    }
    if(!g_swallow_dirty_hdr || g_swallow_dirty_hdr[1] != 0) {return 0;}
    const int n_dirty = g_swallow_dirty_hdr[0];
    if(n_dirty < 0 || n_dirty > kSinkSwallowDirtyCap) {return 0;}
    if(n_dirty == 0) {return 1;}
    if(!g_swallow_dirty_idx) {return 0;}
    constexpr bool shared_accessible =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible;
    if(shared_accessible && gizmo_particle_storage_is_device_resident() && !gizmo_gpu_is_host_backend()) {
        const Kokkos::DefaultExecutionSpace exec;
        struct particle_data *kp = P;
        const int *d_idx = g_swallow_dirty_idx;
        try {
            Kokkos::parallel_for("sink_swallow_clear_dirty", Kokkos::RangePolicy<>(exec, 0, n_dirty),
                KOKKOS_LAMBDA(const int k) {
                    const int idx = d_idx[k];
                    if(idx >= 0 && idx < n_part) {kp[idx].SwallowID = 0;}
                });
            exec.fence("sink_swallow_clear_dirty");
            if(gizmo_gpu_check_last_error("sink_swallow_clear_dirty", n_dirty, 0) != 0) {return 0;}
            return 1;
        } catch(...) {
            try { exec.fence("sink_swallow_clear_dirty_err"); } catch(...) {}
            return 0;
        }
    }
    for(int k = 0; k < n_dirty; ++k) {
        const int idx = g_swallow_dirty_idx[k];
        if(idx >= 0 && idx < n_part) {P[idx].SwallowID = 0;}
    }
    return 1;
}

void sink_feed_release_swallow_tracker(void)
{
    g_swallow_tracker_armed  = false;
    g_swallow_using_discrete = false;
    g_swallow_dev_used_step  = false;
    sink_feed_release_local_pool();
    if(g_swallow_dirty_idx_dev || g_swallow_dirty_idx_pin || g_swallow_dirty_hdr_dev || g_swallow_dirty_hdr_pin ||
       g_swallow_dirty_idx || g_swallow_dirty_hdr) {
        try { Kokkos::DefaultExecutionSpace().fence("sink_swallow_tracker_release"); } catch(...) {}
    }
    if(g_swallow_dirty_idx_dev) {
        gizmo_gpu_free_device_unfenced(g_swallow_dirty_idx_dev);
        g_swallow_dirty_idx_dev = nullptr;
    }
    if(g_swallow_dirty_idx_pin) {
        gizmo_gpu_free_pinned_host(g_swallow_dirty_idx_pin);
        gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)((size_t)kSinkSwallowDirtyCap * sizeof(int)));
        g_swallow_dirty_idx_pin = nullptr;
    }
    if(g_swallow_dirty_hdr_dev) {
        gizmo_gpu_free_device_unfenced(g_swallow_dirty_hdr_dev);
        g_swallow_dirty_hdr_dev = nullptr;
    }
    if(g_swallow_dirty_hdr_pin) {
        gizmo_gpu_free_pinned_host(g_swallow_dirty_hdr_pin);
        gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)(3u * sizeof(int)));
        g_swallow_dirty_hdr_pin = nullptr;
    }
    if(g_swallow_dirty_idx) {
        gizmo_gpu_free_shared(g_swallow_dirty_idx);
        g_swallow_dirty_idx = nullptr;
    }
    if(g_swallow_dirty_hdr) {
        gizmo_gpu_free_shared(g_swallow_dirty_hdr);
        g_swallow_dirty_hdr = nullptr;
    }
    sink_swk_release_ctx_pool();
    sink_env2_release_ctx_pool();
}

/* ============================================================================
 * ACTIVE PREDICATE
 * sink_isactive plus a TimeBin guard.
 * ========================================================================== */

int sink_feed_is_active(int i)
{
    /* The same predicate sink_start() used to assign P[i].IndexMapToTempStruc and size
       SinkTempInfo (sink_isactive: Type 5, mass, kernel, and under SINK_INTERACT_ON_GAS_TIMESTEP
       a density pass this step). A sink active here but skipped there carries a stale index
       and reads/writes SinkTempInfo out of bounds. */
    if(!sink_isactive(i)) return 0;
    if(P[i].TimeBin < 0) return 0;
    return 1;
}

/* ============================================================================
 * PHYSICS HOOKS
 * ========================================================================== */

double SinkFeedSpec::search_radius(const neighbor_loop_args& args,
                                    int /*active_slot*/, int i)
{
    return (double)args.P[i].KernelRadius;
}

/* Per-call scalars, including the event time of the stochastic draws. */
SinkFeedSpec::CallScalars
SinkFeedSpec::populate_call_scalars(const neighbor_loop_args& /*args*/)
{
    /* Uses nlr_host_all_ptr() for explicit host-snapshot intent. The
     * redirect is device-pass-only, so bare All.* in this host
     * hook would also be correct; the accessor documents that these reads
     * run on the host pass. */
    const struct global_data_all_processes *h = nlr_host_all_ptr();
    CallScalars scalars;
    scalars.common                 = nlr_common_scalars_from_all();
    scalars.sink_radius_grav       = SinkParticle_GravityKernelRadius;
#if defined(SINK_WIND_KICK) || defined(SINK_WIND_SPAWN)
    scalars.sink_accreted_fraction = h->Sink_accreted_fraction;
#else
    scalars.sink_accreted_fraction = 0.0;  /* All.Sink_accreted_fraction only exists under
                                              SINK_WIND_KICK || SINK_WIND_SPAWN; pair-body
                                              readers are all under matching #ifdefs, so the
                                              fallback value is never observed. */
#endif
#if defined(SINK_WIND_SPAWN) && !defined(SINGLE_STAR_SINK_DYNAMICS)
    scalars.spawned_wind_cell_id = h->SpawnedWindCellID;
#endif
    scalars.rng_ti                 = (uint64_t)h->Ti_Current;
    return scalars;
}

/* Copy AccumData into args.aux->per_active_accum[active_slot]. The caller
 * (sinks/sink_feed.cc::sink_feed_loop) reads per_active_accum after the
 * runner returns and applies physics-specific reductions (SinkTempInfo
 * additive scatter, P[i] potential-min pair) via the caller-side scatter
 * manifest. */
void SinkFeedSpec::apply_active_writeback(const neighbor_loop_args& args,
                                           int active_slot, int /*i*/,
                                           const AccumData& accum)
{
    g_sf_local_h2d_pending = false;
    Aux *aux = nlr_aux<SinkFeedSpec>(args);
    aux->per_active_accum[active_slot] = accum;
}


/* ============================================================================
 * DEVICE CONTEXT LIFECYCLE
 *
 * populate_device_context allocates a UVM array of SinkFeedLocalIn[N] and
 * copies in from args.aux->host_locals (which the caller fills on host
 * before run_neighbor_loop using sink_feed_local_fill semantics). Device-
 * side load_active reads dctx.per_active_local[aa].
 *
 * cleanup_device_context frees the UVM. Runs unconditionally via
 * NlrDeviceContextCleanupGuard at runner exit (any path — Mode A,
 * Mode B local, Mode B remote).
 * ========================================================================== */

void SinkFeedSpec::populate_device_context(const neighbor_loop_args& args,
                                            DeviceContext& ctx)
{
    /* Null all UVM pointers BEFORE any early-return so cleanup is safe on
     * every path. */
    ctx.per_active_local  = nullptr;
    ctx.swallow_dirty_idx = nullptr;
    ctx.swallow_dirty_hdr = nullptr;
    ctx.swallow_dirty_cap = 0;
    const int n_loc = ghost_get_num_local();
    ctx.swallow_num_local = (n_loc > 0) ? n_loc : NumPart;
    const bool valid_p = (args.P == nullptr || args.P == P);
    if(valid_p && g_swallow_tracker_armed) {
        if(g_swallow_using_discrete) {
            if(ctx.host_only) {
                ctx.swallow_dirty_idx = g_swallow_dirty_idx_host;
                ctx.swallow_dirty_hdr = g_swallow_dirty_hdr_host;
                ctx.swallow_dirty_cap = kSinkSwallowDirtyCap;
            } else if(g_swallow_dirty_idx_dev && g_swallow_dirty_hdr_dev) {
                ctx.swallow_dirty_idx = g_swallow_dirty_idx_dev;
                ctx.swallow_dirty_hdr = g_swallow_dirty_hdr_dev;
                ctx.swallow_dirty_cap = kSinkSwallowDirtyCap;
                g_swallow_dev_used_step = true;
            } else {
                g_swallow_dirty_hdr_host[1] = 1;
            }
        } else if(g_swallow_dirty_idx && g_swallow_dirty_hdr) {
            ctx.swallow_dirty_idx = g_swallow_dirty_idx;
            ctx.swallow_dirty_hdr = g_swallow_dirty_hdr;
            ctx.swallow_dirty_cap = kSinkSwallowDirtyCap;
        }
    } else if(g_swallow_using_discrete) {
        g_swallow_dirty_hdr_host[1] = 1;
    } else if(g_swallow_dirty_hdr) {
        g_swallow_dirty_hdr[1] = 1;
    }
#ifdef SINGLE_STAR_MERGE_AWAY_CLOSE_BINARIES
    ctx.binary_merge_eligible = nullptr;
#endif

    Aux *aux = nlr_aux<SinkFeedSpec>(args);
    const int N = args.num_active;
    if(N > 0) {
        if(ctx.host_only) {
            /* Mode B host path: read host_locals directly with zero UVM alloc/cudaFree. */
            ctx.per_active_local = aux->host_locals;
        } else if(sink_feed_discrete_hbm() && !g_sf_local_in_use) {
            bool staged = false;
            if(sink_feed_ensure_local_pool((size_t)N)) {
                try {
                    const Kokkos::DefaultExecutionSpace exec;
                    if(g_sf_local_h2d_pending) {
                        exec.fence("sf_local_h2d_prev");
                        g_sf_local_h2d_pending = false;
                    }
                    std::memcpy(g_sf_local_pin, aux->host_locals, (size_t)N * sizeof(SinkFeedLocalIn));
                    Kokkos::deep_copy(
                        exec,
                        Kokkos::View<SinkFeedLocalIn*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            g_sf_local_dev, (size_t)N),
                        Kokkos::View<const SinkFeedLocalIn*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            g_sf_local_pin, (size_t)N));
                    g_sf_local_h2d_pending = true;
                    g_sf_local_in_use = true;
                    ctx.per_active_local = g_sf_local_dev;
                    staged = true;
                } catch(...) {
                    staged = false;
                }
            }
            if(!staged) {
                ctx.populate_failed = 1;
                g_swallow_dirty_hdr_host[1] = 1;
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "sink feedback: could not stage %d active sinks (%.1f MB); "
                         "no accretion or feedback is applied",
                         N, (double)((size_t) N * sizeof(SinkFeedLocalIn)) / (1024.0 * 1024.0));
                gizmo_request_controlled_stop(7730, msg, __FILE__, __LINE__, __FUNCTION__);
                return;
            }
        } else {
            SinkFeedLocalIn *uvm = (SinkFeedLocalIn *)
                gizmo_gpu_alloc_shared((size_t) N * sizeof(SinkFeedLocalIn), NULL);
            if(!uvm) {
                ctx.populate_failed = 1;
                if(g_swallow_dirty_hdr) {g_swallow_dirty_hdr[1] = 1;}
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "sink feedback: could not stage %d active sinks (%.1f MB); "
                         "no accretion or feedback is applied",
                         N, (double)((size_t) N * sizeof(SinkFeedLocalIn)) / (1024.0 * 1024.0));
                gizmo_request_controlled_stop(7730, msg, __FILE__, __LINE__, __FUNCTION__);
                return;
            }
            std::memcpy(uvm, aux->host_locals, N * sizeof(SinkFeedLocalIn));
            ctx.per_active_local = uvm;
        }
    }

#ifdef SINGLE_STAR_MERGE_AWAY_CLOSE_BINARIES
    /* Host-only Mode B evaluates is_star_eligible_for_binary_merge_away(j) inline
     * in load_neighbor for Type==5 candidates (O(N_sink_cands) instead of O(NumPart)).
     * Device paths stage the eligibility byte array in parallel. */
    if(!ctx.host_only) {
        const int n_total = ctx.num_total;
        if(n_total > 0) {
            unsigned char *elig = (unsigned char *)
                gizmo_gpu_alloc_shared((size_t) n_total * sizeof(unsigned char), NULL);
            if(!elig) {
                ctx.populate_failed = 1;
                if(g_swallow_using_discrete) {g_swallow_dirty_hdr_host[1] = 1;}
                else if(g_swallow_dirty_hdr) {g_swallow_dirty_hdr[1] = 1;}
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "sink feedback: could not stage the binary-merge eligibility "
                         "flags for %d particles (%.1f MB)",
                         n_total, (double) n_total / (1024.0 * 1024.0));
                gizmo_request_controlled_stop(7730, msg, __FILE__, __LINE__, __FUNCTION__);
                return;
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n_total))
#endif
            for(int j = 0; j < n_total; j++) {
                elig[j] = (P[j].Type == 5
                           && is_star_eligible_for_binary_merge_away(j)) ? 1 : 0;
            }
            ctx.binary_merge_eligible = elig;
        }
    }
#endif
}

void SinkFeedSpec::cleanup_device_context(const neighbor_loop_args& /*args*/,
                                           DeviceContext& ctx)
{
    /* Sync cumulative device swallow header mirror back to host before SinkStage::Swallow. */
    if(!ctx.host_only && g_swallow_using_discrete && g_swallow_dev_used_step &&
       g_swallow_dirty_hdr_dev && g_swallow_dirty_hdr_pin) {
        try {
            const Kokkos::DefaultExecutionSpace exec;
            Kokkos::deep_copy(
                exec,
                Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    g_swallow_dirty_hdr_pin, 3u),
                Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    g_swallow_dirty_hdr_dev, 3u));
            exec.fence("sf_swallow_hdr_d2h");
            g_sf_local_h2d_pending = false;
            /* Overwrite mirror (never add) because device header accumulates across calls in a step. */
            g_swallow_dev_hdr_mirror[0] = g_swallow_dirty_hdr_pin[0];
            g_swallow_dev_hdr_mirror[1] = g_swallow_dirty_hdr_pin[1];
            g_swallow_dev_hdr_mirror[2] = g_swallow_dirty_hdr_pin[2];
        } catch(...) {
            g_swallow_dirty_hdr_host[1] = 1;
        }
    }
    /* Free only non-pooled device-staged allocations; host_only aliases aux->host_locals,
     * and discrete HBM uses persistent g_sf_local_dev (trimmed if oversized). */
    if(ctx.per_active_local) {
        if(!ctx.host_only) {
            if(ctx.per_active_local == g_sf_local_dev) {
                g_sf_local_in_use = false;
            } else {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(
                    const_cast<SinkFeedLocalIn *>(ctx.per_active_local));
            }
        }
        ctx.per_active_local = nullptr;
    }
    if(!g_sf_local_in_use && g_sf_local_cap * sizeof(SinkFeedLocalIn) > kSinkCtxPoolRetainCapBytes) {
        sink_feed_release_local_pool();
    }
#ifdef SINGLE_STAR_MERGE_AWAY_CLOSE_BINARIES
    if(ctx.binary_merge_eligible) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(
            const_cast<unsigned char *>(ctx.binary_merge_eligible));
        ctx.binary_merge_eligible = nullptr;
    }
#endif
}

/* ============================================================================
 * IMPORTED-GHOST LIFECYCLE
 *
 * Two channels: write detector + ghost writeback. Runner gates each pair
 * on (a) the corresponding `uses_*` trait being true AND (b)
 * nlr_path_uses_imported_ghosts(plan.path) being true.
 *
 *   - Mode A: detector_begin -> writeback_begin -> kernel ->
 *             writeback_end -> detector_end.  bundle end performs
 *             the snapshot-diff reverse-comm of j-side writes.
 *   - Mode B local + remote: skipped (j-side writes are local on the
 *             rank that owns j; no reverse-comm needed).
 *
 * GHOST WRITEBACK MANIFEST (first port with non-empty bundle).
 * Adding a new ghost-written field for this loop = ADDING ONE LINE under
 * its physics flag's #ifdef. The scaffold (mesh/ghost_writeback.cc)
 * generates snapshot/changed/pack/exchange/apply/cleanup machinery from
 * each manifest line.
 *
 * Operations available: see mesh/ghost_writeback_ops.h.
 * ========================================================================== */

namespace sink_feed_swallow_wb_detail {
using BaseOp = ::gw_detail::ParticleMaxOp<MyIDType, &particle_data::SwallowID>;

static void apply_fn(void *vctx, const void *in_delta)
{
    const BaseOp::Delta *d = static_cast<const BaseOp::Delta *>(in_delta);
    const MyIDType before = P[d->home_index].SwallowID;
    BaseOp::apply_fn(vctx, in_delta);
    if(d->value > before) {
        sink_feed_record_swallow_dirty_host(d->home_index, P[d->home_index].Type == 5);
    }
}

/* Reuses BaseOp::s_ctx (non-nested bundle assumption: ghost writeback bundles
 * never overlap across loops). */
static const struct ghost_writeback_callback callback = {
    sizeof(BaseOp::Delta),
    BaseOp::snapshot_fn,
    BaseOp::delta_for_ghost_fn,
    BaseOp::pack_fn,
    apply_fn,
    BaseOp::cleanup_fn,
    &BaseOp::s_ctx,
};
} // namespace sink_feed_swallow_wb_detail

GHOST_WRITEBACK_BUNDLE_BEGIN(sink_feed)
    /* PARTICLE_MAX(SwallowID) — D1/S-SYNC max-ID-wins tiebreak across ranks,
     * plus exact recording into the bounded SwallowID dirty tracker. */
    &sink_feed_swallow_wb_detail::callback,
#ifdef SINK_THERMALFEEDBACK
    /* GAS_ADD(Injected_Sink_Energy) — additive merge over per-rank deltas.
     * Legacy: ghost_writeback.cc:1016. */
    GHOST_WRITEBACK_GAS_ADD(Injected_Sink_Energy)
#endif
GHOST_WRITEBACK_BUNDLE_END(sink_feed)

/* ghost_write_detector_begin/end: runner default (loop_name = "sink_feed"). */

void SinkFeedSpec::ghost_writeback_begin(const neighbor_loop_args& /*args*/,
                                          const NeighborLoopPlan& /*plan*/)
{
    ghost_writeback_begin_bundle(sink_feed_ghost_writeback_bundle_ptr());
}

void SinkFeedSpec::ghost_writeback_end(const neighbor_loop_args& /*args*/,
                                        const NeighborLoopPlan& /*plan*/)
{
    ghost_writeback_end_bundle(sink_feed_ghost_writeback_bundle_ptr());
}

#else  /* !SINK_PARTICLES */


#endif /* SINK_PARTICLES */
