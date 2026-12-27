/* sinks/sink_env2_loop.cc — host-only hooks for SinkEnv2Spec.
 *
 * Mechanical-after-pattern port mirroring sinks/sink_env1_loop.cc. sink_env2
 * is pure i-side (no j-writes); merge_accum is two ACCUM_ADD lines; no
 * ghost-writeback bundle. populate_device_context stages per-active
 * Jgas/Jstar from host into UVM.
 *
 * Replaces the SINK_GRAVACCRETION==0 branch of
 * sinks/sink_environment_gpu.cc::sink_environment_second_evaluate_gpu.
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
#include "../core/proto.h"
#include "../mesh/kernel.h"               /* MUST precede sink_env2_loop.h */
#include "../mesh/ghost_writeback.h"      /* detector */
#include "sink_env2_loop.h"

#ifdef SINK_PARTICLES
#if defined(SINK_GRAVACCRETION) && (SINK_GRAVACCRETION == 0)

/* ============================================================================
 * PHYSICS HOOKS
 * ========================================================================== */

double SinkEnv2Spec::search_radius(const neighbor_loop_args& args,
                                    int /*active_slot*/, int i)
{
    return (double)args.P[i].KernelRadius;
}

SinkEnv2Spec::CallScalars
SinkEnv2Spec::populate_call_scalars(const neighbor_loop_args& /*args*/)
{
    return nlr_common_scalars_from_all();
}

namespace {
constexpr size_t kSinkEnv2PoolRetainCapBytes = 16ULL * 1024ULL * 1024ULL;
SinkEnv2PerActiveIn *g_env2_in_dev         = nullptr;
SinkEnv2PerActiveIn *g_env2_in_pin         = nullptr;
size_t               g_env2_in_cap         = 0;
bool                 g_env2_in_use         = false;
bool                 g_env2_in_h2d_pending = false;

bool sink_env2_discrete_hbm(void)
{
    return !gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent();
}

bool sink_env2_ensure_pool(size_t need)
{
    if(need == 0) {return true;}
    if(g_env2_in_dev && g_env2_in_pin && g_env2_in_cap >= need) {return true;}
    const size_t cap = std::max(need, g_env2_in_cap ? (g_env2_in_cap * 2u) : (size_t)64u);
    const size_t bytes = cap * sizeof(SinkEnv2PerActiveIn);
    SinkEnv2PerActiveIn *new_dev = (SinkEnv2PerActiveIn *)gizmo_gpu_alloc_device(bytes, "env2_in_dev");
    if(!new_dev) {return false;}
    SinkEnv2PerActiveIn *new_pin = (SinkEnv2PerActiveIn *)gizmo_gpu_alloc_pinned_host(bytes, "env2_in_pin");
    if(!new_pin) {
        gizmo_gpu_free_device_unfenced(new_dev);
        return false;
    }
    gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, (long long)bytes);
    sink_env2_release_ctx_pool();
    g_env2_in_dev = new_dev;
    g_env2_in_pin = new_pin;
    g_env2_in_cap = cap;
    return true;
}
} // namespace

void SinkEnv2Spec::apply_active_writeback(const neighbor_loop_args& args,
                                           int active_slot, int /*i*/,
                                           const AccumData& accum)
{
    g_env2_in_h2d_pending = false;
    Aux *aux = nlr_aux<SinkEnv2Spec>(args);
    aux->per_active_accum[active_slot] = accum;
}


/* ============================================================================
 * DEVICE CONTEXT LIFECYCLE
 *
 * Stage host-side per-active Jgas/Jstar (from SinkTempInfo[t].* on the
 * caller side) into persistent DeviceSpace+PinnedHost on discrete non-coherent
 * GPUs, direct host alias when ctx.host_only, or SharedSpace on coherent/host.
 * ========================================================================== */

void sink_env2_release_ctx_pool(void)
{
    if(g_env2_in_dev || g_env2_in_pin) {
        try { Kokkos::DefaultExecutionSpace().fence("env2_in_pool_release"); } catch(...) {}
        if(g_env2_in_dev) {
            gizmo_gpu_free_device_unfenced(g_env2_in_dev);
            g_env2_in_dev = nullptr;
        }
        if(g_env2_in_pin) {
            gizmo_gpu_free_pinned_host(g_env2_in_pin);
            gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)(g_env2_in_cap * sizeof(SinkEnv2PerActiveIn)));
            g_env2_in_pin = nullptr;
        }
        g_env2_in_cap = 0;
    }
    g_env2_in_use = false;
    g_env2_in_h2d_pending = false;
}

void SinkEnv2Spec::populate_device_context(const neighbor_loop_args& args,
                                            DeviceContext& ctx)
{
    Aux *aux = nlr_aux<SinkEnv2Spec>(args);
    const int N = args.num_active;
    if(N <= 0) {
        ctx.per_active_in = nullptr;
        return;
    }
    if(ctx.host_only) {
        ctx.per_active_in = aux->host_inputs;
        return;
    }
    if(sink_env2_discrete_hbm() && !g_env2_in_use) {
        bool staged = false;
        if(sink_env2_ensure_pool((size_t)N)) {
            try {
                const Kokkos::DefaultExecutionSpace exec;
                if(g_env2_in_h2d_pending) {
                    exec.fence("env2_in_h2d_prev");
                    g_env2_in_h2d_pending = false;
                }
                std::memcpy(g_env2_in_pin, aux->host_inputs, (size_t)N * sizeof(SinkEnv2PerActiveIn));
                Kokkos::deep_copy(
                    exec,
                    Kokkos::View<SinkEnv2PerActiveIn*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        g_env2_in_dev, (size_t)N),
                    Kokkos::View<const SinkEnv2PerActiveIn*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        g_env2_in_pin, (size_t)N));
                g_env2_in_h2d_pending = true;
                g_env2_in_use = true;
                ctx.per_active_in = g_env2_in_dev;
                staged = true;
            } catch(...) {
                staged = false;
            }
        }
        if(!staged) {
            ctx.per_active_in = nullptr;
            ctx.populate_failed = 1;
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "sink environment: could not stage %d active sinks (%.1f MB); "
                     "their angular momenta are not measured",
                     N, (double)((size_t) N * sizeof(SinkEnv2PerActiveIn)) / (1024.0 * 1024.0));
            gizmo_request_controlled_stop(7725, msg, __FILE__, __LINE__, __FUNCTION__);
        }
        return;
    }
    SinkEnv2PerActiveIn *uvm = (SinkEnv2PerActiveIn *)
        gizmo_gpu_alloc_shared((size_t) N * sizeof(SinkEnv2PerActiveIn), NULL);
    if(!uvm) {
        ctx.per_active_in = nullptr;
        ctx.populate_failed = 1;
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "sink environment: could not stage %d active sinks (%.1f MB); "
                 "their angular momenta are not measured",
                 N, (double)((size_t) N * sizeof(SinkEnv2PerActiveIn)) / (1024.0 * 1024.0));
        gizmo_request_controlled_stop(7725, msg, __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    std::memcpy(uvm, aux->host_inputs, N * sizeof(SinkEnv2PerActiveIn));
    ctx.per_active_in = uvm;
}

void SinkEnv2Spec::cleanup_device_context(const neighbor_loop_args& /*args*/,
                                           DeviceContext& ctx)
{
    if(ctx.per_active_in) {
        if(!ctx.host_only) {
            if(ctx.per_active_in == g_env2_in_dev) {
                g_env2_in_use = false;
            } else {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(
                    const_cast<SinkEnv2PerActiveIn *>(ctx.per_active_in));
            }
        }
        ctx.per_active_in = nullptr;
    }
    if(!g_env2_in_use && g_env2_in_cap * sizeof(SinkEnv2PerActiveIn) > kSinkEnv2PoolRetainCapBytes) {
        sink_env2_release_ctx_pool();
    }
}

/* ghost_write_detector_begin/end: runner default fires
 * ::ghost_write_detector_begin("sink_environment_second") /
 * ::ghost_write_detector_end() via the ghost_write_detector_name override
 * in sink_env2_loop.h. sink_env2 has no ghost_writeback bundle
 * (uses_ghost_writeback = false). */

#else
void sink_env2_release_ctx_pool(void) {}
#endif /* SINK_GRAVACCRETION == 0 */
#endif /* SINK_PARTICLES */
