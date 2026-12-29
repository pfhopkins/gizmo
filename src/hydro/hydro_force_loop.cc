/* hydro/hydro_force_loop.cc — host hooks + toplevel for HydroForceSpec.
 *
 * Ports the legacy GPU walker hydro_evaluate_gpu (hydro/density_gpu.cc,
 * still alive for core/transport_subcycle.cc) to the runner Spec contract,
 * plus rewrites the toplevel hydro_force() (formerly in
 * hydro/hydro_toplevel.cc) to dispatch via run_neighbor_loop<HydroForceSpec>.
 * Final consumer of the hydro corridor's shared symmetric gas topology
 * (see hydro_corridor.h).
 *
 * Owns:
 *   - GHOST_WRITEBACK_BUNDLE(hydro_force) manifest (PARTICLE_MAX(wakeup) +
 *     MFV GAS_ADD(dMass) + METALS_EXACT_PAIRWISE_EXCHANGE GAS_ADD_ARRAY(Dyield))
 *   - DeviceContext extension lifecycle (UVM int[TIMEBINS] for
 *     TimeBinActive, UVM int for need_wakeup)
 *   - Ghost lifecycle (ghost_writeback_begin pre-zeros ghost-region
 *     wakeup + MFV dMass (+ METALS_EXACT_PAIRWISE_EXCHANGE Dyield) before bundle snapshot; ghost_writeback_end
 *     calls bundle's reverse-comm; ghost_write_detector_begin/end forward
 *     to the mesh helpers)
 *   - apply_active_writeback (the body from the retired out2particle_hydra
 *     in hydro/hydro_toplevel.cc:115-295, with the MaxSignalVel floor
 *     restored via fmax(out->MaxSignalVel, effective_soundspeed()))
 *   - merge_accum (field-wise per #ifdef, mirroring the GradientsSpec pattern)
 *   - hydro_force() toplevel
 *
 * Written by Philip F. Hopkins (phopkins@caltech.edu) for GIZMO. */

#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <cmath>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"  /* MUST precede allvars.h: installs device-pass `#define All AllDeviceMirror` redirect before cell_data.h is parsed */
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_control.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../system/gpu_particles_arena.h"
#include "../mesh/kernel.h"                   /* MUST precede hydro_force_loop.h
                                                * — kernel.h has no include guards */
#include "../eos/eos_functions.h"
#ifdef RADTRANSFER
#include "../radiation/rt_functions.h"
#endif
#include "../core/predict_functions.h"
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
#include "nonideal_mhd_functions.h"
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL) && defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
#include "../solids/ism_dust_chemistry_functions.h"
#endif
#include "../mesh/neighbor_loop_runner.h"
#include "../mesh/neighbor_list.h"            /* gizmo_sym_* globals */
#include "../mesh/ghost_symlist_lifecycle.h"  /* gizmo_hydro_cleanup_symlist_and_ghosts */
#include "../mesh/ghost_writeback.h"
#include "../mesh/ghost_writeback_ops.h"      /* GHOST_WRITEBACK_BUNDLE_* macros */
#include "hydro_corridor.h"
#include "cr_shock_finder.h"
#include "hydro_force_loop.h"


#if !defined(TURB_DIFF_DYNAMIC) \
    && !defined(HYDRO_SPH) \
    && !defined(SOLID_OWN_VELOCITY_GRADIENT) && !defined(EOS_ELASTIC) \
    && !defined(KERNEL_CRK_FACES) \
    && !defined(HYDRO_EXPLICIT_SWEPT_VOLUME) \
    && !defined(HYDRO_EXACT_FACE_CLOSURE) \
    && !(defined(RADTRANSFER) && defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)) \
    && !(defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION == 6)) \
    && !(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4)
#define HYDRO_CORRIDOR_COMPACT_PRE_HYDRO_REFRESH
#endif

/* External symbol exposed by the legacy hydro_force toplevel that the new
 * toplevel below replaces. NeedToWakeupParticles_local is the global
 * call-level event flag; cleanup_device_context OR's the device-side
 * accumulator into this. */
extern int NeedToWakeupParticles_local;

extern void hydro_force_initial_operations_preloop(void);
extern void hydro_final_operations_and_cleanup(void);

/* ============================================================================
 * Ghost-writeback manifest.
 *
 * Mode A imported-ghost lifecycle: the runner's snapshot-diff scaffold
 * (mesh/ghost_writeback.cc) generates snapshot / change-predicate / pack /
 * exchange / apply / cleanup machinery from each manifest line. ONE LINE per
 * (op, field) under the appropriate physics flag #ifdef.
 *
 * Mode B (single-rank local OR multi-rank remote): the runner skips
 * ghost-writeback hooks because Mode B doesn't import ghosts — j-side writes
 * land directly on the j-owning rank via request-driven peer evaluation
 * (same architecture as sink_feed multi-rank, sinks/sink_feed_loop.cc:178).
 *
 * Operations available: see mesh/ghost_writeback_ops.h.
 * ========================================================================== */

GHOST_WRITEBACK_BUNDLE_BEGIN(hydro_force)
    GHOST_WRITEBACK_PARTICLE_MAX(wakeup)
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    GHOST_WRITEBACK_GAS_ADD(dMass)
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
    GHOST_WRITEBACK_GAS_ADD_VEC3(dHydroMomentum)
    GHOST_WRITEBACK_GAS_ADD(dHydroEnergy)
#endif
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
    GHOST_WRITEBACK_GAS_ADD(dVolume)
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    GHOST_WRITEBACK_GAS_ADD_ARRAY(Dyield, NUM_METAL_SPECIES)
#endif
GHOST_WRITEBACK_BUNDLE_END(hydro_force)

/* ============================================================================
 * DeviceContext lifecycle.
 *
 * populate_device_context: acquire pooled UVM TimeBinActive_uvm[TIMEBINS] +
 *   single-int need_wakeup_uvm (safe because HydroForceSpec calls never nest
 *   concurrently on a rank); copy host TimeBinActive[] and init need_wakeup=0.
 *
 * cleanup_device_context: OR the device-set wakeup flag into the global
 *   NeedToWakeupParticles_local (the AGS pattern — call-level event
 *   propagation lives here, not in apply_active_writeback or the
 *   toplevel caller). Keep pooled UVM slots for reuse (released before
 *   Kokkos::finalize() via hydro_force_device_ctx_pool_release()).
 * ========================================================================== */

/* Persistent tiny DeviceSpace + PinnedHostSpace wakeup flag for HydroForceSpec
 * (zero SharedSpace HMM page faults; TimeBinActive is passed by-value as uint64_t),
 * plus persistent DeviceSpace active-index staging for GPU preloop/final passes
 * (released before Kokkos::finalize() via hydro_force_device_ctx_pool_release()). */
static int *g_hf_nw_dev  = nullptr;
static int *g_hf_nw_pin  = nullptr;
static int  g_hf_nw_dev_dirty = 1;
static bool g_hf_nw_readback_deferred = false;
static bool g_hf_nw_deferred_clean_finish = false;
static int *g_hf_act_dev = nullptr;
static int  g_hf_act_cap = 0;
static void *g_hf_final_done = nullptr;
static bool g_hf_final_pending = false;
static bool g_hf_final_uses_native_act = false;
static uint64_t g_hf_final_seq = 0;
static bool g_hf_overlap_armed = false;
static bool g_hf_final_overlapped_ran = false;
static const int HF_ACT_DEV_RETAIN_CAP = 2 * 1024 * 1024; /* 8 MiB retention cap */
static int  g_hf_last_call_had_wakeup = 1;   /* conservative default; cleared by cleanup_device_context when *g_hf_nw_pin==0 */

static void hf_settle_need_wakeup(int nw_val, bool clean_finish)
{
    g_hf_nw_dev_dirty = (nw_val != 0 || !clean_finish) ? 1 : 0;
    if(nw_val) {
        NeedToWakeupParticles_local = 1;
        g_hf_last_call_had_wakeup = 1;
    } else if(clean_finish) {
        g_hf_last_call_had_wakeup = 0;
    }
    g_hf_nw_readback_deferred = false;
    g_hf_nw_deferred_clean_finish = false;
}

static void hf_flush_deferred_need_wakeup(void)
{
    if(!g_hf_nw_readback_deferred) {return;}
    int nw_val = 1;
    const bool clean_finish = g_hf_nw_deferred_clean_finish && !gizmo_controlled_stop_local_reason();
    if(g_hf_nw_pin && g_hf_nw_dev) {
        try {
            Kokkos::deep_copy(
                Kokkos::View<int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_hf_nw_pin),
                Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_hf_nw_dev));
            nw_val = *g_hf_nw_pin;
        } catch(...) {
            nw_val = 1;
        }
    }
    hf_settle_need_wakeup(nw_val, clean_finish);
}

static void hf_trim_oversized_act_dev(void)
{
    if(g_hf_act_dev && g_hf_act_cap > HF_ACT_DEV_RETAIN_CAP) {
        gizmo_gpu_free_device(g_hf_act_dev);
        g_hf_act_dev = nullptr;
        g_hf_act_cap = 0;
    }
}

uint64_t hydro_force_final_pending_seq(void)
{
    return g_hf_final_pending ? g_hf_final_seq : 0ULL;
}

void hydro_force_finish_final_async(uint64_t drained_up_to_seq)
{
    if(!g_hf_final_pending) {return;}
    const bool already_drained = (drained_up_to_seq != 0ULL && drained_up_to_seq >= g_hf_final_seq);
    bool ok = true;
    if(!already_drained) {
        const int q = g_hf_final_done ? gizmo_gpu_stream_event_query(g_hf_final_done) : -1;
        if(q == 0) {
            ok = (gizmo_gpu_stream_event_sync(g_hf_final_done) == 0);
        } else if(q < 0) {
            ok = false;
        }
    }
    g_hf_final_pending = false;
    g_hf_final_uses_native_act = false;
    if(!ok) {
        gizmo_gpu_fence_device();
        gizmo_request_controlled_stop(90009001, "Hydro finalization event failed", __FILE__, __LINE__, __FUNCTION__);
    } else if(!already_drained) {
        gizmo_gpu_check_last_error("hf_final_gpu", 0, 0);
    }
    hf_trim_oversized_act_dev();
}

void hydro_force_device_ctx_pool_release(void)
{
    hf_flush_deferred_need_wakeup();
    hydro_force_finish_final_async();
    ghost_writeback_hydro_device_release();
    gizmo_gpu_stream_event_destroy(g_hf_final_done);
    g_hf_final_done = nullptr;
    if(g_hf_act_dev) { gizmo_gpu_free_device(g_hf_act_dev); g_hf_act_dev = nullptr; g_hf_act_cap = 0; }
    if(g_hf_nw_dev) { gizmo_gpu_free_device(g_hf_nw_dev); g_hf_nw_dev = nullptr; }
    if(g_hf_nw_pin) { gizmo_gpu_free_pinned_host(g_hf_nw_pin); g_hf_nw_pin = nullptr; }
    g_hf_nw_dev_dirty = 1;
}

void HydroForceSpec::populate_device_context(const neighbor_loop_args& args,
                                              DeviceContext& ctx)
{
    hf_flush_deferred_need_wakeup();
    /* All owned pointers null before the first request, so a failure part-way
     * leaves nothing indeterminate for cleanup_device_context to release. */
    ctx.TimeBinActive_mask = hydro_pack_timebin_active_mask(TimeBinActive);
    ctx.need_wakeup_dev = NULL;
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
    ctx.ismdc_uvm = nullptr;
#endif
    ctx.ghost_touches = ctx.host_only ? HydroGhostTouches{} : ghost_writeback_hydro_device_view();
    ctx.wakeup_dirty = wakeup_sidecar_device_view();   /* global UVM sidecar; kernel marks on wakeup */
    if(ctx.host_only) {
        ctx.need_wakeup_dev = new (std::nothrow) int[1];
        if(ctx.need_wakeup_dev) { *ctx.need_wakeup_dev = 0; }
    } else {
        if(!g_hf_nw_dev) {
            g_hf_nw_dev = (int *) gizmo_gpu_alloc_device(sizeof(int), "hf_wakeup_dev");
            g_hf_nw_dev_dirty = 1;
        }
        if(!g_hf_nw_pin) {
            g_hf_nw_pin = (int *) gizmo_gpu_alloc_pinned_host(sizeof(int), "hf_wakeup_pin");
        }
        if(g_hf_nw_dev && g_hf_nw_pin) {
            ctx.need_wakeup_dev = g_hf_nw_dev;
            if(g_hf_nw_dev_dirty) {
                const Kokkos::DefaultExecutionSpace exec;
                Kokkos::deep_copy(exec,
                    Kokkos::View<int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_hf_nw_dev), 0);
            }
        }
    }
    if(!ctx.need_wakeup_dev) {
        ctx.populate_failed = 1;
        gizmo_request_controlled_stop(7722,
            "hydro forces: could not stage the wakeup flag; the forces are not computed",
            __FILE__, __LINE__, __FUNCTION__);
        return;
    }

#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
    /* Host-precompute per-active ISMDustChem passive-scalar diffusion values.
     * `return_ismdustchem_species_of_interest_for_diffusion_and_yields` reads
     * All.* grain tables that are not mirrored to All_dev — host-only. Pattern
     * matches legacy density_gpu.cc:169-188. Gate matches DeviceContext field
     * gating + load_active write reachability. */
    const int n_ismdc = NUM_ISMDUSTCHEM_PASSIVE_SCALARS;
    if(n_ismdc > 0 && args.num_active > 0) {
        double *ismdc_host = new double[(size_t)args.num_active * n_ismdc];
        for(int aa = 0; aa < args.num_active; aa++) {
            int ii = args.active_list[aa];
            for(int ki = 0; ki < n_ismdc; ki++) {
                ismdc_host[aa * n_ismdc + ki] =
                    return_ismdustchem_species_of_interest_for_diffusion_and_yields(
                        ii, ISMDUSTCHEM_SPECIES_OFFSET_IN_METALLICITY + ki, 0, CellP);
            }
        }
        const size_t ismdc_bytes = (size_t)args.num_active * n_ismdc * sizeof(double);
        if(ctx.host_only) {
            ctx.ismdc_uvm = ismdc_host;
        } else {
            ctx.ismdc_uvm = (double *) gizmo_gpu_alloc_shared(ismdc_bytes, NULL);
            if(ctx.ismdc_uvm) { memcpy(ctx.ismdc_uvm, ismdc_host, ismdc_bytes); }
            delete[] ismdc_host;
        }
        if(!ctx.ismdc_uvm) {
            ctx.populate_failed = 1;
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "hydro forces: could not stage the dust-chemistry diffusion species "
                     "(%.1f MB) for %d active cells; the forces are not computed",
                     (double) ismdc_bytes / (1024.0 * 1024.0), args.num_active);
            gizmo_request_controlled_stop(7722, msg, __FILE__, __LINE__, __FUNCTION__);
            return;
        }
    }
#endif
}

void HydroForceSpec::cleanup_device_context(const neighbor_loop_args& /*args*/,
                                             DeviceContext& ctx)
{
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
    /* Allocated by populate_device_context on this same ctx; freed here. */
    if(ctx.ismdc_uvm) {
        if(ctx.host_only) { delete[] ctx.ismdc_uvm; }
        else              { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(ctx.ismdc_uvm); }
        ctx.ismdc_uvm = nullptr;
    }
#endif
    if(ctx.need_wakeup_dev) {
        int nw_val = 0;
        const bool clean_finish = !ctx.populate_failed && !gizmo_controlled_stop_local_reason();
        if(ctx.host_only) {
            nw_val = *ctx.need_wakeup_dev;
            delete[] ctx.need_wakeup_dev;
        } else if(g_hf_nw_pin && ctx.need_wakeup_dev == g_hf_nw_dev) {
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            /* Under MFV (mass_callback == true), hydro_reverse_extract_small runs
             * unconditionally on every NTask > 1 step, so folding the 4-byte
             * g_hf_nw_dev readback into pin_meta[4] eliminates one full GPU fence
             * with zero extra kernel launches. On non-MFV builds (mass_callback == false),
             * nw == 0 steps skip hydro_reverse_extract_small completely, so keep the
             * cheap 4-byte deep_copy directly here. */
            if(gizmo_mpi_gpu_direct_enabled() != 0 && clean_finish && NTask > 1
               && ghost_writeback_hydro_device_is_active()) {
                g_hf_nw_readback_deferred = true;
                g_hf_nw_deferred_clean_finish = clean_finish;
                ctx.need_wakeup_dev = nullptr;
                return;
            }
#endif
            try {
                Kokkos::deep_copy(
                    Kokkos::View<int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_hf_nw_pin),
                    Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_hf_nw_dev));
                nw_val = *g_hf_nw_pin;
            } catch(...) {
                nw_val = 1;
                g_hf_nw_dev_dirty = 1;
            }
            if(nw_val != 0 || !clean_finish) {
                g_hf_nw_dev_dirty = 1;
            } else {
                g_hf_nw_dev_dirty = 0;
            }
        }
        if(nw_val) {
            NeedToWakeupParticles_local = 1;
            g_hf_last_call_had_wakeup = 1;
        } else if(clean_finish) {
            g_hf_last_call_had_wakeup = 0;
        }
        ctx.need_wakeup_dev = nullptr;
    }
}

/* ============================================================================
 * Ghost-region pre-zero + lifecycle hooks (Mode A only).
 *
 * ghost_writeback_begin zeros ONLY the ghost region (j in
 * [num_local, num_local+num_ghosts)) — NOT home-rank — because home-rank
 * accumulators are zeroed by hydro_force_initial_operations_preloop()
 * upstream. Then call gpu_particles_arena_invalidate() so the next kernel
 * acquire re-reads the zeroed host state, and engage the bundle's snapshot.
 *
 * ghost_writeback_end engages the bundle's snapshot-diff + reverse-comm
 * + apply machinery. The runner gates these hooks on
 * nlr_path_uses_imported_ghosts(plan.path), which is true only for Mode A —
 * Mode B paths skip this entirely (j-writes already on the right rank).
 * ========================================================================== */

/* ghost_write_detector_begin/end: runner default (loop_name = "hydro_force"). */

static bool hf_ghost_zero_on_device(int num_ghosts)
{
    return gizmo_particle_storage_device_reads_in_place()
        && !gizmo_gpu_default_space_is_host()
        && ((!gizmo_gpu_memory_is_host_coherent() && num_ghosts >= 256)
            || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, num_ghosts));
}

static bool hf_can_queue_ghost_zero(int num_ghosts)
{
#if !defined(HYDRO_MESHLESS_FINITE_VOLUME) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE) && !defined(GIZMO_GPU_ARENA_DEBUG)
    return !gizmo_gpu_memory_is_host_coherent() && hf_ghost_zero_on_device(num_ghosts);
#else
    (void)num_ghosts;
    return false;
#endif
}

static bool hf_uses_native_reverse()
{
    return gizmo_mpi_gpu_direct_enabled() != 0;
}

void HydroForceSpec::ghost_writeback_begin(const neighbor_loop_args& args,
                                            const NeighborLoopPlan& /*plan*/)
{
    /* Conservative default for this call: zero-active ranks cannot wake any ghost,
     * while active ranks stay at 1 until cleanup_device_context confirms *need_wakeup_uvm==0. */
    g_hf_last_call_had_wakeup = (args.num_active > 0) ? 1 : 0;
    if(hf_uses_native_reverse()) {
        const int exports = ghost_get_send_home_count();
        if((exports || ghost_get_num_ghosts()) && !gizmo_particle_storage_device_reads_in_place()) {
            gizmo_fatal_hard_exit_reviewed(90009004, "native hydro reverse requires device-readable canonical storage",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        ghost_writeback_hydro_device_begin();
        return;
    }
    int num_ghosts = ghost_get_num_ghosts();
    int num_local  = ghost_get_num_local();
    if(num_ghosts > 0) {
        bool zero_done_gpu = false;
        if(hf_ghost_zero_on_device(num_ghosts))
        {
            struct particle_data *kp = P;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(HYDRO_EXPLICIT_SWEPT_VOLUME) || defined(METALS_EXACT_PAIRWISE_EXCHANGE)
            struct gas_cell_data *kc = CellP;
#endif
            const int nl = num_local;
            const Kokkos::DefaultExecutionSpace exec;
            try {
                Kokkos::parallel_for("hf_ghost_wb_zero", Kokkos::RangePolicy<>(exec, 0, num_ghosts), KOKKOS_LAMBDA(int g) {
                    const int j = nl + g;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                    kc[j].dMass = 0;
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
                    kc[j].dHydroMomentum = {};
                    kc[j].dHydroEnergy   = 0;
#endif
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
                    kc[j].dVolume = 0;
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
                    for(int k = 0; k < NUM_METAL_SPECIES; k++) {kc[j].Dyield[k] = 0;}
#endif
                    kp[j].wakeup = 0;
                });
                if(args.num_active == 0 || !hf_can_queue_ghost_zero(num_ghosts)) {exec.fence("hf_ghost_wb_zero");}
                gizmo_gpu_check_last_error("hf_ghost_wb_zero", num_ghosts, 0);
                zero_done_gpu = true;
            } catch(const std::exception &) {
                try { exec.fence("hf_ghost_wb_zero_err"); }
                catch(const std::exception &) {}
                zero_done_gpu = false;
            }
        }
        if(!zero_done_gpu) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_ghosts))
#endif
            for(int g = 0; g < num_ghosts; g++) {
                int j = num_local + g;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                CellP[j].dMass = 0;
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
                CellP[j].dHydroMomentum = {};
                CellP[j].dHydroEnergy   = 0;
#endif
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
                CellP[j].dVolume = 0;
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
                for(int k = 0; k < NUM_METAL_SPECIES; k++) {CellP[j].Dyield[k] = 0;}
#endif
                P[j].wakeup = 0;
            }
        }
    }
#if !defined(HYDRO_MESHLESS_FINITE_VOLUME) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    if(gizmo_particle_storage_device_reads_in_place()
       && !gizmo_gpu_default_space_is_host()
       && !gizmo_gpu_memory_is_host_coherent()) {
        ghost_writeback_begin_wakeup_prezeroed_gpu();
        return;
    }
#endif
    /* ghost_writeback_begin_bundle snapshots the pre-zeroed ghosts and calls
     * gpu_particles_arena_invalidate() once when num_ghosts > 0. */
    ghost_writeback_begin_bundle(hydro_force_ghost_writeback_bundle_ptr());
}

static void hf_overlap_final_r1_callback(void *);

void HydroForceSpec::ghost_writeback_end(const neighbor_loop_args& /*args*/,
                                          const NeighborLoopPlan& /*plan*/)
{
    if(hf_uses_native_reverse()) {
        const int *d_nw = g_hf_nw_readback_deferred ? g_hf_nw_dev : nullptr;
        int nw_out = 1;
        const bool clean_finish = g_hf_nw_deferred_clean_finish;
        if(g_hf_overlap_armed) {
            ghost_writeback_hydro_device_end(g_hf_last_call_had_wakeup != 0,
                                             hf_overlap_final_r1_callback, nullptr,
                                             d_nw, d_nw ? &nw_out : nullptr);
        } else {
            ghost_writeback_hydro_device_end(g_hf_last_call_had_wakeup != 0,
                                             nullptr, nullptr,
                                             d_nw, d_nw ? &nw_out : nullptr);
        }
        if(d_nw) {
            hf_settle_need_wakeup(nw_out, clean_finish && !gizmo_controlled_stop_local_reason());
        }
        return;
    }
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(HYDRO_EXPLICIT_SWEPT_VOLUME) || defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    /* the bundle also carries CellP[j].dMass (MFV), dVolume (swept-volume), or Dyield, which can be non-zero without any wakeup. */
    const int skip_local_scan = 0;
#else
    const int skip_local_scan = (g_hf_last_call_had_wakeup == 0) ? 1 : 0;
    if(gizmo_particle_storage_device_reads_in_place()
       && !gizmo_gpu_default_space_is_host()
       && !gizmo_gpu_memory_is_host_coherent()) {
        ghost_writeback_end_wakeup_prezeroed_gpu("hydro_force", skip_local_scan);
        return;
    }
#endif
    ghost_writeback_end_bundle_ex(hydro_force_ghost_writeback_bundle_ptr(), skip_local_scan);
}

/* ============================================================================
 * apply_active_writeback — replays the legacy out2particle_hydra body
 * (hydro/hydro_toplevel.cc:115-295 in the pre-port code). With the addition
 * of a MaxSignalVel floor at end: legacy seeded `out.MaxSignalVel =
 * kernel.sound_i` BEFORE the pair loop, so a zero-neighbor row ended with
 * MaxSignalVel = sound_i (not zero, which would crash CFL). The runner's
 * zero_accum can't see sound_i, so the seed happens here at writeback,
 * via fmax(accum.MaxSignalVel, CellP[i].effective_soundspeed()).
 *
 * `out->Var += ...` semantics retained: legacy zeroes the targets at
 * hydro_force_initial_operations_preloop() entry, so per-active += correctly
 * accumulates the runner's per-active reduced contribution.
 * ========================================================================== */

void HydroForceSpec::apply_active_writeback(const neighbor_loop_args& /*args*/,
                                             int /*active_slot*/, int i,
                                             const AccumData& accum_in)
{
    /* Legacy used non-const out2particle_hydra(struct hydro_data_out *out, ...);
     * the body only reads accum but uses non-const access for some macro
     * helpers. const_cast to reuse the legacy body verbatim. */
    struct hydro_data_out *out = const_cast<struct hydro_data_out*>(&accum_in);
    int k;

#if defined(MAGNETIC) && defined(MHD_BATTERY_MECHANISMS)
    {
        Vec3<double> dBdt_battery_total = {};
        /* The battery EMFs are built in physical cgs, and everything added to DtB is a physical
           d(B*V)/dt, so only the unit system is converted here: the comoving factors are applied
           once, on the field and the volume together, where the contribution is accumulated. */
        const double dBdt_phys_to_code = UNIT_TIME_IN_CGS / UNIT_B_IN_GAUSS;
#if (MHD_BATTERY_MECHANISMS & 1)
        {
            const double n_e_cgs = CellP[i].n_e();
            const double T_e_cgs = CellP[i].T_e();
            if((n_e_cgs > 0) && (T_e_cgs > 0)) {
                const Vec3<double> g_Te_code = CellP[i].Gradients.ElectronTemperature;
                const Vec3<double> g_ne_code = CellP[i].Gradients.ElectronNumberDensity;
                const double inv_L_cgs = 1.0 / (UNIT_LENGTH_IN_CGS * All.cf_atime);
                const Vec3<double> g_Te_phys = g_Te_code * inv_L_cgs;
                const Vec3<double> g_ne_phys = g_ne_code * inv_L_cgs;
                const double prefac = C_LIGHT_CGS * BOLTZMANN_CGS
                    / (ELECTRONCHARGE_CGS * DMAX(n_e_cgs, MIN_REAL_NUMBER));
                const Vec3<double> dBdt_Bier_phys_cgs = prefac * cross(g_Te_phys, g_ne_phys);
                dBdt_battery_total += dBdt_Bier_phys_cgs * dBdt_phys_to_code;
            }
        }
#endif
#if (MHD_BATTERY_MECHANISMS & (2|4|8))
        {
            const double inv_L_cgs = 1.0 / (UNIT_LENGTH_IN_CGS * All.cf_atime);
            Mat3<double> gradE_phys_cgs;
            for(int kr = 0; kr < 3; kr++) {
                for(int kc = 0; kc < 3; kc++) {
                    gradE_phys_cgs[kr][kc] = ((double)CellP[i].Gradients.E_battery_T2[kr][kc]) * inv_L_cgs;
                }
            }
            const Vec3<double> curl_E_phys_cgs = gradE_phys_cgs.curl();
            const Vec3<double> dBdt_T2_phys_cgs = -C_LIGHT_CGS * curl_E_phys_cgs;
            dBdt_battery_total += dBdt_T2_phys_cgs * dBdt_phys_to_code;
        }
#endif
        const double dt_code   = get_particle_timestep_in_physical(i, P);
        const double V_code    = P[i].Mass / DMAX(CellP[i].Density, MIN_REAL_NUMBER);
        const Vec3<double> B_phys_codeunits = CellP[i].Bfield() * All.cf_a2inv;
        const Vec3<double> dB_step          = dBdt_battery_total * dt_code;
        const double dEmag_cell = fabs(dot(B_phys_codeunits, dB_step)) * V_code;
        const double E_internal_cell = P[i].Mass * CellP[i].InternalEnergyPred;
        const double P_thermal_phys  = CellP[i].Pressure * All.cf_a3inv;
        const double P_mag_phys      = 0.5 * B_phys_codeunits.norm_sq();
        const double E_pressure_cell = (P_thermal_phys + P_mag_phys) * V_code;
        const double eps = 0.1;
        const double allowed = eps * DMIN(DMAX(E_internal_cell, MIN_REAL_NUMBER),
                                          DMAX(E_pressure_cell, MIN_REAL_NUMBER));
        if((dEmag_cell > allowed) && (dEmag_cell > 0)) {
            const double scale = allowed / dEmag_cell;
            dBdt_battery_total *= scale;
        }
        /* The field rate the battery is imposing, kept for the timestep criterion. Recorded
           after the energy limiter above has had its say, so it describes what is actually
           applied, and before the volume factor, since the criterion compares it against the
           field itself rather than against the volume-integrated quantity. */
        CellP[i].DtB_battery_magnitude = (MyFloat) sqrt(dBdt_battery_total.norm_sq());
        /* V_code is a comoving volume; the physical one the flux convention wants is larger by
           a^3, which is what dividing by cf_a3inv supplies. The rate above is already physical. */
        out->DtB += dBdt_battery_total * (V_code / DMAX(All.cf_a3inv, MIN_REAL_NUMBER));
    }
#endif

    CellP[i].HydroAccel       += out->Acc;
    CellP[i].DtInternalEnergy += out->DtInternalEnergy;
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
        for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
            CellP[i].CBE_basis_moments_dt[kb][km] += out->CBE_basis_moments_dt[kb][km];
        CellP[i].CBE_basis_out_mass_dt[kb] += out->CBE_basis_out_mass_dt[kb];
    }
    CellP[i].CBE_MaxSignalVel = DMAX(CellP[i].CBE_MaxSignalVel, out->CBE_MaxSignalVel);
#ifdef CBE_INTEGRATOR_DUST
    CellP[i].CBE_GrainNumber_dt += out->CBE_GrainNumber_dt;
#ifdef GRAIN_EVOLUTION
    for(int gs=0;gs<GRAIN_NUM_SPECIES;gs++)
        CellP[i].CBE_DustSpeciesMass_dt[gs] += out->CBE_DustSpeciesMass_dt[gs];
#endif
#endif
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++)
        CellP[i].CBE_Rad_moments_dt[kf][kb][km] += out->CBE_Rad_moments_dt[kf][kb][km];
#ifdef RT_INFRARED
    for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) CellP[i].CBE_Rad_IR_S_dt[kb] += out->CBE_Rad_IR_S_dt[kb];
#endif
#endif
#if defined(GENERAL_RELATIVITY) || defined(HYDRO_EXPLICIT_SWEPT_VOLUME)
    CellP[i].DtVolume += out->DtVolume;
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
    CellP[i].dVolume  += out->dVolume;
#endif
#if defined(TWO_TEMPERATURE_PLASMA) && (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
    CellP[i].DtInternalEnergy_FromConduction += out->DtInternalEnergy_FromConduction;
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[i].DtMass       += out->DtMass;
    CellP[i].dMass        += out->dMass;
    CellP[i].GravWorkTerm += out->GravWorkTerm;
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
    CellP[i].dHydroMomentum += out->dHydroMomentum;
    CellP[i].dHydroEnergy   += out->dHydroEnergy;
#endif
#endif
    /* MaxSignalVel — legacy seeded `out.MaxSignalVel = kernel.sound_i`
     * before the pair loop. Replicate by flooring with effective_soundspeed
     * so zero-neighbor actives don't end with MaxSignalVel = 0. */
    {
        double max_sig = fmax((double)out->MaxSignalVel, CellP[i].effective_soundspeed());
        if(CellP[i].MaxSignalVel < max_sig) { CellP[i].MaxSignalVel = (MyFloat)max_sig; }
    }
#ifdef OUTPUT_SHOCK_MACH_NUMBER
    if(CellP[i].ShockMachNumber < out->MaxShockMachNumber) { CellP[i].ShockMachNumber = out->MaxShockMachNumber; }
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
    if(CellP[i].MaxKineticEnergyNgb < out->MaxKineticEnergyNgb) { CellP[i].MaxKineticEnergyNgb = out->MaxKineticEnergyNgb; }
#endif
#if defined(EOS_ELASTIC) && defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS)
    if(out->ElasticImpedanceNeighbour) { CellP[i].ElasticImpedanceNeighbour = 1; }
#endif
#ifdef EOS_ELASTIC
    {
        double face_signal_sum = out->ElasticFaceSignalSum;
        if(!(face_signal_sum >= 0) || !isfinite(face_signal_sum)) {PRINT_WARNING("cell ID %llu: invalid face signal-speed sum %g for the finite-volume step limit", (unsigned long long) P[i].ID, face_signal_sum); endrun(1158);}
        CellP[i].ElasticFiniteVolumeTimestep = (face_signal_sum > 0) ? P[i].Mass / CellP[i].Density * All.cf_atime*All.cf_atime*All.cf_atime / face_signal_sum : 0;
    }
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    for(k = 0; k < NUM_METAL_SPECIES; k++) { CellP[i].Dyield[k] += out->Dyield[k]; }
#endif
#ifdef CHIMES_TURB_DIFF_IONS
    for(k = 0; k < All.ChimesNumSpecies; k++) {
        CellP[i].ChimesNIons[k] = DMAX(CellP[i].ChimesNIons[k] + out->ChimesIonsYield[k],
                                       0.5 * CellP[i].ChimesNIons[k]);
    }
#endif
#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
    for(k = 0; k < N_RT_FREQ_BINS; k++) { CellP[i].Dt_Rad_E_gamma[k] += out->Dt_Rad_E_gamma[k]; }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(k = 0; k < N_RT_FREQ_BINS; k++) { CellP[i].Dt_Rad_Flux[k] += out->Dt_Rad_Flux[k]; }
#endif
#if defined(RT_INFRARED)
    CellP[i].Dt_Rad_E_gamma_T_weighted_IR += out->Dt_Rad_E_gamma_T_weighted_IR;
#endif
#if defined(RT_EVOLVE_INTENSITIES)
    for(k = 0; k < N_RT_FREQ_BINS; k++) {
        for(int k_dir = 0; k_dir < N_RT_INTENSITY_BINS; k_dir++) {
            CellP[i].Dt_Rad_Intensity[k][k_dir] += out->Dt_Rad_Intensity[k][k_dir];
        }
    }
#endif
#endif
#if defined(MAGNETIC)
    CellP[i].DtB       += out->DtB;
    CellP[i].Face_Area += out->Face_Area;
    CellP[i].divB      += out->divB;
#if defined(DIVBCLEANING_DEDNER)
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[i].DtPhi += out->DtPhi;
#endif
    CellP[i].DtB_PhiCorr += out->DtB_PhiCorr;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
    CellP[i].Face_DivVel_ForAdOps += out->Face_DivVel_ForAdOps;
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)
    CellP[i].DtCREgyNewInjectionFromShocks += out->DtCREgyNewInjectionFromShocks;
#endif
    for(k = 0; k < N_CR_PARTICLE_BINS; k++) {
        CellP[i].DtCosmicRayEnergy[k] += out->DtCosmicRayEnergy[k];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        CellP[i].DtCosmicRay_Number_in_Bin[k] += out->DtCosmicRay_Number_in_Bin[k];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        for(int kAlf = 0; kAlf < 2; kAlf++) { CellP[i].DtCosmicRayAlfvenEnergy[k][kAlf] += out->DtCosmicRayAlfvenEnergy[k][kAlf]; }
#endif
    }
#endif
}

/* ============================================================================
 * GPU-resident active pipeline for HydroForceSpec (writeback, preloop, final)
 * plus corridor active-gas counting. Excludes host-only physics modules cleanly.
 * ========================================================================== */
#if !defined(CHIMES_TURB_DIFF_IONS) \
    && !defined(GALSF_ISMDUSTCHEM_MODEL) \
    && !defined(CBE_INTEGRATOR_ON_GAS_MESH)
#define HYDRO_FORCE_GPU_ACTIVE_SUPPORTED 1
#else
#define HYDRO_FORCE_GPU_ACTIVE_SUPPORTED 0
#endif

namespace {
using namespace particle_arena;
constexpr FieldMask hf_reads = fields(FG_GEOM) | fields(FG_HYDRO_PRIM) | fields(FG_GRAD)
    | fields(FG_HYDRO_ACCUM) | fields(FG_TIMEBIN) | fields(FG_THERM_COOL)
#ifdef RADTRANSFER
    | fields(FG_RT)
#endif
    ;
constexpr FieldMask hf_pair_writes = fields(FG_HYDRO_ACCUM) | fields(FG_TIMEBIN)
#ifdef MAGNETIC
    | fields(FG_GRAD)
#endif
#ifdef RADTRANSFER
    | fields(FG_RT)
#endif
    ;
constexpr FieldMask hf_final_writes = fields(FG_HYDRO_ACCUM) | fields(FG_HYDRO_PRIM) | fields(FG_THERM_COOL)
#ifdef MAGNETIC
    | fields(FG_GRAD)
#endif
#ifdef RADTRANSFER
    | fields(FG_RT)
#endif
    ;
static_assert((hf_final_writes & fields(FG_TIMEBIN)) == 0,
              "hf_final_writes must stay disjoint from hydro_reverse FG_TIMEBIN writes");

/* Field-level disjointness invariant for overlapping hydro_force_final_gpu() with
 * hydro_reverse Round-1 MPI_Waitall (strictly sequential arena phases on default exec):
 *   - Under the guards below, hydro_reverse writes ONLY P[owner].wakeup (FG_TIMEBIN)
 *     and runs AFTER hydro_force_final_gpu() on the same default execution stream.
 *   - hydro_force_final_one() reads P[i].TimeBin (via get_particle_timestep_in_physical,
 *     never P[i].wakeup) and writes ONLY hf_final_writes (zero FG_TIMEBIN writes).
 *   - Kept active under GIZMO_GPU_ARENA_DEBUG so arena checks validate the overlap. */
#if HYDRO_FORCE_GPU_ACTIVE_SUPPORTED \
    && !defined(HYDRO_MESHLESS_FINITE_VOLUME) \
    && !defined(HYDRO_REGULAR_GRID_CONSERVED_UPDATE) \
    && !defined(HYDRO_EXPLICIT_SWEPT_VOLUME) \
    && !defined(METALS_EXACT_PAIRWISE_EXCHANGE) \
    && !defined(BOX_BND_PARTICLES) \
    && !defined(TURB_DRIVING) \
    && !defined(HYDRO_DIFFERENTIABLE) \
    && !defined(OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS) \
    && !(defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)) \
    && !defined(GHOST_WRITE_DETECTOR)
#define HF_OVERLAP_FINAL_WITH_REVERSE_SUPPORTED 1
#else
#define HF_OVERLAP_FINAL_WITH_REVERSE_SUPPORTED 0
#endif
}
bool HydroForceSpec::device_writeback_enabled(const neighbor_loop_args& /*args*/, int num_active)
{
#if HYDRO_FORCE_GPU_ACTIVE_SUPPORTED
    return (num_active > 0
            && gizmo_particle_storage_is_device_resident());
#else
    (void)num_active;
    return false;
#endif
}

void HydroForceSpec::apply_active_writeback_device(const neighbor_loop_args& /*args*/,
                                                   const int *d_active_chunk,
                                                   int /*chunk_offset*/,
                                                   int chunk_count,
                                                   const AccumData *d_accums,
                                                   struct particle_data *P_canon,
                                                   struct gas_cell_data *CellP_canon)
{
#if HYDRO_FORCE_GPU_ACTIVE_SUPPORTED
    if(chunk_count <= 0) { return; }
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(hf_reads, hf_pair_writes, "hf_dev_wb");
    auto *kp = phase.p;
    auto *kc = phase.cell;
    (void)P_canon;
    (void)CellP_canon;
#ifdef EOS_ELASTIC
    const double cf_atime3 = All.cf_atime * All.cf_atime * All.cf_atime;
    int invalid_face_sum_count = 0;
    Kokkos::parallel_reduce("hf_dev_wb", Kokkos::RangePolicy<>(0, chunk_count), KOKKOS_LAMBDA(const int kk, int &l_invalid) {
#else
    Kokkos::parallel_for("hf_dev_wb", chunk_count, KOKKOS_LAMBDA(const int kk) {
#endif
        const int i = d_active_chunk[kk];
        const struct hydro_data_out &out = d_accums[kk];

#if defined(MAGNETIC)
        Vec3<double> dtb_add = out.DtB;
#if defined(MHD_BATTERY_MECHANISMS)
        {
            Vec3<double> dBdt_battery_total = {};
            const double dBdt_phys_to_code = UNIT_TIME_IN_CGS / UNIT_B_IN_GAUSS;
#if (MHD_BATTERY_MECHANISMS & 1)
            {
                const double n_e_cgs = kc[i].n_e();
                const double T_e_cgs = kc[i].T_e();
                if((n_e_cgs > 0) && (T_e_cgs > 0)) {
                    const Vec3<double> g_Te_code = kc[i].Gradients.ElectronTemperature;
                    const Vec3<double> g_ne_code = kc[i].Gradients.ElectronNumberDensity;
                    const double inv_L_cgs = 1.0 / (UNIT_LENGTH_IN_CGS * All.cf_atime);
                    const Vec3<double> g_Te_phys = g_Te_code * inv_L_cgs;
                    const Vec3<double> g_ne_phys = g_ne_code * inv_L_cgs;
                    const double prefac = C_LIGHT_CGS * BOLTZMANN_CGS
                        / (ELECTRONCHARGE_CGS * DMAX(n_e_cgs, MIN_REAL_NUMBER));
                    const Vec3<double> dBdt_Bier_phys_cgs = prefac * cross(g_Te_phys, g_ne_phys);
                    dBdt_battery_total += dBdt_Bier_phys_cgs * dBdt_phys_to_code;
                }
            }
#endif
#if (MHD_BATTERY_MECHANISMS & (2|4|8))
            {
                const double inv_L_cgs = 1.0 / (UNIT_LENGTH_IN_CGS * All.cf_atime);
                Mat3<double> gradE_phys_cgs;
                for(int kr = 0; kr < 3; kr++) {
                    for(int kc_i = 0; kc_i < 3; kc_i++) {
                        gradE_phys_cgs[kr][kc_i] = ((double)kc[i].Gradients.E_battery_T2[kr][kc_i]) * inv_L_cgs;
                    }
                }
                const Vec3<double> curl_E_phys_cgs = gradE_phys_cgs.curl();
                const Vec3<double> dBdt_T2_phys_cgs = -C_LIGHT_CGS * curl_E_phys_cgs;
                dBdt_battery_total += dBdt_T2_phys_cgs * dBdt_phys_to_code;
            }
#endif
            const double dt_code   = get_particle_timestep_in_physical(i, kp);
            const double V_code    = kp[i].Mass / DMAX(kc[i].Density, MIN_REAL_NUMBER);
            const Vec3<double> B_phys_codeunits = kc[i].Bfield() * All.cf_a2inv;
            const Vec3<double> dB_step          = dBdt_battery_total * dt_code;
            const double dEmag_cell = fabs(dot(B_phys_codeunits, dB_step)) * V_code;
            const double E_internal_cell = kp[i].Mass * kc[i].InternalEnergyPred;
            const double P_thermal_phys  = kc[i].Pressure * All.cf_a3inv;
            const double P_mag_phys      = 0.5 * B_phys_codeunits.norm_sq();
            const double E_pressure_cell = (P_thermal_phys + P_mag_phys) * V_code;
            const double eps = 0.1;
            const double allowed = eps * DMIN(DMAX(E_internal_cell, MIN_REAL_NUMBER),
                                              DMAX(E_pressure_cell, MIN_REAL_NUMBER));
            if((dEmag_cell > allowed) && (dEmag_cell > 0)) {
                const double scale = allowed / dEmag_cell;
                dBdt_battery_total *= scale;
            }
            kc[i].DtB_battery_magnitude = (MyFloat) sqrt(dBdt_battery_total.norm_sq());
            dtb_add += dBdt_battery_total * (V_code / DMAX(All.cf_a3inv, MIN_REAL_NUMBER));
        }
#endif
#endif

        kc[i].HydroAccel       += out.Acc;
        kc[i].DtInternalEnergy += out.DtInternalEnergy;
#if defined(HYDRO_EXPLICIT_SWEPT_VOLUME) || defined(GENERAL_RELATIVITY)
        kc[i].DtVolume         += out.DtVolume;
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
        kc[i].dVolume          += out.dVolume;
#endif
#if defined(TWO_TEMPERATURE_PLASMA) && (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
        kc[i].DtInternalEnergy_FromConduction += out.DtInternalEnergy_FromConduction;
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        kc[i].DtMass       += out.DtMass;
        kc[i].dMass        += out.dMass;
        kc[i].GravWorkTerm += out.GravWorkTerm;
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
        kc[i].dHydroMomentum += out.dHydroMomentum;
        kc[i].dHydroEnergy   += out.dHydroEnergy;
#endif
#endif
        {
            const double max_sig = fmax((double)out.MaxSignalVel, kc[i].effective_soundspeed());
            if(kc[i].MaxSignalVel < max_sig) { kc[i].MaxSignalVel = (MyFloat)max_sig; }
        }
#ifdef OUTPUT_SHOCK_MACH_NUMBER
        if(kc[i].ShockMachNumber < out.MaxShockMachNumber) { kc[i].ShockMachNumber = out.MaxShockMachNumber; }
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
        if(kc[i].MaxKineticEnergyNgb < out.MaxKineticEnergyNgb) { kc[i].MaxKineticEnergyNgb = out.MaxKineticEnergyNgb; }
#endif
#if defined(EOS_ELASTIC) && defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS)
        if(out.ElasticImpedanceNeighbour) { kc[i].ElasticImpedanceNeighbour = 1; }
#endif
#ifdef EOS_ELASTIC
        {
            const double face_signal_sum = out.ElasticFaceSignalSum;
            if(!(face_signal_sum >= 0) || !isfinite(face_signal_sum)) {
                l_invalid = 1;
                kc[i].ElasticFiniteVolumeTimestep = 0;
            } else {
                kc[i].ElasticFiniteVolumeTimestep = (face_signal_sum > 0) ? (kp[i].Mass / kc[i].Density * cf_atime3 / face_signal_sum) : 0;
            }
        }
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
        for(int k = 0; k < NUM_METAL_SPECIES; k++) { kc[i].Dyield[k] += out.Dyield[k]; }
#endif
#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
        for(int k = 0; k < N_RT_FREQ_BINS; k++) { kc[i].Dt_Rad_E_gamma[k] += out.Dt_Rad_E_gamma[k]; }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        for(int k = 0; k < N_RT_FREQ_BINS; k++) { kc[i].Dt_Rad_Flux[k] += out.Dt_Rad_Flux[k]; }
#endif
#if defined(RT_INFRARED)
        kc[i].Dt_Rad_E_gamma_T_weighted_IR += out.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#if defined(RT_EVOLVE_INTENSITIES)
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
            for(int k_dir = 0; k_dir < N_RT_INTENSITY_BINS; k_dir++) {
                kc[i].Dt_Rad_Intensity[k][k_dir] += out.Dt_Rad_Intensity[k][k_dir];
            }
        }
#endif
#endif
#if defined(MAGNETIC)
        kc[i].DtB       += dtb_add;
        kc[i].Face_Area += out.Face_Area;
        kc[i].divB      += out.divB;
#if defined(DIVBCLEANING_DEDNER)
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        kc[i].DtPhi += out.DtPhi;
#endif
        kc[i].DtB_PhiCorr += out.DtB_PhiCorr;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
        kc[i].Face_DivVel_ForAdOps += out.Face_DivVel_ForAdOps;
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)
        kc[i].DtCREgyNewInjectionFromShocks += out.DtCREgyNewInjectionFromShocks;
#endif
        for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
            kc[i].DtCosmicRayEnergy[k] += out.DtCosmicRayEnergy[k];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
            kc[i].DtCosmicRay_Number_in_Bin[k] += out.DtCosmicRay_Number_in_Bin[k];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            for(int kAlf = 0; kAlf < 2; kAlf++) { kc[i].DtCosmicRayAlfvenEnergy[k][kAlf] += out.DtCosmicRayAlfvenEnergy[k][kAlf]; }
#endif
        }
#endif
#ifdef EOS_ELASTIC
    }, invalid_face_sum_count);
    if(invalid_face_sum_count != 0) {
        PRINT_WARNING("invalid face signal-speed sum in hf_dev_wb for the finite-volume step limit");
        endrun(1158);
    }
#else
    });
#endif
    device_end(phase);
#else
    (void)d_active_chunk; (void)chunk_count; (void)d_accums; (void)P_canon; (void)CellP_canon;
#endif
}

static int *hf_stage_active_list_dev(const Kokkos::DefaultExecutionSpace &exec, const int *src, int n)
{
    if(n <= 0 || !src) { return nullptr; }
    if(n > g_hf_act_cap || !g_hf_act_dev) {
        int *nb = (int *) gizmo_gpu_alloc_device((size_t)n * sizeof(int), "hf_active_idx_dev");
        if(!nb) { return nullptr; }
        if(g_hf_act_dev) { gizmo_gpu_free_device(g_hf_act_dev); }
        g_hf_act_dev = nb;
        g_hf_act_cap = n;
    }
    try {
        Kokkos::deep_copy(exec,
                          Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_hf_act_dev, (size_t)n),
                          Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(src, (size_t)n));
    } catch(const std::exception &) {
        try { exec.fence("hf_stage_act_err"); }
        catch(const std::exception &) {}
        hf_trim_oversized_act_dev();
        return nullptr;
    }
    return g_hf_act_dev;
}

static KOKKOS_INLINE_FUNCTION void hydro_force_preloop_one(int i, particle_data *P, gas_cell_data *CellP)
{
    if(P[i].Type != 0) {return;}
    [[maybe_unused]] int k = 0;
    CellP[i].MaxSignalVel = MIN_REAL_NUMBER;
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
    CellP[i].CBE_MaxSignalVel = 0;
#ifdef CBE_INTEGRATOR_DUST
    CellP[i].CBE_GrainNumber_dt = 0;
#ifdef GRAIN_EVOLUTION
    for(int s=0;s<GRAIN_NUM_SPECIES;s++) CellP[i].CBE_DustSpeciesMass_dt[s]=0;
#endif
#endif
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
        CellP[i].CBE_basis_out_mass_dt[kb] = 0;
        for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
            CellP[i].CBE_basis_moments_dt[kb][km] = 0;
    }
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++) CellP[i].CBE_Rad_moments_dt[kf][kb][km]=0;
#ifdef RT_INFRARED
    for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) CellP[i].CBE_Rad_IR_S_dt[kb]=0;
#endif
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    {   /* the face fluxes must see the evolved non-ideal field relaxed toward the current from THIS step's gradients, as the
           standard solver uses them: the drift predicted it with the previous step's gradients, which lags the non-ideal
           EMF one step behind the ideal one. Re-predict it from the kicked value over the second half-step with the fresh
           gradients -- the same update the second half-step kick then applies to the kicked value. */
        integertime ti_step = P[i].integertime_step();
        double dt_second_half = (ti_step - ti_step/2) * unit_integertime_in_physical(i, P);
        CellP[i].NonIdealMHDFluxPred = CellP[i].NonIdealMHDFlux;
        nonideal_mhd_flux_update_driftkick(i, dt_second_half, 1, P, CellP);
    }
#endif
#ifdef OUTPUT_SHOCK_MACH_NUMBER
    CellP[i].ShockMachNumber = 0;
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
    CellP[i].MaxKineticEnergyNgb = MIN_REAL_NUMBER;
#endif
    CellP[i].DtInternalEnergy = 0; //CellP[i].dInternalEnergy = 0;//manifest-indiv-timestep-debug//
#if defined(TWO_TEMPERATURE_PLASMA) && (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
    CellP[i].DtInternalEnergy_FromConduction = 0;
#endif
    CellP[i].HydroAccel = {};
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[i].DtMass = 0; CellP[i].GravWorkTerm = {};
#if !HYDRO_REGULAR_GRID_CONSERVED_UPDATE
    CellP[i].dMass = 0;
#endif
#endif
#ifdef GENERAL_RELATIVITY
    CellP[i].DtVolume = 0; CellP[i].DtMomentum = {}; CellP[i].DtEnergy = 0;
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
    CellP[i].DtVolume = 0; CellP[i].dVolume = 0;
#endif
#if defined(EOS_ELASTIC) && defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS)
    CellP[i].ElasticImpedanceNeighbour = 0; /* set again by this force evaluation; an inactive cell keeps its value */
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    for(k=0;k<NUM_METAL_SPECIES;k++) {CellP[i].Dyield[k] = 0;}
#endif
#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
    for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_E_gamma[k] = 0;}
#if defined(TRANSPORT_SUBCYCLE) && defined(RT_RAD_PRESSURE_FORCES) /* the work array exists only with radiation pressure */
    for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_E_gamma_Work[k] = 0;}
#endif
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_Flux[k] = {};}
#endif
#if defined(RT_INFRARED)
    CellP[i].Dt_Rad_E_gamma_T_weighted_IR = 0;
#endif
#if defined(RT_EVOLVE_INTENSITIES)
    for(k=0;k<N_RT_FREQ_BINS;k++) {int k_dir; for(k_dir=0;k_dir<N_RT_INTENSITY_BINS;k_dir++) {CellP[i].Dt_Rad_Intensity[k][k_dir] = 0;}}
#endif
#endif
#ifdef MAGNETIC
    CellP[i].divB = 0; CellP[i].Face_Area = {};
#ifdef DIVBCLEANING_DEDNER
    CellP[i].DtB_PhiCorr = {};
#endif
#ifndef HYDRO_SPH
    CellP[i].DtB = {};
#ifdef DIVBCLEANING_DEDNER
    CellP[i].DtPhi = 0;
#endif
#endif
#endif // magnetic //
#ifdef COSMIC_RAY_FLUID
    CellP[i].Face_DivVel_ForAdOps = 0;
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)
    CellP[i].DtCREgyNewInjectionFromShocks = 0;
#endif
    for(k=0;k<N_CR_PARTICLE_BINS;k++)
    {
        CellP[i].DtCosmicRayEnergy[k] = 0;
#if defined(TRANSPORT_SUBCYCLE) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
        CellP[i].DtCosmicRayEnergy_StreamingLoss[k] = 0;
#endif
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        CellP[i].DtCosmicRay_Number_in_Bin[k] = 0;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        int kAlf; for(kAlf=0;kAlf<2;kAlf++) {CellP[i].DtCosmicRayAlfvenEnergy[k][kAlf] = 0;}
#endif
    }
#endif
    P[i].wakeup = 0;
}

void hydro_force_preloop_host()
{
    particle_arena::wait_host_ready(hf_reads | hf_pair_writes, "hf_preloop_host");
    step_materialize_active();
    OTH_HOST_ACQ_IF(!ActiveParticleList.empty());
    OTH_HOT_DEP_IF(!ActiveParticleList.empty());
#ifdef _OPENMP
    const int chunk = gizmo_omp_particle_chunk((long long) ActiveParticleList.size());
#pragma omp parallel for schedule(dynamic, chunk)
#endif
    for(int slot = 0; slot < (int)ActiveParticleList.size(); ++slot) {
        hydro_force_preloop_one(ActiveParticleList[slot], P, CellP);
    }
}

int hydro_force_preloop_gpu(void)
{
#if !HYDRO_FORCE_GPU_ACTIVE_SUPPORTED
    return 0;
#else
    if(!gizmo_particle_storage_device_reads_in_place() || gizmo_gpu_default_space_is_host()) {return 0;}
    StepActiveDeviceView step_active;
    const bool native = step_borrow_active_device(step_active);
    const auto *csr = gizmo_hydro_corridor_external_csr(false);
    const bool borrowed = !native && csr && csr->device && csr->device->d_active && gizmo_sym_all_active_gas_eligible;
    const bool resident_rows = native || borrowed;
    if(!resident_rows) {step_materialize_active();}
    const int rows = native ? step_active.count : (borrowed ? csr->num_active : (int)ActiveParticleList.size());
    if(rows <= 0) {return 1;}
    const bool discrete_rows = resident_rows && !gizmo_gpu_memory_is_host_coherent();
    if(!discrete_rows && (rows < 256 || (!native && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, rows)))) {
        return 0;
    }
    const Kokkos::DefaultExecutionSpace exec;
    const int *d_act = borrowed ? csr->device->d_active
                               : (native ? step_active.ids : hf_stage_active_list_dev(exec, ActiveParticleList.data(), rows));
    if(!d_act) { return 0; }
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(hf_reads, hf_pair_writes, "hf_preloop_gpu");
    auto *kp = phase.p;
    auto *kc = phase.cell;
    try {
    Kokkos::parallel_for("hf_preloop_gpu", Kokkos::RangePolicy<>(exec, 0, rows), KOKKOS_LAMBDA(const int idx) {
        hydro_force_preloop_one(d_act[idx], kp, kc);
    });
    device_end(phase);
    /* The planned device pack is ordered after this reset on the default stream.
     * A host pack or a full reimport calls the host-pack preparation first. */
#ifdef HYDRO_CORRIDOR_COMPACT_PRE_HYDRO_REFRESH
    const bool queue = resident_rows && csr && (discrete_rows || borrowed) &&
                       (NTask == 1 || ghost_corridor_plan_is_valid());
#else
    const bool queue = resident_rows && csr && (discrete_rows || borrowed) && NTask == 1;
#endif
    if(!queue) {exec.fence("hf_preloop_gpu");}
    gizmo_gpu_check_last_error("hf_preloop_gpu", rows, 0);
    if(!queue) {hf_trim_oversized_act_dev();}
    return 1;
    } catch(const std::exception &) {
        if(phase.p) {device_end(phase);}
        try { exec.fence("hf_preloop_gpu_err"); }
        catch(const std::exception &) {}
        hf_trim_oversized_act_dev();
        if(native) {
            gizmo_request_controlled_stop(90009001, "hf_preloop_gpu: kernel launch or fence failed", __FILE__, __LINE__, __FUNCTION__);
            return 1;
        }
        return 0;
    }
#endif
}

static KOKKOS_INLINE_FUNCTION void hydro_force_final_one(int i, particle_data *P, gas_cell_data *CellP)
{
    if(P[i].Type != 0 || !(P[i].Mass > 0)) {return;}
    [[maybe_unused]] int k = 0;
    [[maybe_unused]] const double k_fac_mu = 1.0 / All.cf_atime;
    [[maybe_unused]] const double dt = get_particle_timestep_in_physical(i, P);

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    /* signal velocity needs to include rate of gas flow -over- the resolution element, which can be non-zero here */
#ifdef GENERAL_RELATIVITY
    CellP[i].MaxSignalVel *= CellP[i].gr.alpha; /* GR: convert to dx/dt (accounting for the lapse) */
#endif
    double v2_p = CellP[i].MaxSignalVel*CellP[i].MaxSignalVel + (CellP[i].VelPred - CellP[i].ParticleVel).norm_sq();
    CellP[i].MaxSignalVel = sqrt(v2_p);
#ifdef GENERAL_RELATIVITY
    CellP[i].MaxSignalVel /= CellP[i].gr.alpha; /* and back to v */
#endif
#endif

#if defined(MAGNETIC)
    /* need to subtract out the source terms proportional to the (non-zero) B-field divergence; to stabilize the scheme */
    {
        Vec3<double> Bi = CellP[i].Bfield() * All.cf_a2inv;
#ifndef HYDRO_SPH
        /* this part of the induction equation has to do with advection of div-B, it is not present in SPH */
        CellP[i].DtB -= CellP[i].divB * (CellP[i].VelPred/All.cf_atime);
#endif
        CellP[i].HydroAccel -= CellP[i].divB * Bi;
        CellP[i].DtInternalEnergy -= CellP[i].divB * dot(CellP[i].VelPred/All.cf_atime, Bi);
    }

    double magnorm_closure = Get_DtB_FaceArea_Limiter_impl(i, dt, P, CellP);

#if defined(DIVBCLEANING_DEDNER) && !defined(HYDRO_SPH)
    // ok now deal with the divB correction forces and damping fields //
    double tolerance_for_correction,db_vsig_h_norm;
    tolerance_for_correction = 10.0;
    db_vsig_h_norm = 0.1; // can be as low as 0.03 //
    double DtB_PhiCorr=0,DtB_UnCorr=0,db_vsig_h=0,PhiCorr_Norm=1.0;
    for(k=0; k<3; k++)
    {
        DtB_UnCorr += CellP[i].DtB[k] * CellP[i].DtB[k]; // physical units //
        db_vsig_h = db_vsig_h_norm * (CellP[i].BPred[k]*All.cf_atime) * (0.5*CellP[i].MaxSignalVel) / (P[i].Get_Particle_Size()*All.cf_atime);
        DtB_UnCorr += db_vsig_h * db_vsig_h;
        DtB_PhiCorr += CellP[i].DtB_PhiCorr[k] * CellP[i].DtB_PhiCorr[k];
    }

    /* take a high power of these: here we'll use 4, so it works like a threshold */
    DtB_UnCorr*=DtB_UnCorr; DtB_PhiCorr*=DtB_PhiCorr; tolerance_for_correction *= tolerance_for_correction;
    /* now re-normalize the correction term if its unacceptably large */
    if((DtB_PhiCorr > 0)&&(!isnan(DtB_PhiCorr))&&(DtB_UnCorr>0)&&(!isnan(DtB_UnCorr))&&(tolerance_for_correction>0)&&(!isnan(tolerance_for_correction)))
    {

        if(DtB_PhiCorr > tolerance_for_correction * DtB_UnCorr) {PhiCorr_Norm *= tolerance_for_correction * DtB_UnCorr / DtB_PhiCorr;}
        CellP[i].DtB += PhiCorr_Norm * CellP[i].DtB_PhiCorr;
        CellP[i].DtInternalEnergy += PhiCorr_Norm * dot(CellP[i].DtB_PhiCorr, CellP[i].Bfield() * All.cf_a2inv);
    }

#ifdef HYDRO_MESHLESS_FINITE_VOLUME // mass-based phi-flux
    CellP[i].DtPhi *= magnorm_closure;
#else
    CellP[i].DtPhi = 0;
#endif
    if((!isnan(CellP[i].divB))&&(P[i].KernelRadius>0)&&(CellP[i].divB!=0)&&(CellP[i].Density>0))
    {
        double tmp_ded = 0.5 * CellP[i].MaxSignalVel / (k_fac_mu*All.cf_atime); // has units of v_physical now
        /* do a check to make sure divB isn't something wildly divergent (owing to particles being too close) */
        Vec3<double> Bfield_i = CellP[i].BPred * (CellP[i].Density / P[i].Mass);
        double b2_max = Bfield_i.norm_sq();
        b2_max = 100.0 * fabs( sqrt(b2_max) * All.cf_a2inv * P[i].Mass / (CellP[i].Density*All.cf_a3inv) * 1.0 / (P[i].KernelRadius*All.cf_atime) );
        if(fabs(CellP[i].divB) > b2_max) {CellP[i].divB *= b2_max / fabs(CellP[i].divB);}
        /* ok now can apply this to get the growth rate of phi */
        // CellP[i].DtPhi -= tmp_ded * tmp_ded * All.DivBcleanHyperbolicSigma * CellP[i].divB;
        CellP[i].DtPhi -= tmp_ded * tmp_ded * All.DivBcleanHyperbolicSigma * CellP[i].divB * CellP[i].Density*All.cf_a3inv; // mass-based phi-flux
    }
#endif
#endif // MAGNETIC


#ifdef GENERAL_RELATIVITY
    /* GR: keep the rates of the conserved variables for the kick (the conversion to primitives is done in the GR kick/predict) */
    CellP[i].DtMomentum = CellP[i].HydroAccel;
    CellP[i].DtEnergy = CellP[i].DtInternalEnergy;
#else
    /* we calculated the flux of conserved variables: these are used in the kick operation. But for
     intermediate drift operations, we need the primive variables, so reduce to those here
     (remembering that v_phys = v_code/All.cf_atime, for the sake of doing the unit conversions to physical) */
    {Vec3<double> vel_phys = CellP[i].VelPred / All.cf_atime;
    CellP[i].DtInternalEnergy -= dot(vel_phys, CellP[i].HydroAccel);
    /* we solved for total energy flux (and remember, HydroAccel is still momentum -- keep units straight here!) */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[i].DtInternalEnergy += 0.5 * vel_phys.norm_sq() * CellP[i].DtMass;
    CellP[i].HydroAccel -= vel_phys * CellP[i].DtMass; /* we solved for momentum flux */
#endif
    CellP[i].HydroAccel /= P[i].Mass;} /* we solved for momentum flux */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[i].DtInternalEnergy -= CellP[i].InternalEnergyPred * CellP[i].DtMass;
#endif
#ifdef MAGNETIC
#ifndef HYDRO_SPH
    CellP[i].DtInternalEnergy -= dot(CellP[i].Bfield() * All.cf_a2inv, CellP[i].DtB);
#endif
    CellP[i].DtB *= magnorm_closure;
#endif
    CellP[i].DtInternalEnergy /= P[i].Mass;
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && defined(TWO_TEMPERATURE_PLASMA) && (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
    CellP[i].DtInternalEnergy_FromConduction /= P[i].Mass;
#endif
    /* ok, now: HydroAccel = dv/dt, DtInternalEnergy = du/dt (energy per unit mass) */
#endif // GENERAL_RELATIVITY
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
    /* Conserved Mass/Momentum/Energy updates are applied directly in the
     * closing kick (mode == 1) via dMass/dHydroMomentum/dHydroEnergy;
     * zero primitive hydro rates here so drift/kick only integrate any
     * auxiliary non-hydro source terms added below (RT, CR, Hubble). */
    CellP[i].HydroAccel = {};
    CellP[i].DtInternalEnergy = 0;
    CellP[i].DtMass = 0;
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[i].GravWorkTerm /= P[i].Mass; /* now GravWorkTerm.g = du/dt from mass moved through the potential */
#endif

    /* zero out hydrodynamic PdV work terms if the particle is at the maximum smoothing, these will be incorrect */
    if(P[i].KernelRadius >= 0.99*All.MaxKernelRadius) {
        CellP[i].DtInternalEnergy = 0;
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && defined(TWO_TEMPERATURE_PLASMA) && (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
        CellP[i].DtInternalEnergy_FromConduction = 0;
#endif
    }

    // need to explicitly include adiabatic correction from the hubble-flow (for drifting) here //
    if(All.ComovingIntegrationOn) {CellP[i].DtInternalEnergy -= 3*(CellP[i].Gamma-1) * CellP[i].InternalEnergyPred * All.cf_hubble_a;}
    // = du/dlna -3*(gamma-1)*u ; then dlna/dt = H(z) =  All.cf_hubble_a //


#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX) && !defined(RT_RADPRESSURE_IN_HYDRO) && !defined(CBE_INTEGRATOR_RADIATION) /* // -- moved for OTVET+FLD to drift-kick operation to deal with limiters more accurately -- // */
    /* calculate the radiation pressure force */
    Vec3<double> radacc = {}; int kfreq;
    double dt_rt = dt; /* the interval over which the radiation is updated once: the sub-step when the transport is subcycled */
#ifdef TRANSPORT_SUBCYCLE
    if(All.Transport_Subcycle_dt_fraction > 0) {dt_rt *= All.Transport_Subcycle_dt_fraction;}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    dt_rt = DMAX(dt_rt, DMIN(dt, (double)CellP[i].Transport_Dt_Subcycle)); /* per-cell levels: the cell's radiation is updated about once per its own transport step */
#endif
#endif
    for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++)
    {
#ifdef HYDRO_MULTIFLUID_DM
        if(P[i].FluidType == FLUID_DM) {break;} /* the dark fluid has no coupling to baryonic radiation */
#endif
        double vol_inv = CellP[i].Density*All.cf_a3inv/P[i].Mass, f_kappa_abs = rt_absorb_frac_albedo(i,kfreq, P, CellP), flux_mag=0, erad_i=0, flux_corr=0, work_band=0, rmag=0;
        Vec3<double> vel_i = {}, vdot_h = {}, flux_i = {}, radacc_thisband = {};
        erad_i = CellP[i].Rad_E_gamma_Pred[kfreq]*vol_inv; // radiation energy density, needed below
        flux_i = CellP[i].Rad_Flux_Pred[kfreq] * vol_inv; vel_i = CellP[i].VelPred * (RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS/All.cf_atime); /* c_r/c in the mixed frame; zero in the comoving frame, which has no v.F work term (its P:grad(v) term replaces it) */ flux_mag = flux_i.norm_sq();
        vdot_h = (RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS*C_LIGHT_CODE/C_LIGHT_CODE_REDUCED) * erad_i * (vel_i + CellP[i].ET[kfreq].matvec(vel_i)); // P_rad term + eI term //
        double flux_thin = erad_i * C_LIGHT_CODE_REDUCED; if(flux_mag>0) {flux_mag=sqrt(flux_mag);} else {flux_mag=1.e-20*flux_thin;}
        if(flux_mag > 0) {flux_corr = DMIN(1., flux_thin/flux_mag); // restrict flux here (b/c drifted can exceed physical b/c of integration errors
#if defined(RT_ENABLE_R15_GRADIENTFIX)
            flux_corr = flux_thin/flux_mag; // set to maximum (optically thin limit)
#endif
        }
        double L_particle=P[i].Get_Particle_Size()*All.cf_atime, Sigma_particle=P[i].Mass/(M_PI*L_particle*L_particle), abs_per_kappa_dt=C_LIGHT_CODE_REDUCED*(CellP[i].Density*All.cf_a3inv)*dt_rt; // effective surface density through particle & fractional absorption over timestep
        int checker_int = 0; // normal default: only use the corrections below for bands which dont re-emit to the same band
        checker_int = 1; // actually here and above now changed to use the slabfac corrections for all bands. in the resolved limit this should still be correct because the re-emitted photons should be isotropic: otherwise you run into linear momentum conservation problems. this is only an issue if the source is at the center of the distribution.
        double slabfac_rp=1; if(check_if_absorbed_photons_can_be_reemitted_into_same_band(kfreq)<=checker_int) {slabfac_rp=slab_averaging_function(f_kappa_abs*CellP[i].Rad_Kappa[kfreq]*Sigma_particle) * slab_averaging_function(f_kappa_abs*CellP[i].Rad_Kappa[kfreq]*abs_per_kappa_dt);} // reduction factor for absorption over dt
        radacc_thisband = (slabfac_rp * (CellP[i].Rad_Kappa[kfreq]/C_LIGHT_CODE_REDUCED)) * (flux_corr * flux_i - vdot_h); rmag = radacc_thisband.norm_sq(); // acceleration term before accounting for the 'work' term, which is calculated separately in the absorption/emission loop
        if(check_if_absorbed_photons_can_be_reemitted_into_same_band(kfreq)<=checker_int && f_kappa_abs > MIN_REAL_NUMBER && rmag > MIN_REAL_NUMBER && dt_rt > 0 && P[i].Mass > 0) { // bands that destroy photons upon absorption (e.g. ionization, dust absorption) should limit the imparted momentum to the total photon momentum available - the flux in the solver normally prevents this but this addresses some edge cases with e.g. pathological ICs, rapidly-varying kappa, etc.
            rmag=sqrt(rmag); double r_from_abs=f_kappa_abs*rmag, abs_dt=rt_absorption_rate(i,kfreq, P, CellP)*dt_rt, dE_abs=erad_i*(1.-exp(-abs_dt)); if(abs_dt<0.01) {dE_abs=erad_i*abs_dt;}
            double rmag_max_abs=dE_abs/(vol_inv*P[i].Mass*C_LIGHT_CODE_REDUCED*dt_rt); if(rmag_max_abs<r_from_abs) {double cfac=1.+(rmag_max_abs-r_from_abs)/rmag; if(cfac>0 && cfac<1) {radacc_thisband *= cfac;}}
        }
        radacc += radacc_thisband; work_band = dot(radacc_thisband, vel_i) * P[i].Mass; // PdV work done by photons [absorbed ones are fully-destroyed, so their loss of energy and momentum is already accounted for by their deletion in this limit -- note that we have to be careful about the RSOL factors here! //
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES
        f_kappa_abs = 0;
#endif
        CellP[i].Dt_Rad_E_gamma[kfreq] += (2.*f_kappa_abs-1.)*work_band; // loss/gain term for the radiation field itself
#ifdef TRANSPORT_SUBCYCLE
        CellP[i].Dt_Rad_E_gamma_Work[kfreq] += (2.*f_kappa_abs-1.)*work_band; // save work term separately for subcycle restoration
#endif
        double du_radwork = (C_LIGHT_CODE/C_LIGHT_CODE_REDUCED) * 2.*f_kappa_abs*work_band / P[i].Mass;
        CellP[i].DtInternalEnergy -= du_radwork; // correct for rsol factor above which reduced vel_i by rsol; -only- add back this term for gas
    }
    /* now actually set the frequency-integrated cell values as needed */
#ifdef RT_RAD_PRESSURE_OUTPUT
    CellP[i].Rad_Accel = radacc; // physical units, as desired
#else
    CellP[i].HydroAccel += radacc; // physical units, as desired
#endif
#endif
#if defined(RT_RADPRESSURE_IN_HYDRO) && !defined(CBE_INTEGRATOR_RADIATION)
    int kfreq; for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++) {
#ifdef HYDRO_MULTIFLUID_DM
        if(P[i].FluidType == FLUID_DM) {break;} /* the dark fluid has no coupling to baryonic radiation */
#endif
        double fac = (1./3.) * CellP[i].flux_limiter(kfreq) * CellP[i].Rad_E_gamma_Pred[kfreq] * P[i].Particle_DivVel*All.cf_a2inv * (1.-2.*rt_absorb_frac_albedo(i, kfreq, P, CellP));
        CellP[i].Dt_Rad_E_gamma[kfreq] -= (C_LIGHT_CODE_REDUCED/C_LIGHT_CODE) * fac; CellP[i].DtInternalEnergy += fac / P[i].Mass; /* exact energy conservation; for appropriate RSOL definitions - careful of terms here where beta arises */
    }
#endif


#if (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE) /* exact exchange is applied once per touched cell after the loop */
    for(k=0;k<NUM_METAL_SPECIES;k++) {P[i].Metallicity[k] = DMAX(P[i].Metallicity[k] + CellP[i].Dyield[k] / P[i].Mass , 0.01*P[i].Metallicity[k]);}
#if defined(GALSF_ISMDUSTCHEM_MODEL) /* update the dust masses from exchange: offsets within Dyield match Metallicity layout */
    {int dc0 = ISMDUSTCHEM_SPECIES_OFFSET_IN_METALLICITY; /* base offset for dustchem in Metallicity/Dyield */
    for(k=0;k<NUM_ISMDUSTCHEM_ELEMENTS;k++) {CellP[i].ISMDustChem_Dust_Metal[k] = DMAX(CellP[i].ISMDustChem_Dust_Metal[k] + CellP[i].Dyield[dc0+k] / P[i].Mass , 0.01*CellP[i].ISMDustChem_Dust_Metal[k]);}
    for(k=0;k<NUM_ISMDUSTCHEM_SOURCES;k++) {CellP[i].ISMDustChem_Dust_Source[k] = DMAX(CellP[i].ISMDustChem_Dust_Source[k] + CellP[i].Dyield[dc0+NUM_ISMDUSTCHEM_ELEMENTS+k] / P[i].Mass , 0.01*CellP[i].ISMDustChem_Dust_Source[k]);}
    for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {CellP[i].ISMDustChem_Dust_Species[k] = DMAX(CellP[i].ISMDustChem_Dust_Species[k] + CellP[i].Dyield[dc0+NUM_ISMDUSTCHEM_ELEMENTS+NUM_ISMDUSTCHEM_SOURCES+k] / P[i].Mass , 0.01*CellP[i].ISMDustChem_Dust_Species[k]);}
#if defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
    for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {
        int l;
        double new_bin_mass, new_bin_number, old_bin_mass;
        for(l=0;l<NUM_ISMDUSTCHEM_SIZE_BINS;l++) {
            new_bin_number = DMAX(CellP[i].ISMDustChem_Dust_NumberInBin[k][l] + CellP[i].Dyield[dc0+NUM_ISMDUSTCHEM_ELEMENTS+NUM_ISMDUSTCHEM_SOURCES+NUM_ISMDUSTCHEM_SPECIES+(k*NUM_ISMDUSTCHEM_SIZE_BINS+l)], 0.01*CellP[i].ISMDustChem_Dust_NumberInBin[k][l]);
            old_bin_mass = get_ISMDustChemEvo_bin_mass(i,k,l, CellP);
            new_bin_mass = DMAX(old_bin_mass + CellP[i].Dyield[dc0+NUM_ISMDUSTCHEM_ELEMENTS+NUM_ISMDUSTCHEM_SOURCES+NUM_ISMDUSTCHEM_SPECIES+(NUM_ISMDUSTCHEM_SPECIES*NUM_ISMDUSTCHEM_SIZE_BINS)+(k*NUM_ISMDUSTCHEM_SIZE_BINS+l)] * UNIT_MASS_IN_CGS, 0.01*old_bin_mass);
            update_ISMDustChemEvo_bin_number_and_slope(i,k,l,new_bin_number,new_bin_mass, CellP);
        }
    }
#endif
    } /* close dc0 scope */
#endif
#endif


#if (defined(COSMIC_RAY_FLUID) && !defined(COOLING_OPERATOR_SPLIT) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES)) || defined(COSMIC_RAY_SUBGRID_LEBRON)
    /* with the spectrum model, we account here the adiabatic heating/cooling of the 'fluid', here, which was solved in the hydro solver but doesn't resolve which portion goes to CRs and which to internal energy, with gamma=GAMMA_COSMICRAY.
       (Not with explicitly-evolved scattering waves: their solver does the whole gas/CR/wave adiabatic exchange itself.) */
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    double P_cr_spec = (1./3.)*CellP[i].SubGrid_CosmicRayEnergyDensity/CellP[i].Density, P_tot_spec = P_cr_spec + (2./3.)*CellP[i].InternalEnergyPred + (1./2.)*pow(CellP[i].Alfven_speed(),2); // just include CR+thermal+magnetic here
    CellP[i].DtInternalEnergy *= (1.-P_cr_spec/P_tot_spec); /* approximate correction, valid to level here [more sophisticated correction can cause problems since the PdV energy isn't actually being taken -out- of the CR field, as it would be if followed explicitly] */
#else
    double gamma_minus_eCR_tmp=0; for(k=0;k<N_CR_PARTICLE_BINS;k++) {gamma_minus_eCR_tmp+=(GAMMA_COSMICRAY(k)-1.)*CellP[i].CosmicRayEnergyPred[k];} // routine below only depends on the total CR energy, not bin-by-bin energies, when we do it this way here
    double dCR_div = CR_calculate_adiabatic_gasCR_exchange_term(i, dt, gamma_minus_eCR_tmp, 1, P, CellP); // this will handle the update below - separate subroutine b/c we want to allow it to appear in a couple different places
    double u0=DMAX(CellP[i].InternalEnergyPred, All.MinEgySpec) , uf=DMAX(u0 - dCR_div/P[i].Mass , All.MinEgySpec); // final updated value of internal energy per above
    CellP[i].DtInternalEnergy += (uf - u0) / (dt + MIN_REAL_NUMBER); // update gas quantities to be used in cooling function
#if !defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) /* the spectrum and scattering-wave solvers apply the CRs' adiabatic term themselves; otherwise the CRs receive here exactly what the gas gave up, shared between bins by their (gamma-1)*E */
    if(gamma_minus_eCR_tmp > 0) {for(k=0;k<N_CR_PARTICLE_BINS;k++) {CellP[i].DtCosmicRayEnergy[k] += ((GAMMA_COSMICRAY(k)-1.)*CellP[i].CosmicRayEnergyPred[k] / gamma_minus_eCR_tmp) * (u0 - uf) * P[i].Mass / (dt + MIN_REAL_NUMBER);}}
#endif
#endif
#endif
#if defined(COSMIC_RAY_FLUID)
    /* energy transfer from CRs to gas due to the streaming instability (mediated by high-frequency Alfven waves, but they thermalize quickly
        (note this is important; otherwise build up CR 'traps' where the gas piles up and cools but is entirely supported by CRs in outer disks) */
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) // handled in separate solver if explicitly evolving the relevant wave families
    for(k=0;k<N_CR_PARTICLE_BINS;k++) {
        double raw_streamfac = CR_get_streaming_loss_rate_coefficient(i, k, P, CellP);
        if(!isfinite(raw_streamfac)) {raw_streamfac = 0.;}
        /* Only positive streaming losses heat gas; negative values represent CR reacceleration and must not also heat gas.
           Saturate the linear rate to match exponential CR depletion (-expm1(-rate*dt)/dt) so gas heating never exceeds Ecr. */
        double streamfac = DMAX(0.0, raw_streamfac);
        double heat_rate = streamfac;
        if(dt > 0. && streamfac * dt > 1.e-6) {heat_rate = -expm1(-DMIN(streamfac * dt, 60.)) / dt;}
        CellP[i].DtInternalEnergy += CellP[i].CosmicRayEnergyPred[k] * heat_rate / P[i].Mass; // make sure to divide by mass here to get the correct units since DtInternalEnergy has been converted to specific energy units (while CR energies are absolute)
#if !defined(CRFLUID_EVOLVE_SPECTRUM)
        double cr_loss_rate = cosmicrayfluid_rsol_corrfac(k) * streamfac;
        if(dt > 0. && cr_loss_rate * dt > 1.e-6) {cr_loss_rate = -expm1(-DMIN(cr_loss_rate * dt, 60.)) / dt;}
        CellP[i].DtCosmicRayEnergy[k] -= CellP[i].CosmicRayEnergyPred[k] * cr_loss_rate; // in the multi-bin formalism, save this operation for the CR cooling ops since can involve bin-to-bin transfer of energy
#ifdef TRANSPORT_SUBCYCLE
        CellP[i].DtCosmicRayEnergy_StreamingLoss[k] = -CellP[i].CosmicRayEnergyPred[k] * cr_loss_rate; // the sub-steps recompute the transport part of DtCosmicRayEnergy and add this back
#endif
#endif
    }
#endif
#if defined(MAGNETIC) // only makes sense to include parallel correction below if all these terms enabled //
    /* 'residual' term from parallel scattering of CRs being not-necessarily-in-equilibrium with a two-moment form of the equations */
    CellP[i].HydroAccel += CR_gas_pressure_force_correction(i, P, CellP);
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)
    if((CellP[i].DtCREgyNewInjectionFromShocks <= 0) || (CellP[i].DtInternalEnergy <= 0) || (P[i].Mass <= 0)) {CellP[i].DtCREgyNewInjectionFromShocks = 0;} // should never be negative, thats an error from above, or a spurious shock detection if dtinternalenergy summed is negative - don't inject here (additional useful check over kernel)
    if(CellP[i].DtCREgyNewInjectionFromShocks > 0) { // do some checks and adjust the internal energy evolution to ensure total energy conservation now
        double dtThermal = CellP[i].DtInternalEnergy * P[i].Mass; // correct back to total energy units
        CellP[i].DtCREgyNewInjectionFromShocks = DMIN(CellP[i].DtCREgyNewInjectionFromShocks, 0.5*dtThermal); // don't allow more than 1/2 of the total internal energy change to go into CRs (should usually be satisfied but since cr injection pairwise, can be violated if shock not well-resolved and flow is chaotic)
        CellP[i].DtInternalEnergy = (dtThermal - CellP[i].DtCREgyNewInjectionFromShocks) / P[i].Mass; // reset the thermal energy budget appropriately, now total energy will be conserved (just locally shifting from one reservoir to another)
    }
#endif
#endif // COSMIC_RAY_FLUID


#ifdef GALSF_SUBGRID_WINDS
    /* if we have winds, we decouple particles briefly if delaytime>0 */
    if(CellP[i].DelayTime > 0)
    {
        CellP[i].HydroAccel = {};
        CellP[i].DtInternalEnergy = 0; //CellP[i].dInternalEnergy = 0;
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && defined(TWO_TEMPERATURE_PLASMA) && (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
        CellP[i].DtInternalEnergy_FromConduction = 0;
#endif
        double windspeed = sqrt(2 * All.WindEnergyFraction * All.FactorSN * All.EgySpecSN / (1 - All.FactorSN) / All.WindEfficiency) * All.Time;
        windspeed *= k_fac_mu;
        double rkern_c = pow(All.WindFreeTravelDensFac * All.PhysDensThresh / (CellP[i].Density * All.cf_a3inv), (1. / 3.));
        CellP[i].MaxSignalVel = rkern_c * DMAX((2 * windspeed), CellP[i].MaxSignalVel);
    }
#endif


#ifdef BOX_BND_PARTICLES
    /* this flag signals all particles with id=0 are frozen (boundary particles) */
    if(P[i].ID == 0)
    {
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        CellP[i].DtMass = 0;
        CellP[i].dMass = 0;
        CellP[i].GravWorkTerm = {};
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
        CellP[i].dHydroMomentum = {};
        CellP[i].dHydroEnergy = 0;
#endif
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
        CellP[i].DtVolume = 0;
        CellP[i].dVolume = 0;
#endif
        CellP[i].DtInternalEnergy = 0;//CellP[i].dInternalEnergy = 0;//manifest-indiv-timestep-debug//
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && defined(TWO_TEMPERATURE_PLASMA) && (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
        CellP[i].DtInternalEnergy_FromConduction = 0;
#endif
        CellP[i].HydroAccel = {};
#ifdef GENERAL_RELATIVITY
        CellP[i].DtEnergy = 0; CellP[i].DtMomentum = {}; CellP[i].DtVolume = 0;
#endif
#ifdef MAGNETIC
        CellP[i].DtB = {};
#ifdef DIVBCLEANING_DEDNER
        CellP[i].DtB_PhiCorr = {};
        CellP[i].DtPhi = 0;
#endif
#endif
#ifdef SPH_BND_BFLD
        CellP[i].B = {};
#endif
    }
#endif

}

void hydro_force_final_host()
{
    step_materialize_active();
    OTH_HOST_ACQ_IF(!ActiveParticleList.empty());
    OTH_HOT_DEP_IF(!ActiveParticleList.empty());
#ifdef _OPENMP
    const int chunk = gizmo_omp_particle_chunk((long long) ActiveParticleList.size());
#pragma omp parallel for schedule(dynamic, chunk)
#endif
    for(int slot = 0; slot < (int)ActiveParticleList.size(); ++slot) {
        hydro_force_final_one(ActiveParticleList[slot], P, CellP);
    }
}

int hydro_force_final_gpu(void)
{
#if !HYDRO_FORCE_GPU_ACTIVE_SUPPORTED
    return 0;
#else
    if(g_hf_final_overlapped_ran) {
        g_hf_final_overlapped_ran = false;
        return 1;
    }
    if(!gizmo_particle_storage_device_reads_in_place() || gizmo_gpu_default_space_is_host()) {return 0;}
    StepActiveDeviceView step_active;
    const bool native = step_borrow_active_device(step_active);
    const auto *csr = gizmo_hydro_corridor_external_csr(false);
    const bool borrowed = !native && csr && csr->device && csr->device->d_active;
    const bool resident_rows = native || borrowed;
    if(!resident_rows) {step_materialize_active();}
    const int rows = native ? step_active.count : (borrowed ? csr->num_active : (int)ActiveParticleList.size());
    if(rows <= 0) {return 1;}
    const bool discrete_rows = resident_rows && !gizmo_gpu_memory_is_host_coherent();
    if(!discrete_rows && (rows < 256 || (!native && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, rows)))) {
        return 0;
    }
    const Kokkos::DefaultExecutionSpace exec;
    const int *d_act = borrowed ? csr->device->d_active
                               : (native ? step_active.ids : hf_stage_active_list_dev(exec, ActiveParticleList.data(), rows));
    if(!d_act) { return 0; }
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(hf_reads, hf_final_writes, "hf_final_gpu");
    auto *kp = phase.p;
    auto *kc = phase.cell;
    try {
#if defined(KOKKOS_ENABLE_HIP)
    using HfFinalPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<256, 2>>;
#else
    using HfFinalPolicy = Kokkos::RangePolicy<>;
#endif
    Kokkos::parallel_for("hf_final_gpu", HfFinalPolicy(exec, 0, rows), KOKKOS_LAMBDA(const int idx) {
        hydro_force_final_one(d_act[idx], kp, kc);
    });
    device_end(phase);
#if !defined(TURB_DRIVING) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE) && !defined(HYDRO_DIFFERENTIABLE)
    /* The next host user is after corridor cleanup (or after kick2 when native
     * step_active.ids is live and the step loop permits deferral). */
    if(borrowed || discrete_rows) {
        if(!g_hf_final_done) {g_hf_final_done = gizmo_gpu_stream_event_create();}
        g_hf_final_pending = g_hf_final_done && gizmo_gpu_stream_event_record(g_hf_final_done) == 0;
        if(g_hf_final_pending) {
            g_hf_final_uses_native_act = native && discrete_rows;
            ++g_hf_final_seq;
        }
    }
#endif
    if(!g_hf_final_pending) {
        exec.fence("hf_final_gpu");
        g_hf_final_uses_native_act = false;
    }
    gizmo_gpu_check_last_error("hf_final_gpu", rows, 0);
    if(!g_hf_final_pending) {hf_trim_oversized_act_dev();}
    return 1;
    } catch(const std::exception &) {
        if(phase.p) {device_end(phase);}
        try { exec.fence("hf_final_gpu_err"); }
        catch(const std::exception &) {}
        hf_trim_oversized_act_dev();
        gizmo_request_controlled_stop(90009001, "hf_final_gpu: kernel launch or fence failed", __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
#endif
}

static void hf_overlap_final_r1_callback(void *)
{
#if HF_OVERLAP_FINAL_WITH_REVERSE_SUPPORTED
    if(g_hf_final_overlapped_ran) {return;}
    if(gizmo_controlled_stop_local_reason() != NULL) {return;}
    if(!gizmo_particle_storage_device_reads_in_place() || gizmo_gpu_default_space_is_host()
       || gizmo_gpu_memory_is_host_coherent()) {return;}
    if(hydro_force_final_gpu()) {
        g_hf_final_overlapped_ran = true;
    }
#endif
}

int hydro_corridor_count_active_gas_gpu(const int *active_list, int n_act,
                                        long long *out_gas_with_mass,
                                        long long *out_gas_all, bool active_on_device)
{
    if(n_act <= 0 || !active_list || !out_gas_with_mass || !out_gas_all) { return 0; }
    if(!gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()
       || (!active_on_device && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n_act))) {
        return 0;
    }
    const Kokkos::DefaultExecutionSpace exec;
    const int *d_act = active_on_device ? active_list : hf_stage_active_list_dev(exec, active_list, n_act);
    if(!d_act) { return 0; }
    using namespace particle_arena;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN), 0, "corridor_active_gas_cnt");
    const struct particle_data *kp = phase.p;
    uint64_t packed = 0;
    try {
        Kokkos::parallel_reduce("corridor_active_gas_cnt", Kokkos::RangePolicy<>(exec, 0, n_act),
            KOKKOS_LAMBDA(const int k, uint64_t &sum) {
                const int ii = d_act[k];
                if(kp[ii].Type == 0) {
                    sum += (1ULL << 32) + ((kp[ii].Mass > 0) ? 1ULL : 0ULL);
                }
            }, packed);   /* a reduction into a host scalar returns complete: no extra fence */
    } catch(const std::exception &) {
        try { exec.fence("corridor_active_gas_cnt_err"); }
        catch(const std::exception &) {}
        device_end(phase);
        if(!active_on_device) {hf_trim_oversized_act_dev();}
        return 0;
    }
    device_end(phase);
    if(!active_on_device) {hf_trim_oversized_act_dev();}
    *out_gas_with_mass = (long long)(packed & 0xFFFFFFFFULL);
    *out_gas_all       = (long long)(packed >> 32);
    return 1;
}

#if defined(HYDRO_CORRIDOR_COMPACT_IMPORT) || defined(HYDRO_CORRIDOR_COMPACT_PRE_HYDRO_REFRESH)
/* Strict-aliasing-safe cooperative team byte copy/zero with 4-byte aligned fast path for
 * coalesced 32-bit loads/stores across AMD HIP, NVIDIA CUDA NVPTX, and CPU OpenMP. */
template <class TeamMember>
static KOKKOS_INLINE_FUNCTION void hf_team_copy_bytes(const TeamMember &team, void *dst_v, const void *src_v, size_t nbytes)
{
    auto *dst = reinterpret_cast<unsigned char *>(dst_v);
    const auto *src = reinterpret_cast<const unsigned char *>(src_v);
    const size_t nwords = nbytes / sizeof(uint32_t);
    if((((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u)) {
#if defined(__GNUC__) || defined(__clang__)
        auto *da = reinterpret_cast<unsigned char *>(__builtin_assume_aligned(dst, 4));
        const auto *sa = reinterpret_cast<const unsigned char *>(__builtin_assume_aligned(src, 4));
#else
        auto *da = dst;
        const auto *sa = src;
#endif
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nwords), [&](const size_t w) {
            uint32_t val;
            memcpy(&val, sa + w * sizeof(uint32_t), sizeof(uint32_t));
            memcpy(da + w * sizeof(uint32_t), &val, sizeof(uint32_t));
        });
    } else {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nwords), [&](const size_t w) {
            uint32_t val;
            memcpy(&val, src + w * sizeof(uint32_t), sizeof(uint32_t));
            memcpy(dst + w * sizeof(uint32_t), &val, sizeof(uint32_t));
        });
    }
    const size_t rem = nbytes - nwords * sizeof(uint32_t);
    if(rem > 0) {
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            memcpy(dst + nwords * sizeof(uint32_t), src + nwords * sizeof(uint32_t), rem);
        });
    }
}

template <class TeamMember>
static KOKKOS_INLINE_FUNCTION void hf_team_zero_bytes(const TeamMember &team, void *dst_v, size_t nbytes)
{
    auto *dst = reinterpret_cast<unsigned char *>(dst_v);
    const size_t nwords = nbytes / sizeof(uint32_t);
    if((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
#if defined(__GNUC__) || defined(__clang__)
        auto *da = reinterpret_cast<unsigned char *>(__builtin_assume_aligned(dst, 4));
#else
        auto *da = dst;
#endif
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nwords), [&](const size_t w) {
            const uint32_t z = 0;
            memcpy(da + w * sizeof(uint32_t), &z, sizeof(uint32_t));
        });
    } else {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nwords), [&](const size_t w) {
            const uint32_t z = 0;
            memcpy(dst + w * sizeof(uint32_t), &z, sizeof(uint32_t));
        });
    }
    const size_t rem = nbytes - nwords * sizeof(uint32_t);
    if(rem > 0) {
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            memset(dst + nwords * sizeof(uint32_t), 0, rem);
        });
    }
}

template <class TeamMember>
struct HfTeamCopyPolicy {
    const TeamMember &team;
    template <class T>
    KOKKOS_INLINE_FUNCTION void copy(T &dst, const T &src) const {
        if constexpr (sizeof(T) >= 32) {
            hf_team_copy_bytes(team, &dst, &src, sizeof(T));
        } else {
            Kokkos::single(Kokkos::PerTeam(team), [&]() { dst = src; });
        }
    }
    template <class T, size_t N>
    KOKKOS_INLINE_FUNCTION void copy(T (&dst)[N], const T (&src)[N]) const {
        copy_bytes(dst, src, sizeof(dst));
    }
    KOKKOS_INLINE_FUNCTION void copy_bytes(void *dst, const void *src, size_t nbytes) const {
        if(nbytes >= 32) {
            hf_team_copy_bytes(team, dst, src, nbytes);
        } else {
            Kokkos::single(Kokkos::PerTeam(team), [&]() { memcpy(dst, src, nbytes); });
        }
    }
    template <class T>
    KOKKOS_INLINE_FUNCTION void zero(T &dst) const {
        Kokkos::single(Kokkos::PerTeam(team), [&]() { dst = 0; });
    }
    KOKKOS_INLINE_FUNCTION void zero_bytes(void *dst, size_t nbytes) const {
        if(nbytes >= 32) {
            hf_team_zero_bytes(team, dst, nbytes);
        } else {
            Kokkos::single(Kokkos::PerTeam(team), [&]() { memset(dst, 0, nbytes); });
        }
    }
};
#endif

#ifdef HYDRO_CORRIDOR_COMPACT_IMPORT
/* A slot of the wire is the record followed by transport bytes (the import's owner index, OTH-06 D3):
   records sit at a stride of rb, which keeps their alignment. */
static inline bool corridor_import_stride_ok(size_t rb)
{
    return rb >= sizeof(struct corridor_import_payload) && rb % alignof(struct corridor_import_payload) == 0;
}

static int corridor_import_pack_finish_deferred(int n)
{
    return gizmo_gpu_check_last_error("corridor_import_pack_dev", n, 0);
}

int corridor_import_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(!corridor_import_stride_ok(rb)
       || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) { return 1; }
    if(n <= 0) { return 1; }
    if((reinterpret_cast<uintptr_t>(d_buf) % alignof(struct corridor_import_payload)) != 0u) { return 0; }
    auto phase = device_begin(fields(FG_COLD_ALL), 0, "corridor_import_pack");
    const auto *P_d = phase.p;
    const auto *C_d = phase.cell;
    const int ngas = N_gas;
    const int ntot = NumPart;
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        const size_t home_off = sizeof(struct corridor_import_payload);
        const bool write_home_tail = (rb >= home_off + sizeof(int));
        const bool pad_home_tail = (rb >= home_off + 2 * sizeof(int));
        Kokkos::parallel_for("corridor_import_pack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                char *rec_buf = d_buf + (size_t)k * rb;
                auto *dst = reinterpret_cast<struct corridor_import_payload *>(rec_buf);
                const int s = d_slots[k];
                /* Zero record cooperatively for deterministic wire padding (exact parity with host). */
                hf_team_zero_bytes(team, dst, sizeof(*dst));
                if(write_home_tail && team.team_rank() == 0) {
                    const int owner = (s >= 0 && s < ntot) ? s : INT_MIN;
                    memcpy(rec_buf + home_off, &owner, sizeof(int));
                    if(pad_home_tail) {
                        const int zero = 0;
                        memcpy(rec_buf + home_off + sizeof(int), &zero, sizeof(int));
                    }
                }
                if(s < 0 || s >= ntot) { return; }
                team.team_barrier();
                const struct particle_data &p = P_d[s];
                const bool is_gas = (p.Type == 0 && s < ngas);
                corridor_import_pack_with_policy(p, is_gas ? &C_d[s] : nullptr, is_gas, *dst,
                                                 HfTeamCopyPolicy<Kokkos::TeamPolicy<Exec>::member_type>{team});
            });
        device_end(phase);
        if(ghost_pack_fence_deferred()) {
            /* Caller immediately chains same-stream D2H + fence + deferred finish (no intervening host acquire). */
            if(gizmo_gpu_check_launch_error("corridor_import_pack_dev", n)) {
                try {exec.fence("corridor_import_pack_launch_err");}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "corridor_import_pack_device: launch-error recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                return -1;
            }
            ghost_pack_note_deferred_launch(corridor_import_pack_finish_deferred, n);
            return 1;
        }
        exec.fence("corridor_import_pack_dev_fence");
        if(gizmo_gpu_check_last_error("corridor_import_pack_dev", n, 0)) { return -1; }
    } catch(...) {
        if(phase.p) {device_end(phase);}
        try { Kokkos::fence("corridor_import_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "corridor_import_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "corridor_import_pack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int corridor_import_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                  const int * /*h_slots*/, int /*class_id*/)
{
    if(!corridor_import_stride_ok(rb)
       || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()) {
        return 0;
    }
    if(n == -2) { return 1; }
    if(!d_slots && !d_buf && n == 0) { return 1; }
    if(n <= 0) { return 1; }
    if((reinterpret_cast<uintptr_t>(d_buf) % alignof(struct corridor_import_payload)) != 0u) { return 0; }
    auto phase = device_begin(0, fields(FG_COLD_ALL), "corridor_import_unpack");
    auto *P_d = phase.p;
    auto *C_d = phase.cell;
    /* Note: during fresh ghost import, NumPart has not yet been incremented by total_recv,
     * so destination slots live in [NumPart_before_ghost, All.MaxPart) (already capacity-checked). */
    const int max_p = All.MaxPart;
    const int max_c = All.MaxPartGas;
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("corridor_import_unpack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                if(s < 0 || s >= max_p) { return; }
                const auto &src = *reinterpret_cast<const struct corridor_import_payload *>(d_buf + (size_t)k * rb);
                /* Branch on immutable wire src.Type (never P_d[s].Type written by PerTeam). */
                const bool is_gas = (src.Type == 0 && s < max_c);
                corridor_import_unpack_with_policy(P_d[s], is_gas ? &C_d[s] : nullptr, is_gas, src,
                                                   HfTeamCopyPolicy<Kokkos::TeamPolicy<Exec>::member_type>{team});
            });
        device_end(phase);
        if(gizmo_gpu_check_launch_error("corridor_import_unpack_dev", n)) { return -1; }
    } catch(...) {
        if(phase.p) {device_end(phase);}
        try { Kokkos::fence("corridor_import_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "corridor_import_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "corridor_import_unpack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}
#endif /* HYDRO_CORRIDOR_COMPACT_IMPORT */

/* ============================================================================
 * merge_accum — peer-rank accum reduction (Mode B remote). Additive for
 * Acc / DtInternalEnergy / DtMass / dMass / GravWorkTerm / Dyield /
 * Dt_Rad_* / DtB / Face_Area / divB / CR fields. MAX for MaxSignalVel /
 * MaxShockMachNumber / MaxKineticEnergyNgb. Mirrors apply_active_writeback's
 * #ifdef coverage exactly so the runner's "merge across peers then apply"
 * fold composes correctly.
 * ========================================================================== */


/* ============================================================================
 * Toplevel: hydro_force
 *
 * Sequence:
 *   1. hydro_force_initial_operations_preloop()  (verbatim host pre-processing)
 *   2. corridor ghost-value refresh, then consume the corridor CSR when
 *      published (Mode A, any rank count — see hydro_corridor.h) OR reuse
 *      gizmo_sym_active_indices (built upstream in gradients toplevel)
 *   3. run_neighbor_loop<HydroForceSpec>(args)  (runner handles ghost
 *      lifecycle bundle + apply_active_writeback + cleanup_device_context's
 *      need_wakeup OR-into-global)
 *   4. hydro_final_operations_and_cleanup()  (verbatim host post-processing)
 *   5. gizmo_hydro_cleanup_symlist_and_ghosts()  (corridor CSR teardown)
 *
 * Empty-globally case: if no active gas anywhere and corridor didn't
 * pre-build a CSR, skip the runner call but still run pre/post + cleanup
 * — same shape as gradients toplevel's nothing_to_do path. The legacy
 * walker also called these even on empty steps.
 * ========================================================================== */

/* Compact ghost record for pre_hydro_force corridor refresh: carries only the
 * fields written between the post-corridor-begin/pre_gradients sync and the
 * hydro_force pair kernel (gradients, diffusion/viscosity/conduction/non-ideal
 * MHD coefficients, RT kappa/flux-limiter, UV self-shielding, MaxSignalVel,
 * wakeup). Builds with exotic post-gradient writers fall back to the full
 * particle+cell refresh. */
#ifdef HYDRO_CORRIDOR_COMPACT_PRE_HYDRO_REFRESH
struct pre_hydro_force_ghost_payload {
    decltype(CellP[0].Gradients) Gradients;
#ifdef GENERAL_RELATIVITY
    decltype(CellP[0].gr) gr;
#endif
    MyFloat MaxSignalVel;
    int     wakeup;
#ifdef EOS_ELASTIC
    decltype(CellP[0].Elastic_Stress_Tensor_Pred) Elastic_Stress_Tensor_Pred;
    decltype(CellP[0].RecentYieldMemory) RecentYieldMemory;
#ifdef EOS_ELASTIC_MELT
    decltype(CellP[0].StrengthFractionPred) StrengthFractionPred;
#endif
#ifdef EOS_DAMAGE_POROSITY
    decltype(CellP[0].Damage) Damage;
    decltype(CellP[0].Distention) Distention;
    decltype(CellP[0].ActiveCracks) ActiveCracks;
#endif
#endif
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
    MyDouble CBE_MaxSignalVel;
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    MyDouble Gradients_CBE_basis_moments[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS][3];
    MyDouble Gradients_CBE_prev_rho[CBE_INTEGRATOR_NBASIS][3];
#endif
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    int     FlagForConstrainedGradients;
    Vec3<MyDouble> Face_Area;
#endif
#ifdef MHD_MODIFIED_GRADIENT
    decltype(CellP[0].MG_cgcoeff)     MG_cgcoeff;
    decltype(CellP[0].MG_piece_token) MG_piece_token;
    decltype(CellP[0].MG_envelope)    MG_envelope;
#ifdef DIVBCLEANING_DEDNER
    decltype(CellP[0].PhiPred)        PhiPred;
#endif
#endif
#ifdef TURB_DIFFUSION
    MyFloat TD_DiffCoeff;
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    int     MetalExchangeNumPairs;
#endif
#if defined(CONDUCTION) || defined(TURB_DIFF_ENERGY)
    MyFloat Kappa_Conduction;
#endif
#if defined(VISCOSITY) || defined(TURB_DIFF_VELOCITY)
    MyFloat Eta_ShearViscosity;
    MyFloat Zeta_BulkViscosity;
#endif
#ifdef MHD_NON_IDEAL
    MyFloat Eta_MHD_OhmicResistivity_Coeff;
    MyFloat Eta_MHD_HallEffect_Coeff;
    MyFloat Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    Vec3<MyFloat> NonIdealMHDFluxPred;
#endif
#ifdef COSMIC_RAY_FLUID
    MyFloat CosmicRayDiffusionCoeff[N_CR_PARTICLE_BINS];
#endif
#ifdef RADTRANSFER
    MyFloat Rad_Kappa[N_RT_FREQ_BINS];
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    MyFloat CBE_Rad_moments_pred[N_RT_FREQ_BINS][CBE_INTEGRATOR_NBASIS][9];
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    float CBE_Rad_gradients[N_RT_FREQ_BINS][CBE_INTEGRATOR_NBASIS][9][3];
#endif
#ifdef RT_INFRARED
    MyFloat CBE_Rad_IR_S_pred[CBE_INTEGRATOR_NBASIS];
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    float CBE_Rad_IR_S_gradients[CBE_INTEGRATOR_NBASIS][3];
#endif
#endif
#endif
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    MyFloat Rad_Flux_Limiter[N_RT_FREQ_BINS];
#endif
#ifdef RT_INFRARED
    MyFloat Radiation_Temperature;
    MyFloat Dust_Temperature;
#endif
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    MyFloat Rad_Flux_UV;
    MyFloat Rad_Flux_EUV;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    Vec3<MyFloat> GradRho;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    MyFloat AGS_zeta;
#endif
#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
    Vec3<MyFloat> Vorticity;
#endif
#ifdef SPH_TP12_ARTIFICIAL_RESISTIVITY
    MyFloat Balpha;
#endif
#if (SINGLE_STAR_SINK_FORMATION & 4)
    MyFloat Density_Relative_Maximum_in_Kernel;
#endif
};

struct HfScalarCopyPolicy {
    template <class T>
    KOKKOS_INLINE_FUNCTION void copy(T &dst, const T &src) const {
        if constexpr (sizeof(T) >= 32) {
            memcpy(&dst, &src, sizeof(T));
        } else {
            dst = src;
        }
    }
    template <class T, size_t N>
    KOKKOS_INLINE_FUNCTION void copy(T (&dst)[N], const T (&src)[N]) const { memcpy(dst, src, sizeof(dst)); }
    KOKKOS_INLINE_FUNCTION void copy_bytes(void *dst, const void *src, size_t nbytes) const { memcpy(dst, src, nbytes); }
};

/* SSOT field-copy visitors for pre_hydro_force_ghost_payload shared by host and GPU TeamPolicy.
 * Callers must zero `p` (pack) before invoking and verify gas slot bounds beforehand. */
template <class CopyPolicy>
KOKKOS_INLINE_FUNCTION
static void pre_hydro_force_pack_with_policy(const struct particle_data &pd, const struct gas_cell_data &cd,
                                             struct pre_hydro_force_ghost_payload &p, const CopyPolicy &cp)
{
    cp.copy_bytes(&p.Gradients, &cd.Gradients, sizeof(p.Gradients));
#ifdef GENERAL_RELATIVITY
    cp.copy(p.gr, cd.gr);
#endif
    cp.copy(p.MaxSignalVel, cd.MaxSignalVel);
    cp.copy(p.wakeup,       pd.wakeup);
#ifdef EOS_ELASTIC
    cp.copy(p.Elastic_Stress_Tensor_Pred, cd.Elastic_Stress_Tensor_Pred);
    cp.copy(p.RecentYieldMemory, cd.RecentYieldMemory);
#ifdef EOS_ELASTIC_MELT
    cp.copy(p.StrengthFractionPred, cd.StrengthFractionPred);
#endif
#ifdef EOS_DAMAGE_POROSITY
    cp.copy(p.Damage, cd.Damage);
    cp.copy(p.Distention, cd.Distention);
    cp.copy(p.ActiveCracks, cd.ActiveCracks);
#endif
#endif
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
    cp.copy(p.CBE_MaxSignalVel, cd.CBE_MaxSignalVel);
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    cp.copy_bytes(p.Gradients_CBE_basis_moments, cd.Gradients_CBE_basis_moments,
                  sizeof(p.Gradients_CBE_basis_moments));
    cp.copy_bytes(p.Gradients_CBE_prev_rho, cd.Gradients_CBE_prev_rho,
                  sizeof(p.Gradients_CBE_prev_rho));
#endif
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    cp.copy(p.FlagForConstrainedGradients, cd.FlagForConstrainedGradients);
    cp.copy(p.Face_Area, cd.Face_Area);
#endif
#ifdef MHD_MODIFIED_GRADIENT
    cp.copy(p.MG_cgcoeff,     cd.MG_cgcoeff);
    cp.copy(p.MG_piece_token, cd.MG_piece_token);
    cp.copy(p.MG_envelope,    cd.MG_envelope);
#ifdef DIVBCLEANING_DEDNER
    cp.copy(p.PhiPred,        cd.PhiPred);
#endif
#endif
#ifdef TURB_DIFFUSION
    cp.copy(p.TD_DiffCoeff, cd.TD_DiffCoeff);
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    cp.copy(p.MetalExchangeNumPairs, cd.MetalExchangeNumPairs);
#endif
#if defined(CONDUCTION) || defined(TURB_DIFF_ENERGY)
    cp.copy(p.Kappa_Conduction, cd.Kappa_Conduction);
#endif
#if defined(VISCOSITY) || defined(TURB_DIFF_VELOCITY)
    cp.copy(p.Eta_ShearViscosity, cd.Eta_ShearViscosity);
    cp.copy(p.Zeta_BulkViscosity, cd.Zeta_BulkViscosity);
#endif
#ifdef MHD_NON_IDEAL
    cp.copy(p.Eta_MHD_OhmicResistivity_Coeff,   cd.Eta_MHD_OhmicResistivity_Coeff);
    cp.copy(p.Eta_MHD_HallEffect_Coeff,         cd.Eta_MHD_HallEffect_Coeff);
    cp.copy(p.Eta_MHD_AmbiPolarDiffusion_Coeff, cd.Eta_MHD_AmbiPolarDiffusion_Coeff);
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    cp.copy(p.NonIdealMHDFluxPred, cd.NonIdealMHDFluxPred);
#endif
#ifdef COSMIC_RAY_FLUID
    cp.copy_bytes(p.CosmicRayDiffusionCoeff, cd.CosmicRayDiffusionCoeff, sizeof(p.CosmicRayDiffusionCoeff));
#endif
#ifdef RADTRANSFER
    cp.copy_bytes(p.Rad_Kappa, cd.Rad_Kappa, sizeof(p.Rad_Kappa));
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    cp.copy_bytes(p.CBE_Rad_moments_pred, cd.CBE_Rad_moments_pred, sizeof(p.CBE_Rad_moments_pred));
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    cp.copy_bytes(p.CBE_Rad_gradients, cd.CBE_Rad_gradients, sizeof(p.CBE_Rad_gradients));
#endif
#ifdef RT_INFRARED
    cp.copy_bytes(p.CBE_Rad_IR_S_pred, cd.CBE_Rad_IR_S_pred, sizeof(p.CBE_Rad_IR_S_pred));
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    cp.copy_bytes(p.CBE_Rad_IR_S_gradients, cd.CBE_Rad_IR_S_gradients, sizeof(p.CBE_Rad_IR_S_gradients));
#endif
#endif
#endif
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    cp.copy_bytes(p.Rad_Flux_Limiter, cd.Rad_Flux_Limiter, sizeof(p.Rad_Flux_Limiter));
#endif
#ifdef RT_INFRARED
    cp.copy(p.Radiation_Temperature, cd.Radiation_Temperature);
    cp.copy(p.Dust_Temperature,      cd.Dust_Temperature);
#endif
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    cp.copy(p.Rad_Flux_UV,  cd.Rad_Flux_UV);
    cp.copy(p.Rad_Flux_EUV, cd.Rad_Flux_EUV);
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    cp.copy(p.GradRho, pd.GradRho);
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    cp.copy(p.AGS_zeta, pd.AGS_zeta);
#endif
#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
    cp.copy(p.Vorticity, cd.Vorticity);
#endif
#ifdef SPH_TP12_ARTIFICIAL_RESISTIVITY
    cp.copy(p.Balpha, cd.Balpha);
#endif
#if (SINGLE_STAR_SINK_FORMATION & 4)
    cp.copy(p.Density_Relative_Maximum_in_Kernel, cd.Density_Relative_Maximum_in_Kernel);
#endif
}

template <class CopyPolicy>
KOKKOS_INLINE_FUNCTION
static void pre_hydro_force_unpack_with_policy(struct particle_data &pd, struct gas_cell_data &cd,
                                               const struct pre_hydro_force_ghost_payload &p, const CopyPolicy &cp)
{
    cp.copy_bytes(&cd.Gradients, &p.Gradients, sizeof(cd.Gradients));
#ifdef GENERAL_RELATIVITY
    cp.copy(cd.gr, p.gr);
#endif
    cp.copy(cd.MaxSignalVel, p.MaxSignalVel);
    cp.copy(pd.wakeup,       p.wakeup);
#ifdef EOS_ELASTIC
    cp.copy(cd.Elastic_Stress_Tensor_Pred, p.Elastic_Stress_Tensor_Pred);
    cp.copy(cd.RecentYieldMemory, p.RecentYieldMemory);
#ifdef EOS_ELASTIC_MELT
    cp.copy(cd.StrengthFractionPred, p.StrengthFractionPred);
#endif
#ifdef EOS_DAMAGE_POROSITY
    cp.copy(cd.Damage, p.Damage);
    cp.copy(cd.Distention, p.Distention);
    cp.copy(cd.ActiveCracks, p.ActiveCracks);
#endif
#endif
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
    cp.copy(cd.CBE_MaxSignalVel, p.CBE_MaxSignalVel);
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    cp.copy_bytes(cd.Gradients_CBE_basis_moments, p.Gradients_CBE_basis_moments,
                  sizeof(p.Gradients_CBE_basis_moments));
    cp.copy_bytes(cd.Gradients_CBE_prev_rho, p.Gradients_CBE_prev_rho,
                  sizeof(p.Gradients_CBE_prev_rho));
#endif
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    cp.copy(cd.FlagForConstrainedGradients, p.FlagForConstrainedGradients);
    cp.copy(cd.Face_Area, p.Face_Area);
#endif
#ifdef MHD_MODIFIED_GRADIENT
    cp.copy(cd.MG_cgcoeff,     p.MG_cgcoeff);
    cp.copy(cd.MG_piece_token, p.MG_piece_token);
    cp.copy(cd.MG_envelope,    p.MG_envelope);
#ifdef DIVBCLEANING_DEDNER
    cp.copy(cd.PhiPred,        p.PhiPred);
#endif
#endif
#ifdef TURB_DIFFUSION
    cp.copy(cd.TD_DiffCoeff, p.TD_DiffCoeff);
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    cp.copy(cd.MetalExchangeNumPairs, p.MetalExchangeNumPairs);
#endif
#if defined(CONDUCTION) || defined(TURB_DIFF_ENERGY)
    cp.copy(cd.Kappa_Conduction, p.Kappa_Conduction);
#endif
#if defined(VISCOSITY) || defined(TURB_DIFF_VELOCITY)
    cp.copy(cd.Eta_ShearViscosity, p.Eta_ShearViscosity);
    cp.copy(cd.Zeta_BulkViscosity, p.Zeta_BulkViscosity);
#endif
#ifdef MHD_NON_IDEAL
    cp.copy(cd.Eta_MHD_OhmicResistivity_Coeff,   p.Eta_MHD_OhmicResistivity_Coeff);
    cp.copy(cd.Eta_MHD_HallEffect_Coeff,         p.Eta_MHD_HallEffect_Coeff);
    cp.copy(cd.Eta_MHD_AmbiPolarDiffusion_Coeff, p.Eta_MHD_AmbiPolarDiffusion_Coeff);
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    cp.copy(cd.NonIdealMHDFluxPred, p.NonIdealMHDFluxPred);
#endif
#ifdef COSMIC_RAY_FLUID
    cp.copy_bytes(cd.CosmicRayDiffusionCoeff, p.CosmicRayDiffusionCoeff, sizeof(cd.CosmicRayDiffusionCoeff));
#endif
#ifdef RADTRANSFER
    cp.copy_bytes(cd.Rad_Kappa, p.Rad_Kappa, sizeof(cd.Rad_Kappa));
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    cp.copy_bytes(cd.CBE_Rad_moments_pred, p.CBE_Rad_moments_pred, sizeof(p.CBE_Rad_moments_pred));
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    cp.copy_bytes(cd.CBE_Rad_gradients, p.CBE_Rad_gradients, sizeof(p.CBE_Rad_gradients));
#endif
#ifdef RT_INFRARED
    cp.copy_bytes(cd.CBE_Rad_IR_S_pred, p.CBE_Rad_IR_S_pred, sizeof(p.CBE_Rad_IR_S_pred));
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    cp.copy_bytes(cd.CBE_Rad_IR_S_gradients, p.CBE_Rad_IR_S_gradients, sizeof(p.CBE_Rad_IR_S_gradients));
#endif
#endif
#endif
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    cp.copy_bytes(cd.Rad_Flux_Limiter, p.Rad_Flux_Limiter, sizeof(cd.Rad_Flux_Limiter));
#endif
#ifdef RT_INFRARED
    cp.copy(cd.Radiation_Temperature, p.Radiation_Temperature);
    cp.copy(cd.Dust_Temperature,      p.Dust_Temperature);
#endif
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    cp.copy(cd.Rad_Flux_UV,  p.Rad_Flux_UV);
    cp.copy(cd.Rad_Flux_EUV, p.Rad_Flux_EUV);
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    cp.copy(pd.GradRho, p.GradRho);
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    cp.copy(pd.AGS_zeta, p.AGS_zeta);
#endif
#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
    cp.copy(cd.Vorticity, p.Vorticity);
#endif
#ifdef SPH_TP12_ARTIFICIAL_RESISTIVITY
    cp.copy(cd.Balpha, p.Balpha);
#endif
#if (SINGLE_STAR_SINK_FORMATION & 4)
    cp.copy(cd.Density_Relative_Maximum_in_Kernel, p.Density_Relative_Maximum_in_Kernel);
#endif
}

KOKKOS_INLINE_FUNCTION
static void pre_hydro_force_pack_one(const struct particle_data *P_d, const struct gas_cell_data *C_d,
                                     int ngas, int index, struct pre_hydro_force_ghost_payload &p)
{
    memset(&p, 0, sizeof(p));
    if(index < 0 || index >= ngas || P_d[index].Type != 0) { return; }
    pre_hydro_force_pack_with_policy(P_d[index], C_d[index], p, HfScalarCopyPolicy{});
}

KOKKOS_INLINE_FUNCTION
static void pre_hydro_force_unpack_one(struct particle_data *P_d, struct gas_cell_data *C_d,
                                       int max_gas, int index, const struct pre_hydro_force_ghost_payload &p)
{
    if(index < 0 || index >= max_gas || P_d[index].Type != 0) { return; }
    pre_hydro_force_unpack_with_policy(P_d[index], C_d[index], p, HfScalarCopyPolicy{});
}

static void pre_hydro_force_ghost_pack(int index, char *dst)
{
    struct pre_hydro_force_ghost_payload p;
    pre_hydro_force_pack_one(P, CellP, N_gas, index, p);
    memcpy(dst, &p, sizeof(p));
}

static void pre_hydro_force_ghost_unpack(int index, const char *src)
{
    struct pre_hydro_force_ghost_payload p;
    memcpy(&p, src, sizeof(p));
    pre_hydro_force_unpack_one(P, CellP, All.MaxPartGas, index, p);
}

static void pre_hydro_force_prepare_host_pack()
{
    try {Kokkos::DefaultExecutionSpace().fence("pre_hydro_force_host_pack");}
    catch(...) {
        gizmo_request_controlled_stop(90009001, "Hydro preloop completion before host pack failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
}

constexpr FieldMask hf_refresh_fields = fields(FG_GRAD) | fields(FG_TIMEBIN) | fields(FG_HYDRO_ACCUM)
#if defined(MHD_NON_IDEAL_EVOLVED_FLUX) || defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1) || (defined(MHD_MODIFIED_GRADIENT) && defined(DIVBCLEANING_DEDNER))
    | fields(FG_HYDRO_PRIM)
#endif
#if defined(RADTRANSFER) || (defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE))
    | fields(FG_RT)
#endif
    ;

static int pre_hydro_force_pack_finish_deferred(int n)
{
    return gizmo_gpu_check_last_error("pre_hydro_force_pack_dev", n, 0);
}

static int pre_hydro_force_ghost_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(rb != sizeof(struct pre_hydro_force_ghost_payload)
       || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()) {return 0;}
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    if((reinterpret_cast<uintptr_t>(d_buf) % alignof(struct pre_hydro_force_ghost_payload)) != 0u) {return 0;}
    auto phase = device_begin(fields(FG_GEOM) | hf_refresh_fields, 0, "pre_hydro_force_pack");
    const auto *P_d = phase.p;
    const auto *C_d = phase.cell;
    const int ngas = N_gas;
    auto *dst_arr = reinterpret_cast<struct pre_hydro_force_ghost_payload *>(d_buf);
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("pre_hydro_force_pack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                auto &dst = dst_arr[k];
                hf_team_zero_bytes(team, &dst, sizeof(dst));
                const int s = d_slots[k];
                if(s < 0 || s >= ngas || P_d[s].Type != 0) { return; }
                team.team_barrier();
                pre_hydro_force_pack_with_policy(P_d[s], C_d[s], dst,
                                                 HfTeamCopyPolicy<Kokkos::TeamPolicy<Exec>::member_type>{team});
            });
        device_end(phase);
        if(ghost_pack_fence_deferred()) {
            /* Caller immediately chains same-stream D2H + fence + deferred finish (no intervening host acquire). */
            if(gizmo_gpu_check_launch_error("pre_hydro_force_pack_dev", n)) {
                try {exec.fence("pre_hydro_force_pack_launch_err");}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "pre_hydro_force_ghost_pack_device: launch-error recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                return -1;
            }
            ghost_pack_note_deferred_launch(pre_hydro_force_pack_finish_deferred, n);
            return 1;
        }
        exec.fence("pre_hydro_force_pack_mpi");
        if(gizmo_gpu_check_last_error("pre_hydro_force_pack_dev", n, 0)) {return -1;}
    } catch(...) {
        if(phase.p) {device_end(phase);}
        try { Kokkos::DefaultExecutionSpace().fence("pre_hydro_force_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "pre_hydro_force_ghost_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "pre_hydro_force_ghost_pack_device: kernel failed", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

static int pre_hydro_force_ghost_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                               const int * /*h_slots*/, int class_id)
{
    if(rb != sizeof(struct pre_hydro_force_ghost_payload)
       || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()) {return 0;}
    if(n == -2) {return 1;} /* Unfiltered unpack is synchronous. */
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    if((reinterpret_cast<uintptr_t>(d_buf) % alignof(struct pre_hydro_force_ghost_payload)) != 0u) {return 0;}
    auto phase = device_begin(fields(FG_GEOM), hf_refresh_fields, "pre_hydro_force_unpack");
    auto *P_d = phase.p;
    auto *C_d = phase.cell;
    const int max_gas = All.MaxPartGas;
    const auto *src_arr = reinterpret_cast<const struct pre_hydro_force_ghost_payload *>(d_buf);
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("pre_hydro_force_unpack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                /* P_d[s].Type is read-only in pre_hydro_force_unpack_with_policy (race-free). */
                if(s < 0 || s >= max_gas || P_d[s].Type != 0) { return; }
                pre_hydro_force_unpack_with_policy(P_d[s], C_d[s], src_arr[k],
                                                   HfTeamCopyPolicy<Kokkos::TeamPolicy<Exec>::member_type>{team});
            });
        device_end(phase);
#if !defined(GIZMO_GPU_ARENA_DEBUG) && !defined(GHOST_WRITE_DETECTOR) && !defined(GALSF_ISMDUSTCHEM_MODEL)
        const nlr_external_csr *pre_hf_csr = gizmo_hydro_corridor_external_csr(false);
        const bool native_gpu_downstream = hf_uses_native_reverse()
            && !gizmo_gpu_is_host_backend() && gizmo_particle_storage_device_reads_in_place()
            && pre_hf_csr != nullptr && pre_hf_csr->device != nullptr && pre_hf_csr->device->d_active != nullptr
            && pre_hf_csr->layout.generation == particle_arena::layout_stamp().generation;
#else
        const bool native_gpu_downstream = false;
#endif
        const bool can_defer_unpack = (class_id >= 0 && gizmo_sym_num_active > 0
                                       && !gizmo_gpu_memory_is_host_coherent()
                                       && (hf_can_queue_ghost_zero(ghost_get_num_ghosts()) || native_gpu_downstream));
        if(!can_defer_unpack) {
            exec.fence("pre_hydro_force_unpack_fallback");
            if(gizmo_gpu_check_last_error("pre_hydro_force_unpack_dev", n, 0)) {return 1;}
        } else {
            if(gizmo_gpu_check_launch_error("pre_hydro_force_unpack_dev", n)) {return 1;}
        }
    } catch(...) {
        if(phase.p) {device_end(phase);}
        gizmo_request_controlled_stop(90009001, "pre_hydro_force_ghost_unpack_device: kernel failed", __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return 1;
}
#endif /* compact pre_hydro_force guard */

size_t hydro_corridor_pre_hydro_force_payload_bytes(void)
{
#ifdef HYDRO_CORRIDOR_COMPACT_PRE_HYDRO_REFRESH
    return sizeof(struct pre_hydro_force_ghost_payload);
#else
    return 0;
#endif
}

void hydro_force(bool allow_defer_hf_final)
{
    hydro_force_finish_final_async();
    cpu_charge(CPU_MISC, measure_time());
    double t00_truestart = my_second();
    double t_preloop_start = my_second();
    hydro_force_initial_operations_preloop();
    double t_preloop = timediff(t_preloop_start, my_second());
#ifdef OTH_P0_SCOREBOARD
    const double hf_t_ref0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
#endif
    (void)t_preloop;

    /* Corridor ghost refresh FIRST, view fetch AFTER: owner-side values
     * changed since the last corridor refresh (gradients results, MG
     * gradient correction, dynamic-diffusion calc), and intervening loops'
     * own runner import+cleanup may have torn the corridor pool down — the
     * refresh re-imports and republishes the CSR view, so a fetch before it
     * would be stale. No-op on Mode B / unpublished corridor. */
#ifdef HYDRO_CORRIDOR_COMPACT_PRE_HYDRO_REFRESH
    {
        static const struct ghost_compact_record pre_hydro_rec = {
            sizeof(struct pre_hydro_force_ghost_payload),
            pre_hydro_force_ghost_pack,
            pre_hydro_force_ghost_unpack,
            NULL, pre_hydro_force_prepare_host_pack,
            pre_hydro_force_ghost_pack_device,
            pre_hydro_force_ghost_unpack_device,
            true
        };
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
        gizmo_hydro_corridor_refresh_ghost_values_compact("pre_hydro_force", &pre_hydro_rec); /* the pair count of an inactive neighbour changed in the gradient pass too */
#else
        if(gizmo_hydro_corridor_mg_step()) {
            /* An MG solve updates MG_* (and Dedner PhiPred on converged reset) on every owned gas cell, active or not. */
            gizmo_hydro_corridor_refresh_ghost_values_compact("pre_hydro_force", &pre_hydro_rec);
        } else {
            gizmo_hydro_corridor_refresh_ghost_values_compact_active_gas("pre_hydro_force", &pre_hydro_rec);
        }
#endif
    }
#else
    gizmo_hydro_corridor_refresh_ghost_values("pre_hydro_force");
#endif
#ifdef OTH_P0_SCOREBOARD
    const double hf_t_nlr0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
#endif
    const nlr_external_csr        *corridor_csr  = gizmo_hydro_corridor_external_csr(false);
    const GizmoHydroCorridorMode   corridor_mode = gizmo_hydro_corridor_get_mode();

    const bool nothing_to_do =
        (corridor_csr == nullptr) && (!gizmo_sym_any_active_global);

    struct HfOverlapGuard {
        HfOverlapGuard() {
            g_hf_final_overlapped_ran = false;
            g_hf_overlap_armed = (HF_OVERLAP_FINAL_WITH_REVERSE_SUPPORTED != 0);
        }
        ~HfOverlapGuard() {
            hf_flush_deferred_need_wakeup();
            g_hf_overlap_armed = false;
            g_hf_final_overlapped_ran = false;
        }
    } hf_overlap_guard;

    if(!nothing_to_do) {
        neighbor_loop_args args = nlr_default_args();
        if(corridor_csr != nullptr) {
            gizmo_hydro_corridor_bind_rows(args, *corridor_csr);
        } else {
            /* Mode B (request-driven, no corridor CSR): corridor-built
             * active list. Mode A always publishes a view when there is
             * active gas; reaching here in Mode A is a corridor sequencing
             * bug — fail loudly, never quietly rebuild (dual path retired). */
            if(corridor_mode == GizmoHydroCorridorMode::MODE_A) {
                printf("FATAL: hydro_force in Mode A with active gas but no published corridor CSR on task %d.\n", ThisTask);
                fflush(stdout);
                endrun(7317);
            }
            args.active_list = gizmo_sym_active_indices;
            args.num_active  = gizmo_sym_num_active;
            if(corridor_mode == GizmoHydroCorridorMode::MODE_B) {
                args.dispatch_override = NlrForceMode::B;
                args.global_active_known_nonempty = true;
            }
        }
        run_neighbor_loop<HydroForceSpec>(args);
    }

#ifdef OTH_P0_SCOREBOARD
    const double hf_t_cr0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
#endif
    /* Model 2 requests authoritative shock endpoints to estimate crossing
     * balances. The closing kick and cooling pay them from applied heat. */
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
    (void)nlr_corridor_compat_csr(true, NlrCorridorReadSite::ForceShock);
#endif
    cr_shock_surface_reconstruction();

    double t_postloop_start = my_second();
#ifdef HYDRO_DIFFERENTIABLE
    gizmo_diff_before_hydro_final_hook();
#endif
    LEDGER_STEP("pre_hydro_final");
    hydro_final_operations_and_cleanup();
    LEDGER_STEP("post_hydro_final");
#ifdef HYDRO_DIFFERENTIABLE
    gizmo_diff_corridor_adjoint_hook();
#endif
    double t_postloop = timediff(t_postloop_start, my_second());
    (void)t_postloop;

#ifdef OTH_P0_SCOREBOARD
    const double hf_t_clean0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
#endif
    gizmo_hydro_cleanup_symlist_and_ghosts();
#ifdef OTH_P0_SCOREBOARD
    if(ThisTask == 0 && All.NumCurrentTiStep % 100 == 0) {nlr_corridor_print_read_sites();}
#endif
    if(g_hf_final_pending && (!allow_defer_hf_final || !g_hf_final_uses_native_act)) {
        hydro_force_finish_final_async();
    } else if(!g_hf_final_pending) {
        hf_trim_oversized_act_dev();
    }

#ifdef OTH_P0_SCOREBOARD
    if(ThisTask == 0) {
        const double hf_t_end = MPI_Wtime();
        static long long hf_calls = 0;
        static double hf_pre_s = 0.0, hf_ref_s = 0.0, hf_nlr_s = 0.0, hf_cr_s = 0.0, hf_post_s = 0.0, hf_clean_s = 0.0;
        hf_pre_s += t_preloop;
        hf_ref_s += hf_t_nlr0 - hf_t_ref0;
        hf_nlr_s += hf_t_cr0 - hf_t_nlr0;
        hf_cr_s += (hf_t_clean0 - hf_t_cr0) - t_postloop;
        hf_post_s += t_postloop;
        hf_clean_s += hf_t_end - hf_t_clean0;
        if(++hf_calls % 100 == 0) {
            printf("..oth_hydro_split (rank0, calls=%lld): pre=%.6f refresh=%.6f nlr=%.6f cr_shock=%.6f post=%.6f cleanup=%.6f\n",
                   hf_calls, hf_pre_s, hf_ref_s, hf_nlr_s, hf_cr_s, hf_post_s, hf_clean_s);
        }
    }
#endif
    double t1 = my_second(); cpu_chain_sync(t1);
    (void)t1; (void)t00_truestart;
}
