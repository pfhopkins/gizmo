/* hydro/hydro_corridor.cc — hydro corridor mode-decision + lifecycle.
 *
 * See hydro/hydro_corridor.h for the API contract and the corridor
 * sequencing rationale.
 *
 * Written by Philip F. Hopkins (phopkins@caltech.edu) for GIZMO. */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_control.h"
#include <climits>
#include "../mesh/neighbor_list.h"            /* gizmo_sym_* globals */
#include "../mesh/neighbor_loop_runner.h"     /* nlr_external_csr */
#include "../mesh/ghost_symlist_lifecycle.h"  /* gizmo_gradients_prep_symlist / refresh_symlist */
#include "../mesh/gpu_neighbor_list.h"        /* gizmo_mark_kernel_radius_dirty_range */
#include "../system/gpu_particles_arena.h"
#include "hydro_corridor.h"

/* The corridor takes the runner's Mode-B rule and the built-in thresholds of a
 * symmetric loop (nlr_default_modeb_thresholds), on the summed and per-rank-max
 * count of active GAS.  Density is one-way and decides for itself. */

/* Step-scoped mode state. Reset to UNSET by gizmo_hydro_corridor_end().
 * File-static so consumers must go through the accessor; no extern reads.
 *
 * Lifetime invariant: UNSET -> {MODE_A, MODE_B} via decide_mode at the top
 * of compute_hydro_densities_and_forces, then back to UNSET via end at the
 * bottom of the same function. Reading UNSET from a consumer is a bug
 * (consumer placed outside the corridor span). */
static GizmoHydroCorridorMode g_corridor_mode = GizmoHydroCorridorMode::UNSET;
/* Whether this step's shared list is built to outlive the corridor for the transport sub-steps. */
static int g_corridor_keep_for_substeps = 0;

/* Step-scoped MG decision (see gizmo_hydro_corridor_mg_step in hydro_corridor.h).
 * Set by decide_mode, cleared by end. */
static bool g_mg_step = false;
static bool g_mg_needs_all_gas = false;

/* Fused 3-element commutative reduction for global_active_gas_counts:
 * {sum(n_gas_with_mass), sum(n_gas), max(n_gas_with_mass)} in one MPI_Allreduce. */
struct CorridorGasCountReduction {
    MPI_Datatype type = MPI_DATATYPE_NULL;
    MPI_Op op = MPI_OP_NULL;
};
static void corridor_gas_counts_reduce(void *in, void *inout, int *len, MPI_Datatype *)
{
    const long long *a = static_cast<const long long *>(in);
    long long *b = static_cast<long long *>(inout);
    for(int k = 0; k < *len; ++k, a += 3, b += 3) {
        b[0] += a[0];
        b[1] += a[1];
        if(a[2] > b[2]) {b[2] = a[2];}
    }
}
static int corridor_gas_counts_release(MPI_Comm, int, void *value, void *)
{
    auto &r = *static_cast<CorridorGasCountReduction *>(value);
    const int op_rc = MPI_Op_free(&r.op);
    const int ty_rc = MPI_Type_free(&r.type);
    return op_rc == MPI_SUCCESS ? ty_rc : op_rc;
}
static void corridor_gas_counts_allreduce_with_max(const long long local_triple[3], long long global_triple[3])
{
    static CorridorGasCountReduction reduction;
    static const bool registered = [] {
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        int key = MPI_KEYVAL_INVALID;
        return initialized && !finalized &&
               MPI_Type_contiguous(3, MPI_LONG_LONG, &reduction.type) == MPI_SUCCESS &&
               MPI_Type_commit(&reduction.type) == MPI_SUCCESS &&
               MPI_Op_create(corridor_gas_counts_reduce, 1, &reduction.op) == MPI_SUCCESS &&
               MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, corridor_gas_counts_release, &key, nullptr) == MPI_SUCCESS &&
               MPI_Comm_set_attr(MPI_COMM_SELF, key, &reduction) == MPI_SUCCESS &&
               MPI_Comm_free_keyval(&key) == MPI_SUCCESS;
    }();
    if(!registered || reduction.op == MPI_OP_NULL) {
        gizmo_fatal_hard_exit_reviewed(90002004, "corridor gas-count reduction outside its MPI lifetime or registration failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    MPI_Allreduce(local_triple, global_triple, 1, reduction.type, reduction.op, MPI_COMM_WORLD);
}

/* Global active-gas counts — collective Allreduce so every rank computes
 * the same mode (corridor coherence requires this). Fills the summed and the
 * per-rank-max counts of active gas with mass (matching the runner's sum/max
 * dispatch inputs), and the summed count of all active gas cells, which is the
 * population All.TotN_gas counts. One pass over the active list, one Allreduce.
 * Caller must be inside MPI_COMM_WORLD scope. */
static void
global_active_gas_counts(long long *out_sum, int *out_max, long long *out_sum_all_gas)
{
    long long n_gas_with_mass = 0, n_gas = 0;
    StepActiveDeviceView active;
    if(step_borrow_active_device(active)) {
        if(active.count > 0 && !hydro_corridor_count_active_gas_gpu(
                active.ids, active.count, &n_gas_with_mass, &n_gas, true)) {
            gizmo_fatal_hard_exit_reviewed(90009001, "corridor device active count failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
    } else {
        step_materialize_active();
        const int n_act = (int) ActiveParticleList.size();
        const int *act = ActiveParticleList.data();
        if(!hydro_corridor_count_active_gas_gpu(act, n_act, &n_gas_with_mass, &n_gas, false)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:n_gas_with_mass,n_gas) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_act))
#endif
            for(int k = 0; k < n_act; k++) {
                const int ii = act[k];
                if(P[ii].Type != 0) continue;
                n_gas++;
                if(P[ii].Mass > 0) n_gas_with_mass++;
            }
        }
    }
    long long local_sums[2] = {n_gas_with_mass, n_gas};   /* active gas with mass, all active gas */
    int local_max = (int) local_sums[0];
    long long sums[2] = {local_sums[0], local_sums[1]};
    if(NTask > 1) {
        if(out_max) {
            const long long local_triple[3] = {local_sums[0], local_sums[1], (long long) local_max};
            long long global_triple[3] = {};
            corridor_gas_counts_allreduce_with_max(local_triple, global_triple);
            sums[0] = global_triple[0];
            sums[1] = global_triple[1];
            *out_max = (int) global_triple[2];
        } else {
            MPI_Allreduce(local_sums, sums, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        }
    } else {
        if(out_max) {*out_max = local_max;}
    }
    *out_sum = sums[0]; *out_sum_all_gas = sums[1];
}

/* The global MG solve runs when the active gas fraction reaches
 * ActiveFractionForMGSweep and some gas is active; otherwise the local CG
 * correction is used. Deciding it here, before density, is what lets the gradients
 * pass (which skips the CG correction on MG steps) and the hydro pass of the same
 * step agree on the choice. */
static double corridor_min_all_gas_threshold(void)
{
    double min_thresh = 2.0;
#ifdef HYDRO_EXACT_FACE_CLOSURE
    const double fc_thresh = (All.NumCurrentTiStep <= 2) ? 0.0 : (double)(HYDRO_FACE_CLOSURE_ACTIVE_FRAC);
    if(fc_thresh < min_thresh) {min_thresh = fc_thresh;}
#endif
#ifdef MHD_MODIFIED_GRADIENT
    if(All.ActiveFractionForMGSweep < min_thresh) {min_thresh = All.ActiveFractionForMGSweep;}
#endif
    return min_thresh;
}

static void decide_mg_step(long long sum_active_gas, long long sum_active_all_gas, bool is_upper_bound = false)
{
    g_mg_step = false;
    g_mg_needs_all_gas = false;
#if defined(HYDRO_EXACT_FACE_CLOSURE)
    const double fc_active_frac = (All.TotN_gas > 0) ? ((double)sum_active_all_gas / (double)All.TotN_gas) : 0.0;
    const double fc_thresh = (All.NumCurrentTiStep <= 2) ? 0.0 : (double)(HYDRO_FACE_CLOSURE_ACTIVE_FRAC);
    g_mg_step = (sum_active_gas > 0) && (fc_active_frac >= fc_thresh);
    g_mg_needs_all_gas = g_mg_step && (sum_active_all_gas < (long long)All.TotN_gas);
#ifdef MHD_MODIFIED_GRADIENT
    if(!g_mg_step) {
        double active_gas_fraction = fc_active_frac;
        g_mg_step = (sum_active_gas > 0) && (active_gas_fraction >= All.ActiveFractionForMGSweep);
        g_mg_needs_all_gas = g_mg_step && (sum_active_all_gas < (long long)All.TotN_gas);
        All.Flag_SkipMGSolve = g_mg_step ? 0 : 1;
    } else {
        All.Flag_SkipMGSolve = 0;
    }
#endif
    (void)is_upper_bound;
#elif defined(MHD_MODIFIED_GRADIENT)
    double active_gas_fraction = (All.TotN_gas > 0) ? ((double)sum_active_all_gas / (double)All.TotN_gas) : 0.0;
    g_mg_step = (sum_active_gas > 0) && (active_gas_fraction >= All.ActiveFractionForMGSweep);
    g_mg_needs_all_gas = g_mg_step && (sum_active_all_gas < (long long)All.TotN_gas);
    All.Flag_SkipMGSolve = g_mg_step ? 0 : 1;
    if(!g_mg_step && ThisTask == 0) {
        PRINT_STATUS("Skipping MG global solve (%sactive gas fraction %g < %g), using CG fallback for active cells",
                     is_upper_bound ? "upper-bound " : "", active_gas_fraction, All.ActiveFractionForMGSweep);
    }
#else
    (void)sum_active_gas; (void)sum_active_all_gas; (void)is_upper_bound;
#endif
}

bool gizmo_hydro_corridor_mg_step(void) {return g_mg_step;}
bool gizmo_hydro_corridor_mg_needs_all_gas(void) {return g_mg_needs_all_gas;}

/* Bring every local gas cell to the current time: the MG graph spans all gas, and
 * inactive cells are otherwise drifted only lazily. Same bookkeeping as the full
 * drift (kernel-radius dirty marks, arena coherence). Must run with no ghosts
 * materialized, so that [0, N_gas) is exactly the owned gas block. */
static void drift_local_gas_to_current_time(void)
{
    std::vector<int> drifted((size_t) N_gas); int n_drifted = 0;
    drift_particles_batch(NULL, N_gas, All.Ti_Current, drifted.data(), &n_drifted);
    if(n_drifted > 0) {   /* a repeat import in the same step finds nothing behind */
        gizmo_mark_kernel_radius_dirty_indices(drifted.data(), n_drifted);
        gpu_particles_arena_refresh_from_host(NumPart, P, CellP, "mg_all_gas_drift");
    }
}

#ifdef HYDRO_CORRIDOR_COMPACT_IMPORT
/* Compact hydro-corridor initial ghost import (~984 B vs 3,008 B full P+CellP on caar):
 * SSOT POD struct and KOKKOS_INLINE_FUNCTION pack/unpack live in hydro_corridor.h so
 * host-staged and GPU-direct peers exchange bit-identical wire bytes. */
static size_t corridor_import_record_bytes(void)
{
    return sizeof(struct corridor_import_payload);
}

static void corridor_import_pack(int index, char *dst)
{
    struct corridor_import_payload rec;
    corridor_import_pack_one(P, CellP, N_gas, index, rec);
    memcpy(dst, &rec, sizeof(rec));
}

static void corridor_import_unpack(int index, const char *src)
{
    struct corridor_import_payload rec;
    memcpy(&rec, src, sizeof(rec));
    corridor_import_unpack_one(P, CellP, All.MaxPartGas, index, rec);
}

static const ghost_compact_record corridor_import_record = {
    corridor_import_record_bytes(),
    corridor_import_pack,
    corridor_import_unpack,
    NULL, NULL,
    corridor_import_pack_device,
    corridor_import_unpack_device,
    true,
    false,
    true
};

bool ghost_exchange_hydro_compact_preflight(double safety, const ghost_compact_record *record,
                                            int local_gas, const int *device_gas_ids, int &any_global,
                                            double &import_start, double &import_children,
                                            bool defer_forward_stop_poll = false);
#endif /* HYDRO_CORRIDOR_COMPACT_IMPORT */

bool gizmo_hydro_corridor_import_preflight(double safety, int local_gas, const int *device_gas_ids,
                                          int &any_global, double &import_start, double &import_children,
                                          bool defer_forward_stop_poll)
{
#ifdef HYDRO_CORRIDOR_COMPACT_IMPORT
    if(g_mg_needs_all_gas) {return false;}
    OTH_SPLIT_REGION(OTH_CORRIDOR);
    return ghost_exchange_hydro_compact_preflight(safety, &corridor_import_record, local_gas,
                                                   device_gas_ids, any_global, import_start, import_children,
                                                   defer_forward_stop_poll);
#else
    (void)safety; (void)local_gas; (void)device_gas_ids;
    (void)any_global; (void)import_start; (void)import_children; (void)defer_forward_stop_poll;
    return false;
#endif
}

void gizmo_hydro_corridor_import_gas_ghosts(double safety, int allow_compact, bool defer_forward_stop_poll)
{
    OTH_SPLIT_REGION(OTH_CORRIDOR);
    if(!g_mg_needs_all_gas) {
#ifdef HYDRO_CORRIDOR_COMPACT_IMPORT
        if(allow_compact) {
            ghost_exchange_hydro_compact(safety, &corridor_import_record, defer_forward_stop_poll);
            return;
        }
#else
        (void)allow_compact; (void)defer_forward_stop_poll;
#endif
        ghost_exchange_hydro(safety);
        return;
    }
    (void)allow_compact; (void)defer_forward_stop_poll;
    drift_local_gas_to_current_time();
    ghost_exchange_hydro_all_gas(safety);
}

void gizmo_hydro_corridor_decide_mode(void)
{
#if defined(TRANSPORT_SUBCYCLE) || defined(HYDRO_DIFFERENTIABLE)
#if defined(MHD_MODIFIED_GRADIENT) || defined(HYDRO_EXACT_FACE_CLOSURE)
    {
        /* sync_point_global_active_gas_count() is rank-uniform from this step's sync-point
         * time-bin vote (invalidated collectively on any intervening domain/rearrange step)
         * and upper-bounds both active gas and positive-mass active gas. Whenever that bound
         * is zero or strictly below every active MG/face-closure threshold, g_mg_step is
         * provably false with zero GPU work and zero MPI collectives. */
        const double min_thresh = corridor_min_all_gas_threshold();
        long long sync_active_gas = 0;
        if(sync_point_global_active_gas_count(&sync_active_gas)
           && (sync_active_gas == 0
               || (All.TotN_gas > 0 && min_thresh > 0.0
                   && ((double)sync_active_gas / (double)All.TotN_gas) < min_thresh))) {
            decide_mg_step(0, sync_active_gas, /*is_upper_bound=*/true);
        } else {
            long long sum_active_gas = 0, sum_active_all_gas = 0;
            global_active_gas_counts(&sum_active_gas, nullptr, &sum_active_all_gas);
            decide_mg_step(sum_active_gas, sum_active_all_gas);
        }
    }
#endif
    /* Transport subcycling reuses the shared symmetric gas CSR
     * (gizmo_sym_neighbor_list) across every subcycle iteration
     * (transport_subcycle_exchange_fluxes consumes it), so the corridor MUST
     * build that CSR — i.e. Mode A — on every hydro step. Mode B is
     * request-driven with no CSR and is therefore incompatible with
     * TRANSPORT_SUBCYCLE; it is not offered in this build, and the mode-force
     * env vars are intentionally not consulted. Forcing Mode A here (rather
     * than at each consumer) is the single policy point; it also lets prep/
     * refresh_symlist skip their Mode-B dead-work path without a subcycle
     * special-case. */
    g_corridor_mode = GizmoHydroCorridorMode::MODE_A;
    return;
#endif
    /* Adaptive dispatch: the runner's Mode-B rule with a symmetric loop's
       defaults standing in where NeighborLoopModeBThreshold{Sum,Max} are unset.
       TRANSPORT_SUBCYCLE has already forced Mode A above. An MG step needs the
       complete gas graph, i.e. the Mode-A ghost pool and CSR. The summed count is
       64-bit, for the MG fraction and for the rule itself. */
    long long sum_active_gas = 0, sum_active_all_gas = 0; int max_active_gas = 0;
    global_active_gas_counts(&sum_active_gas, &max_active_gas, &sum_active_all_gas);
    decide_mg_step(sum_active_gas, sum_active_all_gas);
    int default_sum, default_max;
    nlr_default_modeb_thresholds(MODE_B_SEARCH_SYMMETRIC, &default_sum, &default_max);
    bool select_mode_b = nlr_mode_b_rule(sum_active_gas, max_active_gas, default_sum, default_max) && !g_mg_step;
    GizmoHydroCorridorMode mode = select_mode_b ? GizmoHydroCorridorMode::MODE_B
                                                : GizmoHydroCorridorMode::MODE_A;
    g_corridor_mode = mode;

}

GizmoHydroCorridorMode gizmo_hydro_corridor_get_mode(void)
{
    return g_corridor_mode;
}

/* Corridor-owned view of the gizmo_sym_* shared CSR. Populated by
 * gizmo_hydro_corridor_begin() in Mode A at ANY rank count (at NTask>1
 * publication additionally requires a live ghost pool — the runner's
 * caller-owned-pool contract); republished by
 * gizmo_hydro_corridor_refresh_ghost_values() after each rebuild; cleared
 * by gizmo_hydro_corridor_end() at corridor exit. Does NOT own the
 * underlying buffer — gizmo_sym_neighbor_list is freed by
 * gizmo_hydro_cleanup_symlist_and_ghosts() after hydro_force(). */
static nlr_external_csr g_corridor_csr;
static bool             g_corridor_csr_valid = false;
static uint64_t         g_corridor_row_order = 0;
static int             *g_corridor_deferred_rows = nullptr;
#ifdef OTH_P0_SCOREBOARD
static uint64_t g_corridor_native_publications = 0;
static uint64_t g_corridor_host_row_bytes = 0;
static uint64_t g_corridor_row_reads[4] = {};
#endif
/* Each row's search radius in the published list (the contract on struct
 * nlr_external_csr): the ghost safety factor times the row's KernelRadius,
 * frozen for the corridor span. */
static std::vector<double> g_corridor_query_radii;
static std::vector<double> g_corridor_unscaled_radii;
/* Import epoch of the ghost pool the published CSR was built from (stamped at
 * begin and at every fallback republish). The value-refresh fast path in
 * gizmo_hydro_corridor_refresh_ghost_values runs ONLY when the CURRENT live
 * pool carries this epoch: a live pool from some other import could pass the
 * refresh count checks by coincidence while the CSR still indexes the old
 * slot layout — that case must take the full rebuild path. */
static unsigned long long g_corridor_pool_epoch = 0;

static size_t corridor_plan_base_rec_bytes(void)
{
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
    return sizeof(struct gas_cell_data);
#else
    const size_t pre_hf_b = hydro_corridor_pre_hydro_force_payload_bytes();
    return (pre_hf_b > (size_t)1024) ? pre_hf_b : (size_t)1024;
#endif
}

static void corridor_plan_build_for_corridor(bool fuse_grad_gate = false)
{
    const size_t base_b = corridor_plan_base_rec_bytes();
    const size_t tsub_b = g_corridor_keep_for_substeps ? transport_subcycle_restore_max_bytes() : 0;
    int grad_in[5] = {}, grad_out[5] = {};
    bool grad_preflight = false;
#if !defined(HYDRO_VOLUME_CORRECTIONS) && !defined(TURB_DIFF_DYNAMIC)
    if(fuse_grad_gate && g_corridor_mode == GizmoHydroCorridorMode::MODE_A
       && gizmo_sym_any_active_global && !g_mg_step && !gizmo_gpu_is_host_backend()) {
        grad_preflight = hydro_gradient_corridor_preflight(grad_in);
    }
#else
    (void)fuse_grad_gate;
#endif
    bool grad_reduced = false;
    bool built = false;
    const int *extra_in = grad_preflight ? grad_in : nullptr;
    int *extra_out = grad_preflight ? grad_out : nullptr;
    const int n_extra = grad_preflight ? 5 : 0;
    if(tsub_b > base_b) {
        built = (ghost_corridor_plan_build(tsub_b, extra_in, extra_out, n_extra, &grad_reduced) != 0);
        if(!built) {
            bool base_reduced = false;
            built = (ghost_corridor_plan_build(base_b, extra_in, extra_out, n_extra, &base_reduced) != 0);
            grad_reduced = built && base_reduced;
        }
    } else {
        built = (ghost_corridor_plan_build(base_b, extra_in, extra_out, n_extra, &grad_reduced) != 0);
    }
    /* Publish the fused gradient gate ONLY when the collective plan build succeeded
     * across MPI_COMM_WORLD (proving ghost_pool_is_live() and valid plan on every rank),
     * so downstream consumption is strictly collective across all ranks. */
    if(grad_preflight) {
        if(built && grad_reduced) {
            hydro_gradient_corridor_publish_gate(grad_out, g_corridor_pool_epoch);
        } else {
            hydro_gradient_corridor_release_gate();
        }
    }
}

void gizmo_hydro_corridor_begin(void)
{
    if(g_corridor_mode == GizmoHydroCorridorMode::UNSET) return; /* defensive: decide_mode not run */

    /* Mode B: build ONLY the shared active-index list (the request-driven
     * walkers' row source for gradients/hydro_force) and dematerialize any
     * leftover ghosts — no import, no CSR, no arena work (the runner's Mode-B
     * hard-corridor counters enforce this downstream). Consumers no longer
     * build this list themselves. */
    const double gsl_safety = gizmo_ghost_safety_factor();
    if(g_corridor_mode == GizmoHydroCorridorMode::MODE_B) {
        gizmo_gradients_prep_symlist(gsl_safety, gsl_safety, true, 0, NULL);
        return;
    }

    /* Mode A: import the shared gas ghost pool (NTask>1) and build the
     * active list + gizmo_sym_* CSR once for the whole corridor span. With one
     * task there is no import to carry the all-gas drift, so it is done here. */
    if(g_mg_needs_all_gas && NTask == 1) {drift_local_gas_to_current_time();}
#ifdef TRANSPORT_SUBCYCLE
    g_corridor_keep_for_substeps = transport_subcycle_keep_wanted();
#endif
    int need_host_neighbors = 0;
#ifdef HYDRO_DIFFERENTIABLE
    if(gizmo_diff_is_replaying()) {need_host_neighbors = 1;} /* the adjoint loops run on the host */
#endif
    /* On GPU builds (!gizmo_gpu_is_host_backend()), copy_host_neighbors==0 and
     * keep_device!=NULL make gpu_build_symmetric_neighbor_list strictly device-only (zero MPI),
     * so we can safely defer ghost_exchange:forward_exchange's stop poll into
     * corridor_plan_build_for_corridor()'s existing MPI_Allreduce right below. */
    const bool defer_fwd_stop = (NTask > 1 && !gizmo_gpu_is_host_backend() && !need_host_neighbors);
    gizmo_gradients_prep_symlist(gsl_safety, gsl_safety, false, g_corridor_keep_for_substeps,
                                 &gizmo_sym_neighbor_list_device, need_host_neighbors, &g_corridor_unscaled_radii,
                                 g_mg_step ? nullptr : &g_corridor_deferred_rows, defer_fwd_stop,
                                 gpu_ngb_prepared_sym_builder());

    /* Publish the corridor view locally before the collective plan build so
     * hydro_gradient_corridor_preflight() can inspect the exact CSR and fold its
     * 5-int readiness vote into corridor_plan_build_for_corridor()'s MPI_Allreduce.
     * Ranks without a live ghost pool leave g_corridor_csr_valid == false and still
     * enter the collective vote to drain any deferred stop cleanly. */
    if(NTask == 1 || ghost_pool_is_live()) {
        gizmo_sym_external_csr_view(&g_corridor_csr, g_corridor_query_radii, "corridor:hydro",
                                    &gizmo_sym_neighbor_list_device, gizmo_sym_num_active,
                                    &g_corridor_unscaled_radii);
        if(g_corridor_csr.device_active_indices) {g_corridor_csr.row_order = ++g_corridor_row_order;}
#ifdef OTH_P0_SCOREBOARD
        if(g_corridor_deferred_rows) {++g_corridor_native_publications;}
#endif
        g_corridor_csr_valid                 = true;
        g_corridor_pool_epoch                = g_corridor_csr.pool_epoch;
    }

    /* Gate corridor_plan_build_for_corridor() on rank-uniform gizmo_sym_any_active_global
     * so every rank enters the collective vote and drains any deferred forward_exchange or
     * ngb-build stop together. */
    if(NTask > 1 && gizmo_sym_any_active_global) {
        corridor_plan_build_for_corridor(/*fuse_grad_gate=*/true);
    }

    /* Publish contract: at NTask>1 a usable Mode-A corridor view requires a LIVE ghost pool.
     * Note: if any rank lacks a live ghost pool, corridor_plan_build_for_corridor() failed
     * collectively and already released the fused gradient gate on every rank. */
    if(NTask > 1 && !ghost_pool_is_live()) {
        g_corridor_csr_valid = false;
        return;
    }
}

/* A view of the shared symmetric gas list (gizmo_sym_*) as the runner's caller-built list:
 * the search gizmo_gradients_prep_symlist ran (gpu_build_symmetric_neighbor_list: symmetric,
 * gas only, the default radius policy, both radii scaled by the ghost safety factor), each
 * row's search radius in query_radii (resized here), stamped with the live ghost import. The
 * view borrows gizmo_sym_*; device may be nullptr (no device copy: the runner stages the host
 * arrays per call). n_rows: the view covers the first n_rows rows (all: gizmo_sym_num_active). */
void gizmo_sym_external_csr_view(nlr_external_csr *csr, std::vector<double> &query_radii, const char *owner_name,
                                 const struct gpu_neighbor_list_t *device, int n_rows,
                                 std::vector<double> *unscaled_radii)
{
    const double gsl_safety = gizmo_ghost_safety_factor();
    const bool native_rows = gizmo_sym_has_native_query_rows(device, n_rows, gsl_safety);
    query_radii.resize(native_rows ? 0 : (size_t)n_rows);
    const double *unscaled_ptr = nullptr;
    if(native_rows) {
        unscaled_ptr = device->d_radii;
    } else if(unscaled_radii && (int)unscaled_radii->size() >= n_rows) {
        unscaled_ptr = unscaled_radii->data();
        for(int aa = 0; aa < n_rows; aa++) {query_radii[aa] = gsl_safety * unscaled_ptr[aa];}
    } else {
        OTH_HOST_ACQ_IF(n_rows > 0);
        OTH_HOT_DEP_IF(n_rows > 0);
        for(int aa = 0; aa < n_rows; aa++) {
            query_radii[aa] = gsl_safety * (double)P[gizmo_sym_active_indices[aa]].KernelRadius;
        }
    }
    csr->active_indices        = gizmo_sym_active_indices;
    csr->num_active            = n_rows;
    csr->offsets               = gizmo_sym_csr_offsets();
    csr->neighbors             = gizmo_sym_neighbor_list.neighbors;
    csr->total_pairs           = (device && n_rows == device->num_active && device->total_pairs < 0)
                                 ? device->total_pairs
                                 : ((n_rows == gizmo_sym_num_active)
                                    ? gizmo_sym_neighbor_list.total_pairs
                                    : gizmo_sym_csr_offsets()[n_rows]);
    csr->owner_name            = owner_name;
    csr->type_mask             = 1u;
    csr->search_mode           = MODE_B_SEARCH_SYMMETRIC;
    csr->radius_policy         = MODE_B_RADIUS_DEFAULT;
    csr->neighbor_radius_scale = gsl_safety;
    csr->query_radii           = native_rows ? nullptr : query_radii.data();
    csr->device_active_indices = native_rows ? device->d_active : nullptr;
    csr->layout                = particle_arena::layout_stamp();
    csr->row_order             = 0;
    csr->unscaled_radii        = unscaled_ptr;
    csr->device                = device;
    csr->pool_epoch            = ghost_provenance_epoch();
}

static size_t corridor_take_reserved_rows()
{
    gizmo_sym_active_indices = g_corridor_deferred_rows;
    g_corridor_deferred_rows = nullptr;
    gizmo_sym_active_indices_on_heap = 1;
    const size_t bytes = (size_t)gizmo_sym_num_active * sizeof(int);
    gizmo_sym_active_heap_bytes = bytes;
    gizmo_kept_list_grow((long long)bytes);
    return bytes;
}

int *gizmo_hydro_corridor_host_rows_for_csr(const nlr_external_csr *csr, uint64_t row_order,
                                           const char *site)
{
    if(csr != &g_corridor_csr || !g_corridor_csr_valid || !row_order || row_order != csr->row_order) {
        gizmo_request_controlled_stop(7302, "hydro corridor host rows requested from an expired publication",
                                       __FILE__, __LINE__, __FUNCTION__);
        return nullptr;
    }
    if(!g_corridor_deferred_rows) {return csr->active_indices;}
    const size_t bytes = corridor_take_reserved_rows();
    const bool current_layout = csr->layout.generation == particle_arena::layout_stamp().generation;
    if(!current_layout) {
        gizmo_request_controlled_stop(7302, "hydro corridor host rows requested after layout invalidation",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    if(!current_layout || !gizmo_gpu_copy_from_device_staged(gizmo_sym_active_indices, csr->device_active_indices, bytes)) {
        /* Keep the reservation for transport's vote. Subsequent readers
         * see no rows until the existing stop poll drains the error. */
        gizmo_sym_num_active = 0;
        g_corridor_csr.num_active = 0;
        g_corridor_csr.total_pairs = 0;
        return nullptr;
    }
    OTH_HOST_ACQ_IF(bytes > 0);
    OTH_HOT_DEP_IF(bytes > 0);
    g_corridor_csr.active_indices = gizmo_sym_active_indices;
#ifdef OTH_P0_SCOREBOARD
    const int reader = strcmp(site, "compatibility") == 0 ? 0 : strcmp(site, "transport") == 0 ? 1
        : strcmp(site, "refresh") == 0 ? 2 : 3;
    ++g_corridor_row_reads[reader];
    g_corridor_host_row_bytes += bytes;
#else
    (void)site;
#endif
    return gizmo_sym_active_indices;
}

uint64_t gizmo_hydro_corridor_deferred_transport_order(void)
{
    return g_corridor_csr_valid && g_corridor_deferred_rows
        && g_corridor_csr.layout.generation == particle_arena::layout_stamp().generation
        && g_corridor_csr.device_active_indices == gizmo_sym_neighbor_list_device.d_active
        && g_corridor_csr.num_active == gizmo_sym_neighbor_list_device.num_active
        ? g_corridor_csr.row_order : 0;
}

int *gizmo_hydro_corridor_take_transport_row_reserve(void)
{
    int *rows = g_corridor_deferred_rows;
    g_corridor_deferred_rows = nullptr;
    return rows;
}

const nlr_external_csr * gizmo_hydro_corridor_external_csr(bool need_host_rows)
{
    if(!g_corridor_csr_valid) {return nullptr;}
    if(g_corridor_csr.device) {
        if(g_corridor_csr.num_active == g_corridor_csr.device->num_active
           && g_corridor_csr.device->total_pairs >= 0) {
            g_corridor_csr.total_pairs = g_corridor_csr.device->total_pairs;
        }
        if(g_corridor_csr.device_active_indices != nullptr) {
            g_corridor_csr.device_active_indices = g_corridor_csr.device->d_active;
        }
    }
    if(need_host_rows && g_corridor_deferred_rows) {
        (void)gizmo_hydro_corridor_host_rows_for_csr(&g_corridor_csr, g_corridor_csr.row_order, "compatibility");
    }
    return &g_corridor_csr;
}

void gizmo_hydro_corridor_bind_rows(neighbor_loop_args &args, const nlr_external_csr &csr)
{
    args.external_csr = &csr;
    args.dispatch_override = NlrForceMode::A;
    args.num_active = csr.num_active;
    args.active_list = csr.active_indices;
    args.device_active_list = csr.device_active_indices;
    args.active_layout = csr.layout;
    args.active_row_order = csr.row_order;
}

bool gizmo_hydro_corridor_csr_arrays(const int **rows, int *n_rows, const int64_t **offsets, const int **neighbors,
                                     const struct gpu_neighbor_list_t **device)
{
    if(!gizmo_hydro_corridor_external_csr()) {return false;}
    *rows = g_corridor_csr.active_indices; *n_rows = g_corridor_csr.num_active;
    *offsets = g_corridor_csr.offsets; *neighbors = gizmo_sym_neighbor_list.neighbors;
    *device = g_corridor_csr.device;
    return true;
}

unsigned long long gizmo_hydro_corridor_pool_epoch(void)
{
    return g_corridor_csr_valid ? g_corridor_pool_epoch : 0ULL;
}

static int corridor_active_gas_ghost_pred(int slot, const void *ctx)
{
    (void)ctx;
    return (P[slot].Type == 0 && TimeBinActive[P[slot].TimeBin]) ? 1 : 0;
}

static void corridor_refresh(const char *stage, bool values_current,
                             const struct ghost_compact_record *rec,
                             bool active_gas_only);

void gizmo_hydro_corridor_refresh_ghost_values(const char *stage) {corridor_refresh(stage, false, NULL, false);}

void gizmo_hydro_corridor_refresh_ghost_values_compact(const char *stage, const struct ghost_compact_record *rec) {corridor_refresh(stage, false, rec, false);}

void gizmo_hydro_corridor_refresh_ghost_values_compact_active_gas(const char *stage, const struct ghost_compact_record *rec) {corridor_refresh(stage, false, rec, true);}

void gizmo_hydro_corridor_revalidate_ghost_pool(const char *stage) {corridor_refresh(stage, true, NULL, false);}

static void corridor_refresh(const char *stage, bool values_current,
                             const struct ghost_compact_record *rec,
                             bool active_gas_only)
{
    /* No-op unless the corridor owns a published Mode-A view this step —
     * Mode B / fallback paths keep their own refresh semantics. At NTask==1
     * there are no ghosts and owner values are read directly: nothing to
     * refresh. */
    if(!g_corridor_csr_valid || NTask <= 1) {
        if(rec && rec->on_pack_fenced && gizmo_controlled_stop_local_reason() == NULL) {
            (void)ghost_pack_settle_host_boundary(rec);
        }
        return;
    }
    OTH_SPLIT_REGION(OTH_CORRIDOR);

    /* FAST PATH: value-only in-place refresh of the existing ghost pool along
     * the provenance recorded at import (owners re-pack current P/CellP, or
     * only the modified fields when a compact record is provided; receivers
     * overwrite the existing slots). Slot identity is preserved by
     * construction, so the pool, the provenance maps, and the published CSR
     * all stay valid — no discovery, no rebuild, no republish. Permitted ONLY
     * when the current live pool is the very import the CSR was built from
     * (epoch match; see g_corridor_pool_epoch). Any other state — pool torn
     * down by an intervening loop's own ghost lifecycle, epoch mismatch, or
     * a refresh-guard failure — falls CLOSED to the full path below. */
    /* ZERO-ALLREDUCE FAST PATH: g_ghost_provenance_epoch mutations, ghost_exchange_cleanup(),
     * g_corridor_pool_epoch publication, and ghost_corridor_plan_build() are all strictly
     * collective across MPI_COMM_WORLD, so local plan validity matches across all ranks.
     *  - values_current (revalidate_ghost_pool): 0 MPI calls.
     *  - compact rec: pure P2P GPU-direct/OpenMP GhostPlan run with 0 MPI_Allreduce and
     *    pre-bucketed TimeBin classes (O(N_active) on sub-bin steps). */
    const int plan_ready = (ghost_pool_is_live() && ghost_provenance_epoch() == g_corridor_pool_epoch
                            && ghost_corridor_plan_is_valid()) ? 1 : 0;
    if(plan_ready && values_current) {
        if(rec && rec->on_pack_fenced && gizmo_controlled_stop_local_reason() == NULL) {
            (void)ghost_pack_settle_host_boundary(rec);
        }
        return;
    }
    if(plan_ready && rec) {
        const int range_id = (active_gas_only && All.HighestActiveTimeBin < All.HighestOccupiedTimeBin)
                             ? GHOST_CORRIDOR_ACTIVE_GAS : GHOST_CORRIDOR_ALL_GAS;
        /* The plan/range selection is collective. Even ranks with no peers
         * must enter the split before the plan's rank-local early returns. */
        OTH_SPLIT_START();
        const double started = ThisTask == 0 ? MPI_Wtime() : 0.0;
        const int refreshed = ghost_corridor_plan_run(rec, range_id);
        if(ThisTask == 0) {ghost_exchange_note_forward_refresh(MPI_Wtime() - started);}
        if(refreshed) {return;}
    }

    /* Settle optional per-call forward pack hook ONCE before any host-pack prep,
     * same_pool refresh, or full re-import can run; pass a cleared copy downstream
     * so fallback refresh helpers never invoke on_pack_fenced a second time. */
    struct ghost_compact_record settled_rec;
    const struct ghost_compact_record *rec_for_fallback = rec;
    if(rec && rec->on_pack_fenced) {
        if(gizmo_controlled_stop_local_reason() == NULL) {
            (void)ghost_pack_settle_host_boundary(rec);
        }
        settled_rec = *rec;
        settled_rec.on_pack_fenced = nullptr;
        settled_rec.on_pack_fenced_ctx = nullptr;
        rec_for_fallback = &settled_rec;
    }
    if(rec_for_fallback && rec_for_fallback->prepare_host_pack && gizmo_controlled_stop_local_reason() == NULL) {
        rec_for_fallback->prepare_host_pack();
    }
    int pool_vote[2] = {
        (ghost_pool_is_live() && ghost_provenance_epoch() == g_corridor_pool_epoch) ? 1 : 0,
        (gizmo_controlled_stop_local_reason() == NULL) ? 1 : 0
    };
    OTH_SPLIT_START();
    MPI_Allreduce(MPI_IN_PLACE, pool_vote, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);   /* both paths are collective */
    if(pool_vote[1] == 0) {
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009004, "corridor_refresh: peer aborted host pack boundary",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        OTH_SPLIT_FINISH();
        return;
    }
    const int same_pool = pool_vote[0];
    if(same_pool && values_current) {return;}
    if(same_pool) {
        const double started = ThisTask == 0 ? MPI_Wtime() : 0.0;
        int refresh_rc;
        if(rec_for_fallback && active_gas_only && All.HighestActiveTimeBin < All.HighestOccupiedTimeBin) {
            refresh_rc = ghost_refresh_values_compact_filtered(rec_for_fallback, corridor_active_gas_ghost_pred, NULL);
        } else if(rec_for_fallback) {
            refresh_rc = ghost_refresh_values_compact(rec_for_fallback);
        } else {
            refresh_rc = ghost_refresh_values();
        }
        if(ThisTask == 0) {ghost_exchange_note_forward_refresh(MPI_Wtime() - started);}
        if(refresh_rc == GHOST_REFRESH_OK) {
            return;
        }
        /* fall through: fail-closed */
    }

    /* FULL PATH (also the fail-closed fallback): ghost teardown + re-import +
     * CSR rebuild, then REPUBLISH (the rebuild reallocates offsets/neighbors —
     * consumers re-fetch the view after every refresh; see hydro_corridor.h).
     * Import side-effects (the new ghost provenance the neighbour index keys
     * on) happen inside the re-import itself, so no side-effect list is
     * maintained here. */
    OTH_SPLIT_FINISH();
    hydro_gradient_corridor_release_gate();
    const double gsl_safety = gizmo_ghost_safety_factor();
    if(g_corridor_deferred_rows) {
        /* The full re-import below retains its collective query-finite
         * bad-stop poll before the rebuild consumes the host row view. */
        (void)gizmo_hydro_corridor_host_rows_for_csr(&g_corridor_csr, g_corridor_csr.row_order, "refresh");
    }
    /* Only a list that was admitted to the heap at prep tries again (the same answer, once per step). */
    g_corridor_keep_for_substeps = gizmo_sym_neighbor_list.on_heap;
    int need_host_neighbors = 0;
#ifdef HYDRO_DIFFERENTIABLE
    if(gizmo_diff_is_replaying()) {need_host_neighbors = 1;} /* the adjoint loops run on the host */
#endif
    g_corridor_unscaled_radii.resize((size_t)gizmo_sym_num_active);
    gizmo_gradients_refresh_symlist(gsl_safety, gsl_safety, false, g_corridor_keep_for_substeps,
                                    &gizmo_sym_neighbor_list_device, need_host_neighbors, g_corridor_unscaled_radii.data());
    gizmo_sym_external_csr_view(&g_corridor_csr, g_corridor_query_radii, "corridor:hydro",
                                &gizmo_sym_neighbor_list_device, gizmo_sym_num_active, &g_corridor_unscaled_radii);
    if(g_corridor_csr.device_active_indices) {g_corridor_csr.row_order = ++g_corridor_row_order;}
    g_corridor_pool_epoch = g_corridor_csr.pool_epoch;
    if(NTask > 1 && ghost_pool_is_live()) {corridor_plan_build_for_corridor();}

}

void gizmo_hydro_corridor_end(void)
{
    hydro_gradient_corridor_release_gate();
    nlr_mode_a_hbm_mirror_release();
    free(g_corridor_deferred_rows);
    g_corridor_deferred_rows = nullptr;
#ifdef OTH_P0_SCOREBOARD
    if(ThisTask == 0 && All.NumCurrentTiStep % 100 == 0) {
        printf("..corridor_rows (rank0, cum): native=%llu host_compat=%llu host_transport=%llu host_refresh=%llu host_runner=%llu host_bytes=%llu\n",
               (unsigned long long)g_corridor_native_publications, (unsigned long long)g_corridor_row_reads[0],
               (unsigned long long)g_corridor_row_reads[1], (unsigned long long)g_corridor_row_reads[2],
               (unsigned long long)g_corridor_row_reads[3], (unsigned long long)g_corridor_host_row_bytes);
    }
#endif
    g_corridor_mode      = GizmoHydroCorridorMode::UNSET;
    g_corridor_csr_valid = false;
    g_mg_step            = false;
    g_mg_needs_all_gas   = false;
    /* Note: do NOT free gizmo_sym_* here. The legacy
     * gizmo_hydro_cleanup_symlist_and_ghosts() (called after
     * hydro_force) still owns the free. Double-free would crash. */
}

