#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <ctype.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <vector>

#include "../declarations/allvars.h"
#include "../domain/oth_b0_census.h"
#include "../core/proto.h"
#include "../system/gpu_particles_arena.h"
#include "../system/mpi_allgatherv_chunked.h"
#include "../core/timestep_control.h"
#include "../core/transport_subcycle.h"   /* the sub-step count and the sub-step loop's stride */
#include "../gravity/gpu_gravity_tree.h"   /* gpu_gravity_tree_mark_born_current */
#include "../mesh/neighbor_list.h"
#include "../mesh/gpu_neighbor_list.h"
#include "../mesh/ghost_writeback.h"
#include "../gravity/let_data.h"
#include "../mesh/source_reach_map.h"
#include "../cooling/disk_betacool.h"
#include "../cooling/planet_heating.h"
#include "../solids/grain_promotion.h"


/*! \file run.c
 *  \brief  iterates over timesteps, main loop
 */
/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * heavily (adding/removing calls, re-ordering some routines, and
 * adding hooks to new elements such as particle splitting, as necessary)
 * for GIZMO by Phil Hopkins (phopkins@caltech.edu) and Mike Grudic (also
 * adding options needed for higher-order Runge-Kutta and Hermite integration)
 */


/* Forward declarations for cpu.txt force-print flag (defined below near
 * write_cpu_log; called from the step loop in run() above). */
extern "C" void gizmo_cpu_log_request_force_print(void);
extern "C" int  gizmo_cpu_log_consume_force_print(void);



/* Keep the existing FILE formatting for both text logs. The memory streams
 * start lazily after begrun has written any headers to the destination files. */
struct StepLogBuffer {
    FILE *stream = nullptr;
    char *data = nullptr;
    size_t size = 0;

    FILE *writer(FILE *file)
    {
        if(!stream) {stream = open_memstream(&data, &size);}
        return stream ? stream : file;
    }

    void flush(FILE *file)
    {
        if(stream) {
            fclose(stream);
            stream = nullptr;
            if(size) {fwrite(data, 1, size, file);}
            free(data);
            data = nullptr;
            size = 0;
        }
        if(file) {fflush(file);}
    }
};

static StepLogBuffer cpu_log_buffer;
#ifdef OUTPUT_ADDITIONAL_RUNINFO
static StepLogBuffer balance_log_buffer;
#endif

static void flush_step_logs()
{
    if(ThisTask == 0) {
        cpu_log_buffer.flush(FdCPU);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        balance_log_buffer.flush(FdBalance);
#endif
    }
}

/* --------------------------------------------------------------------------
 * Controlled-stop / bad-stop helper (no-MPI_Abort policy). See core/proto.h for
 * the contract. First-set wins; the local code is not cleared after collection.
 * The diagnostic is COPIED into owned static storage (callers may pass stack
 * buffers), so there is no lifetime requirement on the caller's reason string.
 * -------------------------------------------------------------------------- */
static std::atomic<int> ControlledStop_LocalCode{0};
static int  ControlledStop_GlobalCode = 0;
/* Owned static storage for the first-set local diagnostic. We COPY here rather
 * than store the caller's pointer: callers may pass stack buffers, so a stored
 * const char* would dangle. */
static char ControlledStop_LocalDiag[MAX_PATH_BUFFERSIZE_TOUSE] = {0};

#ifdef TRANSPORT_SUBCYCLE
/* A staged batch containing optional CSR metadata may be retried without it.
 * The batch helper drains submitted work before reporting a recoverable failure. */
static thread_local bool retrying_optional_long_rows = false;

bool hydro_substep_upload_long_row_batch(const gizmo_gpu_copy_region *regions, int required, int total,
                                         bool &long_ids_valid)
{
    if(total > required) {
        struct OptionalBatchScope {
            OptionalBatchScope() {retrying_optional_long_rows = true;}
            ~OptionalBatchScope() {retrying_optional_long_rows = false;}
        } scope;
        if(gizmo_gpu_copy_to_device_staged_batch(regions, total)) {return true;}
        long_ids_valid = false;
    }
    return gizmo_gpu_copy_to_device_staged_batch(regions, required) != 0;
}
#endif

void gizmo_request_controlled_stop(int code, const char *reason,
                                   const char *file, int line, const char *func)
{
#ifdef TRANSPORT_SUBCYCLE
    constexpr char batch_error[] = "gizmo_gpu_copy_to_device_staged_batch: ";
    if(retrying_optional_long_rows && code == 90009001 && reason
       && strncmp(reason, batch_error, sizeof(batch_error) - 1) == 0) {return;}
#endif
    /* No MPI, no allocation, no Kokkos calls — safe inside per-particle
     * loops or device-dispatcher callers. First-set-wins; copy the diagnostic
     * into owned storage immediately (subsequent bad-state flow may clobber
     * the caller's buffer or fail before global polling). Threaded particle loops can reach this, so the
     * first-set-wins check and the copy are one critical section. */
#ifdef _OPENMP
#pragma omp critical(gizmo_controlled_stop_request)
#endif
    if(ControlledStop_LocalCode == 0) {
        snprintf(ControlledStop_LocalDiag, MAX_PATH_BUFFERSIZE_TOUSE,
                 "%s (%s()/%s/line %d)",
                 reason ? reason : "(no reason given)",
                 func ? func : "(?)", file ? file : "(?)", line);
        ControlledStop_LocalCode = code;
        /* Printed here by the requesting rank: the drain reports only rank 0's own reason. */
        printf("Controlled stop requested on task %d (code=%d): %s\n", ThisTask, code, ControlledStop_LocalDiag);
        fflush(stdout);
    }
}

void gizmo_collect_controlled_stop(void)
{
    int local = ControlledStop_LocalCode, global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    ControlledStop_GlobalCode = global;
}

/* One small record keeps the sum, extrema and stop vote in collective order.
 * The contiguous type prevents MPI from splitting a record across callbacks. */
void gizmo_reduce_step_control(StepControlReduction &values)
{
    static MPI_Datatype type = MPI_DATATYPE_NULL;
    static MPI_Op op = MPI_OP_NULL;
    static_assert(sizeof(StepControlReduction) == 5 * sizeof(long long), "step reduction layout");
    if(type == MPI_DATATYPE_NULL) {
        MPI_Type_contiguous(5, MPI_LONG_LONG, &type);
        MPI_Type_commit(&type);
        MPI_Op_create([](void *in, void *inout, int *len, MPI_Datatype *) {
            const auto *src = static_cast<const StepControlReduction *>(in);
            auto *dst = static_cast<StepControlReduction *>(inout);
            for(int i = 0; i < *len; ++i) {
                dst[i].sum += src[i].sum;
                for(int j = 0; j < 3; ++j) {dst[i].max[j] = std::max(dst[i].max[j], src[i].max[j]);}
                dst[i].stop = std::max(dst[i].stop, src[i].stop);
            }
        }, 1, &op);
    }
    values.stop = ControlledStop_LocalCode.load();
    MPI_Allreduce(MPI_IN_PLACE, &values, 1, type, op, MPI_COMM_WORLD);
    ControlledStop_GlobalCode = values.stop;
}

#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
struct StepControlWithZoomHandles {
    MPI_Datatype type = MPI_DATATYPE_NULL;
    MPI_Op op = MPI_OP_NULL;
};
static int step_control_zoom_release(MPI_Comm, int, void *value, void *)
{
    auto &h = *static_cast<StepControlWithZoomHandles *>(value);
    const int op_rc = MPI_Op_free(&h.op);
    const int ty_rc = MPI_Type_free(&h.type);
    return op_rc == MPI_SUCCESS ? ty_rc : op_rc;
}
void gizmo_reduce_step_control_with_zoom(StepControlReduction &values, double *zoom_buf)
{
    constexpr int K = SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM;
    constexpr int N = 5 * K;
    struct StepControlWithZoom {
        StepControlReduction ctrl;
        double zoom[N];
    };
    static_assert(sizeof(StepControlReduction) == 5 * sizeof(long long) &&
                  offsetof(StepControlReduction, stop) == 4 * sizeof(long long),
                  "StepControlReduction layout must be 5 contiguous long longs for MPI_LONG_LONG");
    static StepControlWithZoomHandles handles;
    static const bool registered = [] {
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        if(!initialized || finalized) {return false;}
        int blocklens[2] = {5, N};
        MPI_Aint displs[2] = {
            (MPI_Aint)offsetof(StepControlWithZoom, ctrl),
            (MPI_Aint)offsetof(StepControlWithZoom, zoom)
        };
        MPI_Datatype types[2] = {MPI_LONG_LONG, MPI_DOUBLE};
        MPI_Datatype raw_type = MPI_DATATYPE_NULL;
        if(MPI_Type_create_struct(2, blocklens, displs, types, &raw_type) != MPI_SUCCESS) {return false;}
        const int rsz_rc = MPI_Type_create_resized(raw_type, 0, (MPI_Aint)sizeof(StepControlWithZoom), &handles.type);
        MPI_Type_free(&raw_type);
        if(rsz_rc != MPI_SUCCESS || MPI_Type_commit(&handles.type) != MPI_SUCCESS) {return false;}
        const int op_rc = MPI_Op_create([](void *in, void *inout, int *len, MPI_Datatype *) {
            const auto *src = static_cast<const StepControlWithZoom *>(in);
            auto *dst = static_cast<StepControlWithZoom *>(inout);
            for(int i = 0; i < *len; ++i) {
                dst[i].ctrl.sum += src[i].ctrl.sum;
                for(int j = 0; j < 3; ++j) {dst[i].ctrl.max[j] = std::max(dst[i].ctrl.max[j], src[i].ctrl.max[j]);}
                dst[i].ctrl.stop = std::max(dst[i].ctrl.stop, src[i].ctrl.stop);
                for(int j = 0; j < 4 * K; ++j) {
                    if(src[i].zoom[j] > dst[i].zoom[j]) {dst[i].zoom[j] = src[i].zoom[j];}
                }
                for(int j = 4 * K; j < N; ++j) {dst[i].zoom[j] += src[i].zoom[j];}
            }
        }, 1, &handles.op);
        if(op_rc != MPI_SUCCESS) {return false;}
        int key = MPI_KEYVAL_INVALID;
        return MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, step_control_zoom_release, &key, nullptr) == MPI_SUCCESS &&
               MPI_Comm_set_attr(MPI_COMM_SELF, key, &handles) == MPI_SUCCESS &&
               MPI_Comm_free_keyval(&key) == MPI_SUCCESS;
    }();
    if(!registered || handles.op == MPI_OP_NULL) {
        gizmo_fatal_hard_exit_reviewed(90002007, "step-control zoom reduction registration failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    StepControlWithZoom pack{};
    pack.ctrl = values;
    pack.ctrl.stop = ControlledStop_LocalCode.load();
    memcpy(pack.zoom, zoom_buf, (size_t)N * sizeof(double));
    MPI_Allreduce(MPI_IN_PLACE, &pack, 1, handles.type, handles.op, MPI_COMM_WORLD);
    values = pack.ctrl;
    memcpy(zoom_buf, pack.zoom, (size_t)N * sizeof(double));
    ControlledStop_GlobalCode = values.stop;
}
#endif

#if defined(TRANSPORT_SUBCYCLE) && !defined(KETJU_REGULARIZATION) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES)
struct StepControlWithTransportReduction {
    StepControlReduction ctrl;
    double neg_min_transport;
    double max_hydro;
};

static void gizmo_reduce_step_control_with_transport(StepControlWithTransportReduction &values)
{
    static MPI_Datatype type = MPI_DATATYPE_NULL;
    static MPI_Op op = MPI_OP_NULL;
    if(type == MPI_DATATYPE_NULL) {
        int blocklens[3] = {5, 1, 1};
        MPI_Aint displs[3] = {
            (MPI_Aint)offsetof(StepControlWithTransportReduction, ctrl),
            (MPI_Aint)offsetof(StepControlWithTransportReduction, neg_min_transport),
            (MPI_Aint)offsetof(StepControlWithTransportReduction, max_hydro)
        };
        MPI_Datatype types[3] = {MPI_LONG_LONG, MPI_DOUBLE, MPI_DOUBLE};
        MPI_Datatype raw_type = MPI_DATATYPE_NULL;
        MPI_Type_create_struct(3, blocklens, displs, types, &raw_type);
        MPI_Type_create_resized(raw_type, 0, (MPI_Aint)sizeof(StepControlWithTransportReduction), &type);
        MPI_Type_free(&raw_type);
        MPI_Type_commit(&type);
        MPI_Op_create([](void *in, void *inout, int *len, MPI_Datatype *) {
            const auto *src = static_cast<const StepControlWithTransportReduction *>(in);
            auto *dst = static_cast<StepControlWithTransportReduction *>(inout);
            for(int i = 0; i < *len; ++i) {
                dst[i].ctrl.sum += src[i].ctrl.sum;
                for(int j = 0; j < 3; ++j) {dst[i].ctrl.max[j] = std::max(dst[i].ctrl.max[j], src[i].ctrl.max[j]);}
                dst[i].ctrl.stop = std::max(dst[i].ctrl.stop, src[i].ctrl.stop);
                dst[i].neg_min_transport = std::max(dst[i].neg_min_transport, src[i].neg_min_transport);
                dst[i].max_hydro = std::max(dst[i].max_hydro, src[i].max_hydro);
            }
        }, 1, &op);
    }
    values.ctrl.stop = ControlledStop_LocalCode.load();
    MPI_Allreduce(MPI_IN_PLACE, &values, 1, type, op, MPI_COMM_WORLD);
    ControlledStop_GlobalCode = values.ctrl.stop;
}
#endif
namespace {
using TimebinLogHistogram = std::array<long long, 2 * TIMEBINS>;

TimebinLogHistogram read_timebin_log_histogram()
{
    TimebinLogHistogram histogram{};
    for(int b = 0; b < TIMEBINS; ++b) {
        histogram[b] = TimeBinCount[b];
        histogram[b + TIMEBINS] = TimeBinCountGas[b];
    }
    return histogram;
}

struct SyncPointLogReceipt {
    long long step = -1;
    integertime tick = -1;
    long long tot_n_gas = -1;
    long long tot_num_part = -1;
    std::array<char, TIMEBINS> active_bins{};
    TimebinLogHistogram local{};
    TimebinLogHistogram global{};
};

struct SyncPointBinVote {
    StepControlReduction control;
    TimebinLogHistogram histogram;
};

SyncPointLogReceipt sync_point_log_receipt;

void write_timebin_log(const TimebinLogHistogram &histogram);

void output_sync_point_log()
{
    const auto &receipt = sync_point_log_receipt;
    if(receipt.step != All.NumCurrentTiStep || receipt.tick != All.Ti_Current
       || receipt.local != read_timebin_log_histogram()) {
        gizmo_fatal_fast_exit(90001001, "time-bin histogram changed after the sync-point vote");
    }
    write_timebin_log(receipt.global);
}

void reduce_sync_point_bins(StepControlReduction &values)
{
    static MPI_Datatype type = MPI_DATATYPE_NULL;
    static MPI_Op op = MPI_OP_NULL;
    constexpr int words = 5 + 2 * TIMEBINS;
    static_assert(sizeof(SyncPointBinVote) == words * sizeof(long long), "sync-point bin vote layout");
    if(type == MPI_DATATYPE_NULL) {
        MPI_Type_contiguous(words, MPI_LONG_LONG, &type);
        MPI_Type_commit(&type);
        MPI_Op_create([](void *in, void *inout, int *len, MPI_Datatype *) {
            const auto *src = static_cast<const SyncPointBinVote *>(in);
            auto *dst = static_cast<SyncPointBinVote *>(inout);
            for(int i = 0; i < *len; ++i) {
                auto &control = dst[i].control;
                const auto &other = src[i].control;
                control.sum += other.sum;
                for(int j = 0; j < 3; ++j) {control.max[j] = std::max(control.max[j], other.max[j]);}
                control.stop = std::max(control.stop, other.stop);
                for(int b = 0; b < 2 * TIMEBINS; ++b) {dst[i].histogram[b] += src[i].histogram[b];}
            }
        }, 1, &op);
    }

    /* Candidate drift below changes geometry and keeps this membership epoch. */
    auto &receipt = sync_point_log_receipt;
    receipt.step = All.NumCurrentTiStep;
    receipt.tick = All.Ti_Current;
    receipt.tot_n_gas = (long long)All.TotN_gas;
    receipt.tot_num_part = (long long)All.TotNumPart;
    for(int b = 0; b < TIMEBINS; ++b) {receipt.active_bins[b] = TimeBinActive[b] ? 1 : 0;}
    receipt.local = read_timebin_log_histogram();
    SyncPointBinVote vote{values, receipt.local};
    vote.control.stop = ControlledStop_LocalCode.load();
    MPI_Allreduce(MPI_IN_PLACE, &vote, 1, type, op, MPI_COMM_WORLD);
    values = vote.control;
    ControlledStop_GlobalCode = values.stop;
    receipt.global = vote.histogram;
}
} // namespace

bool sync_point_global_active_gas_count(long long *out)
{
    if(!out) {return false;}
    const auto &receipt = sync_point_log_receipt;
    if(receipt.step != All.NumCurrentTiStep || receipt.tick != All.Ti_Current
       || receipt.tot_n_gas != (long long)All.TotN_gas) {
        return false;
    }
    long long total = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        if((TimeBinActive[b] ? 1 : 0) != receipt.active_bins[b]) {return false;}
        if(receipt.active_bins[b]) {total += receipt.global[b + TIMEBINS];}
    }
    *out = total;
    return true;
}

bool sync_point_global_active_nongas_count(long long *out)
{
    if(!out) {return false;}
    const auto &receipt = sync_point_log_receipt;
    if(receipt.step != All.NumCurrentTiStep || receipt.tick != All.Ti_Current
       || receipt.tot_n_gas != (long long)All.TotN_gas
       || receipt.tot_num_part != (long long)All.TotNumPart) {
        return false;
    }
    long long total = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        if((TimeBinActive[b] ? 1 : 0) != receipt.active_bins[b]) {return false;}
        if(receipt.active_bins[b]) {
            if(receipt.global[b] < receipt.global[b + TIMEBINS]) {return false;}
            total += receipt.global[b] - receipt.global[b + TIMEBINS];
        }
    }
    *out = total;
    return true;
}

void sync_point_invalidate_active_gas_receipt(void)
{
    sync_point_log_receipt.step = -1;
}

#ifdef KETJU_REGULARIZATION
int gizmo_collect_controlled_stop_and_max(int value)
{
    int local[2] = {ControlledStop_LocalCode, value}, global[2] = {0, 0};
    MPI_Allreduce(local, global, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    ControlledStop_GlobalCode = global[0];
    return global[1];
}
#endif

int         gizmo_controlled_stop_code(void)         { return ControlledStop_GlobalCode; }
const char *gizmo_controlled_stop_local_reason(void) { return (ControlledStop_LocalCode != 0) ? ControlledStop_LocalDiag : NULL; }

/* Collective poll helper: run the Allreduce and return the global stop code.
 * Use ONLY at top-level control-flow points every rank reaches (e.g. early in
 * begrun after each setup phase, or the run-loop boundaries) so a flagging
 * rank's request is propagated and the caller can return/break to the clean
 * gizmo_kokkos_finalize() + MPI_Finalize() shutdown. */
int gizmo_poll_controlled_stop(void) { gizmo_collect_controlled_stop(); return gizmo_controlled_stop_code(); }

/* Collective clean exit: release any kept GPU/AMG resources and finalize Kokkos
 * BEFORE MPI_Finalize(), matching main()'s shutdown order. */
[[noreturn]] void gizmo_clean_exit(int status)
{
    flush_step_logs();
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
    mg_free_kept_amg_hierarchy(0);
#ifdef GALSF_RESOLVEDISM_RECORDS
    single_star_records_free_all(); /* Kokkos shared space: before Kokkos is finalised */
#endif
    let_pack_free_node_arena();
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
    stellar_evolution_tables_free(); /* device copies and the node-shared window, before Kokkos and MPI end */
#endif
    gizmo_kokkos_finalize();  /* must precede MPI_Finalize */
    if(status == 0 && (gizmo_controlled_stop_code() != 0 || gizmo_controlled_stop_local_reason() != NULL))
    {
        status = 1;
    }
    int mpi_init = 0, mpi_fin = 0;
    MPI_Initialized(&mpi_init);
    MPI_Finalized(&mpi_fin);
    if(mpi_init && !mpi_fin) { MPI_Finalize(); }
    exit(status);
}

/* Graceful drain at an existing collective phase
 * boundary (no MPI_Abort). Call ONLY on the unconditional all-rank path -- in place of, or
 * immediately after, an existing MPI_Barrier / collective -- so every rank
 * reaches it in the same collective order. gizmo_collect_controlled_stop() is
 * itself an Allreduce(MAX); it synchronizes all ranks exactly like a barrier, so
 * used as a drop-in barrier replacement it adds the bad-stop poll WITHOUT adding
 * a collective. If ANY rank requested a bad stop earlier in the phase, every
 * rank prints a receipt and unwinds via the clean shutdown (kokkos finalize +
 * MPI_Finalize + nonzero exit) -- never MPI_Abort. No-op return otherwise. */
void gizmo_drain_selfshield_async_only(void)
{
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    selfshield_finish_async();
#endif
}

void gizmo_stop_poll_local_drains(void)
{
    gpu_top_bounds_drain_async();
    gpu_finish_first_halfstep_kick(false);
    gpu_finish_second_halfstep_kick();
    hydro_force_finish_final_async();
    gizmo_drain_selfshield_async_only();
}

#if GIZMO_DEFER_SECOND_KICK_PAST_MECHFB
static void gizmo_stop_poll_local_drains_keep_second_kick(void)
{
    gpu_top_bounds_drain_async();
    gpu_finish_first_halfstep_kick(false);
    if(gpu_second_halfstep_kick_try_finish_if_ready()) {
        hydro_force_finish_final_async();
    }
    gizmo_drain_selfshield_async_only();
}
#endif

void gizmo_exit_bad_stop_if_requested(const char *poll_site)
{
    gizmo_stop_poll_local_drains();
    gizmo_collect_controlled_stop();
    if(gizmo_controlled_stop_code() == 0) { return; }
    report_memory_ledger("controlled-stop");  /* all ranks past the code!=0 check; show memory state at the stop */
    if(ThisTask == 0) {
        const char *r = gizmo_controlled_stop_local_reason();
        printf("Graceful bad-stop drained at phase boundary '%s' (code=%d): %s. "
               "Finalizing cleanly (no MPI_Abort).\n",
               poll_site ? poll_site : "(?)", gizmo_controlled_stop_code(),
               r ? r : "(reason set on other rank only)");
        fflush(stdout);
    }
    gizmo_clean_exit(1);      /* small fixed nonzero; full code/reason printed above */
}

/* The reviewed last-resort termination (formerly gizmo_emergency_hold_reviewed,
 * an infinite scancel-wait hold + device fence -- itself a GH200 node-lock
 * amplifier) is now gizmo_fatal_hard_exit_reviewed in core/gizmo_fatal.cc: a
 * no-cleanup fail-fast _exit. This function's graceful (collective) counterpart
 * gizmo_exit_bad_stop_if_requested() above is the ONLY path that finalizes. */


/*! This routine contains the main simulation loop that iterates over
 * single timesteps. The loop terminates when the cpu-time limit is
 * reached, when a `stop' file is found in the output directory, or
 * when the simulation ends because we arrived at TimeMax.
 */

#ifdef TRANSPORT_SUBCYCLE
/* Establish the current step's global transport subcycle count before hydro_force()
   consumes All.Transport_Subcycle_dt_fraction (radiation-pressure slab factor and
   momentum cap) and before calculate_non_standard_physics() runs the sub-step loop. */
static void compute_transport_subcycle_count(bool have_prereduced = false,
                                             double prereduced_min_transport = MAX_REAL_NUMBER,
                                             double prereduced_max_hydro = 0.0)
{
    double min_transport_dt_global = MAX_REAL_NUMBER, max_hydro_dt_global = 0.0;
    if(have_prereduced) {
        min_transport_dt_global = prereduced_min_transport;
        max_hydro_dt_global = prereduced_max_hydro;
    } else {
        double min_transport_dt_local = MAX_REAL_NUMBER, max_hydro_dt_local = 0;
        StepActiveDeviceView active;
        if(step_borrow_active_device(active)) {
            step_transport_timestep_bounds(active, min_transport_dt_local, max_hydro_dt_local);
        } else {
            step_materialize_active();
            for(int idx : ActiveParticleList) {
                if(P[idx].Type != 0 || P[idx].Mass <= 0) continue;
                double hydro_dt = get_particle_timestep_in_physical(idx, P);
                if(CellP[idx].Transport_Dt_Subcycle > 0) {min_transport_dt_local = DMIN(min_transport_dt_local, (double)CellP[idx].Transport_Dt_Subcycle);}
                max_hydro_dt_local = DMAX(max_hydro_dt_local, hydro_dt);
            }
        }
        double bounds[2] = {-min_transport_dt_local, max_hydro_dt_local};
        MPI_Allreduce(MPI_IN_PLACE, bounds, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        min_transport_dt_global = -bounds[0];
        max_hydro_dt_global = bounds[1];
    }
    All.Transport_Subcycle_N = transport_subcycle_need(max_hydro_dt_global, min_transport_dt_global, TRANSPORT_SUBCYCLE);
    All.Transport_Subcycle_dt_fraction = 1.0 / (double)All.Transport_Subcycle_N;
    if(ThisTask == 0 && All.Transport_Subcycle_N > 1)
        printf("Transport subcycling: %d sub-steps (hydro_dt/transport_dt = %.1f)\n",
               All.Transport_Subcycle_N, max_hydro_dt_global / min_transport_dt_global);
}
#endif

#ifdef HYDRO_DIFFERENTIABLE
/* Single deterministic forward step used by Revolve checkpoint replay during the reverse sweep.
 * Mirrors the exact hydro/kick/drift sequence of run() without writing snapshots or logs. */
static void run_one_diff_replay_step(void)
{
    find_timesteps();
    do_first_halfstep_kick();
    find_next_sync_point_and_drift(); /* no motion bounds: the tree is that of another state, and is rebuilt below */
    gpu_step_sidx_invalidate();
    gizmo_full_drift_to(All.Ti_Current);
    domain_Decomposition(0, 0, 0, 0); /* on one task too: it wraps the box and follows the domain extent */
    DomainReconstructFlag = 0;
    TreeReconstructFlag = 1;
    gravity_clear_pending_motion_bounds();
    compute_grav_accelerations();
    compute_hydro_densities_and_forces();
    source_reach_map_build_if_due_no_discovery();
    do_second_halfstep_kick();
}
#endif

void run(void)
{
    cpu_charge(CPU_MISC, measure_time());
#ifdef HYDRO_DIFFERENTIABLE
    int diff_step_idx = 0;
#endif

    if(RestartFlag != 1)		/* need to compute forces at initial synchronization time, unless we restarted from restart files */
    {
#ifdef COOLING
        cooling_set_step_start(MPI_Wtime());
#endif
        output_log_messages();

        domain_Decomposition(0, 0, 0, 0);
        make_list_of_active_particles();

        set_non_standard_physics_for_current_time();

        compute_grav_accelerations();	/* compute gravitational accelerations for synchronous particles */

#ifdef HYDRO_DIFFERENTIABLE
        gizmo_diff_init_and_capture_ic();
#endif
#ifdef TRANSPORT_SUBCYCLE
        compute_transport_subcycle_count();
#endif
#if !(defined(GENERAL_RELATIVITY) && defined(GR_TEST_PARTICLE)) /* GR geodesic test particles: no hydro */
        compute_hydro_densities_and_forces();	/* densities, gradients, & hydro-accels for synchronous particles */
#endif
#ifdef HYDRO_DIFFERENTIABLE
        gizmo_diff_after_initial_forces();
#endif
        source_reach_map_build_if_due_no_discovery();	/* fallback if hydro/force_update_hmax did not run at All.Ti_Current (no-op if already built or discovery ran) */
#ifdef GENERAL_RELATIVITY
        compute_initial_accelerations(); /* GR: seed HydroAccel/DtInternalEnergy from the initial fluxes (a first kick over a nominal step) */
#endif

        calculate_non_standard_physics();	/* source terms are here treated in a strang-split fashion */
#ifdef GRAVITY_HYBRID_OPENING_CRIT
        /* The first step's single Barnes-Hut pass (accel.cc) leaves the relative criterion without a scale: OldAcc is
           promoted from the latest walk only by a tree build, and the import is pruned against it.  So the next step
           builds, whatever its active fraction (an all-active first step already asks for that build unless
           TreeRebuild_ActiveFraction >= 1; under RANDOMIZE_GRAVTREE the request makes it a full decomposition). */
        if(All.TypeOfOpeningCriterion == 1) {TreeReconstructFlag = 1;}
#endif
    }
    else
    {
        /* The restart files carry the authoritative state -- particles, domains, the integer
         * timeline -- but not the tree the gravity walk actually reads: its GPU node mirror and
         * its installed foreign nodes are derived from that state and are rebuilt, never stored.
         * Build them once here, from what was just restored, so the first step can reuse a tree
         * the same way any other step does. Particle order and the domain assignment are left
         * exactly as they were read. The full drift is the standard precondition for a tree
         * build: a restart file written on the periodic timer can hold particles that were never
         * drifted to the sync point. */
        set_softenings();
        gizmo_full_drift_to(All.Ti_Current);
        int build_status = force_treebuild_gravity();
        if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD)
        {
            /* A particle lies outside the extent the restored domain was built on: re-measure it with a
             * full decomposition, without a refinement pass, and build on that. */
            if(ThisTask == 0) {printf("Restart tree build: a particle lies outside the restored domain extent; doing a full domain decomposition first.\n"); fflush(stdout);}
            /* Restart files restore P[]/CellP[] work history; preserve it across this recovery decomposition. */
            domain_Decomposition(0, 0, 0, 1, /*prefer_host_rearrange=*/false, /*preserve_work_history=*/true);
            gravity_clear_pending_motion_bounds();   /* noted against the top tree just replaced */
            build_status = force_treebuild_gravity();
            if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD) {endrun(91574);}
        }
        if(build_status == FORCE_TREE_NEEDS_OWNERSHIP_RESTORE)
        {
            /* The restart restored the domain assignment but not the tree, so there is no usable
             * attachment record for any particle that has since crossed a top-leaf boundary.  Hand
             * those back to the ranks whose top-leaves they now sit in, without a refinement pass,
             * and rebuild. */
            if(ThisTask == 0) {printf("Restart tree build: restoring geometric particle ownership first.\n"); fflush(stdout);}
            /* Restart files restore P[]/CellP[] work history; preserve it across this recovery decomposition. */
            domain_Decomposition_light(0, 0, /*preserve_work_history=*/true);
            const int retry_status = force_treebuild_gravity();
            if(retry_status < 0)
            {
                if(ThisTask == 0) {printf("Restart tree build still failed (status %d) after restoring particle ownership. Stopping.\n", retry_status); fflush(stdout);}
                endrun(91568);
                gizmo_exit_bad_stop_if_requested("run:restart_treebuild_retry");
            }
        }
        /* Same proof as the main-step build in gravtree.cc: a full drift ran
         * immediately above, so this tree's node geometry describes this time and
         * its mirror was filled from it.  Record it, or the first post-restart
         * step reads the tree as uncertified whenever the dynamic tree update
         * routes to the host -- which it does on the same candidate-count test
         * the gravity walk uses, so the sweep that would otherwise certify is
         * exactly what gets skipped.
         * Recorded AFTER the bad-stop drain below: force_treebuild can request a
         * controlled stop during GPU finalize / LET / pseudo handling and still
         * return, and a tree whose build asked to stop must never be recorded as
         * current -- not even for the few statements before the poll exits. */
        gizmo_exit_bad_stop_if_requested("run:restart_treebuild");
        if(gizmo_full_drift_ti() == All.Ti_Current) {gpu_gravity_tree_mark_born_current(All.Ti_Current);}
#ifdef HYDRO_DIFFERENTIABLE
        if(All.DiffObjectiveMode != 0 || All.DiffAdjointSeedFile[0] != '\0')
        {
            if(ThisTask == 0)
            {
                printf("HYDRO_DIFFERENTIABLE: RestartFlag == 1 cannot differentiate across a restart boundary "
                       "(Revolve checkpoints are not persisted in restart files). Run from RestartFlag == 0.\n");
                fflush(stdout);
            }
            endrun(88403);
        }
#endif
    }
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
    eos_limits_emit(1); /* what startup needed, before any step */
#endif

    while(1)			/* main timestep iteration loop */
    {
#ifdef COOLING
        cooling_set_step_start(MPI_Wtime());
#endif
        compute_statistics();	/* regular statistics outputs (like total energy) */
        cpu_charge(CPU_LOGMSG, measure_time());

        write_cpu_log();		/* output some CPU usage log-info (accounts for everything needed up to the current sync-point) */

        if((All.Ti_Current >= TIMEBASE) || (All.Time > All.TimeMax)) /* check whether we reached the final time */
        {
            if(ThisTask == 0) {printf("\nFinal time=%g reached. Simulation ends.\n", All.TimeMax);}
            gizmo_full_drift_to(All.Ti_Current); /* lazy-drift sync: restart + final snapshot need all-particle predicted state */
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
            rearrange_particle_sequence(); /* fold the last step's promoted grains into the gas block, so the restart carries their cells */
#endif
            flush_step_logs();
            restart(0); /* write a restart file to allow continuation of the run for a larger value of TimeMax */
            if(All.Ti_lastoutput != All.Ti_Current) {savepositions(All.SnapshotFileCount++);} /* make a snapshot at the final time in case none has produced at this time; this will be overwritten if All.TimeMax is increased and the run is continued */
#ifdef HYDRO_DIFFERENTIABLE
            gizmo_diff_run_adjoint_sweep(run_one_diff_replay_step);
            gizmo_diff_finalize();
#endif
            break;
        }

        gizmo_particle_storage_adaptive_step((long long)All.NumCurrentTiStep);
#ifdef HYDRO_DIFFERENTIABLE
        gizmo_diff_before_forward_step(diff_step_idx);
#endif

        const integertime next_kick = find_timesteps();

        /* The timestep and wakeup vote collected the stop code on every rank. If any
         * rank flagged a controlled-stop request earlier in the step
         * (currently only the STOP_WHEN_BELOW_MINTIMESTEP path in
         * get_timestep), all ranks now see the global code. Print +
         * break to main(), which runs gizmo_kokkos_finalize() +
         * MPI_Finalize() cleanly. NO restart written here: this is an
         * error condition (unphysical timestep), and writing a restart
         * at the error point would lock the user into the bad state +
         * clobber the prior good periodic restart. Recover from the
         * periodic restart files at run.cc:322 instead. */
        if(gizmo_controlled_stop_code() != 0) {
            if(ThisTask == 0) {
                const char *r = gizmo_controlled_stop_local_reason();
                printf("Controlled stop (code=%d): %s. Leaving run loop at "
                       "sync-point %lld, Time=%g. No restart written at the "
                       "error point -- recover from an earlier periodic "
                       "restart.\n",
                       gizmo_controlled_stop_code(),
                       r ? r : "(reason set on other rank only)",
                       (long long)All.NumCurrentTiStep, All.Time);
                fflush(stdout);
            }
            flush_step_logs();
#ifdef HYDRO_DIFFERENTIABLE
            gizmo_diff_finalize();
#endif
            break;
        }

        {   /* the wake-ups in find_timesteps drifted the particles they woke to now: their positions and radii moved,
               which the neighbour indexes and the device leaf mirror must hear before anything walks (the Hermite pass below) */
            const int *woken = NULL;
            const int n_woken = particles_woken_last(&woken);
            gizmo_mark_kernel_radius_dirty_indices(woken, n_woken);
        }
        int TreeReconstructFlag_local = TreeReconstructFlag;
#ifdef HERMITE_INTEGRATION
        HermiteOnlyFlag = 1;
        gravity_tree();	/* re-compute gravitational accelerations for synchronous particles */
        HermiteOnlyFlag = 0;
#endif
        do_first_halfstep_kick(true);	/* first kick and device bounds use the default execution instance */
        /* The kept neighbour index follows the kicked velocities before anything drifts on them. Every
           velocity change since the last kick -- the second half-kick and the end-of-step writers (winds,
           cooling back-reaction, sink drag) -- was to these same synchronous particles. */
        bool bounds_batch_drained = false;
        StepActiveDeviceView active;
        const bool has_dev_active = step_borrow_active_device(active);
        int woken_count_hint = 0;
        (void)step_woken_device_ids(&woken_count_hint);
        const bool need_active_bounds =
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
            (has_dev_active && active.count > 0);
#else
            false;
#endif
        /* Open a deferred motion-bound batch only when BOTH active and woken GPU
         * passes will launch; a single pass <= 256 particles then hits the 1-kernel
         * zero-DMA step_raise_tree_motion_small path directly. */
        const bool use_bounds_batch = need_active_bounds && (woken_count_hint > 0);
        if(use_bounds_batch) {gpu_step_raise_tree_bounds_begin_batch();}
        if(has_dev_active) {
            if(active.count) {
                gpu_step_sidx_raise_motion_device(active.ids, active.count);
                ghost_s2_note_kicked_device(active.ids, active.count);
                bool drained = false;
                const bool raised = gpu_step_raise_tree_bounds(active.ids, active.count, false, drained);
                if(drained) {bounds_batch_drained = true;}
                if(!raised) {
                    bool flush_drained = false;
                    gpu_step_raise_tree_bounds_flush_batch(flush_drained);
                    gpu_finish_first_halfstep_kick(bounds_batch_drained || flush_drained);
                    bounds_batch_drained = true;
                    OTH_HOST_ACQ_SITE(ActiveBoundsHost, true);
                    step_materialize_active();
                    gravity_note_radius_growth_rates(ActiveParticleList.data(), active.count);
                    if(use_bounds_batch) {gpu_step_raise_tree_bounds_begin_batch();}
                }
            }
        } else {
            bool flush_drained = false;
            gpu_step_raise_tree_bounds_flush_batch(flush_drained);
            gpu_finish_first_halfstep_kick(bounds_batch_drained || flush_drained);
            bounds_batch_drained = true;
            step_materialize_active();
            const int active_count = int(ActiveParticleList.size());
            OTH_HOST_ACQ_SITE(ActiveBoundsHost, active_count > 0);
            gpu_step_sidx_raise_motion(ActiveParticleList.data(), active_count);
            ghost_s2_note_kicked_host(ActiveParticleList.data(), active_count);
            gravity_note_radius_growth_rates(ActiveParticleList.data(), active_count);
            if(use_bounds_batch) {gpu_step_raise_tree_bounds_begin_batch();}
        }
        {
            int count = 0;
            const int *device_woken = step_woken_device_ids(&count);
            if(device_woken) {
                gpu_step_sidx_raise_motion_device(device_woken, count);
                ghost_s2_note_kicked_device(device_woken, count);
                bool woken_drained = false;
                if(!gpu_step_raise_tree_bounds(device_woken, count, true, woken_drained)) {
                    bool flush_drained = false;
                    gpu_step_raise_tree_bounds_flush_batch(flush_drained);
                    gpu_finish_first_halfstep_kick(bounds_batch_drained || woken_drained || flush_drained);
                    bounds_batch_drained = true;
                    try {
                        std::vector<int> woken(count);
                        if(gizmo_gpu_copy_from_device_staged(woken.data(), device_woken, size_t(count) * sizeof(int))) {
                            OTH_HOST_ACQ_SITE(WokenBoundsHost, true);
                            OTH_HOT_DEP_IF(true);
                            gravity_note_motion_bound(woken.data(), count);
                            gravity_note_radius_growth_rates(woken.data(), count);
                        } else {
                            gizmo_request_controlled_stop(7726, "could not download woken IDs for host tree bounds",
                                                          __FILE__, __LINE__, __FUNCTION__);
                        }
                    } catch(const std::bad_alloc &) {
                        gizmo_request_controlled_stop(7726, "woken list needed by host tree could not be allocated", __FILE__, __LINE__, __FUNCTION__);
                    }
                } else if(woken_drained) {
                    bounds_batch_drained = true;
                }
            } else {
                const int *woken = nullptr;
                count = particles_woken_last(&woken);
                if(count > 0) {
                    bool flush_drained = false;
                    gpu_step_raise_tree_bounds_flush_batch(flush_drained);
                    gpu_finish_first_halfstep_kick(bounds_batch_drained || flush_drained);
                    bounds_batch_drained = true;
                    gizmo_motion_bound_raise(woken, count);
                    ghost_s2_note_kicked_host(woken, count);
                    gravity_note_radius_growth_rates(woken, count);
                }
            }
        }
        {
            bool flush_drained = false;
            gpu_step_raise_tree_bounds_flush_batch(flush_drained);
            if(bounds_batch_drained || flush_drained) {
                gpu_finish_first_halfstep_kick(true);
            }
        }
        /* Every bound raised this step reaches the other ranks' copies of the top-level tree here, before
           anything drifts on it: a copy drifted past this time under its old bound would stay too narrow for
           the interval it covered, and publishing afterwards could not widen it.  A raise made later in the
           next step reaches this rank's own tree and tile indexes at once, but the other ranks' copies only
           here: a loop later in that same step decides its exports against the older bound. */
        gravity_flush_pending_motion_bounds();
        cpu_charge(CPU_KICKS, measure_time());

        find_next_sync_point_and_drift(next_kick);	/* find next synchronization point and drift particles to this time.
                                             * If needed, this function will also write an output file
                                             * at the desired time.
                                             */
        ghost_s2_advance_time(All.Ti_Current);
        gpu_top_bounds_drain_async();
        cpu_charge(CPU_DRIFT, measure_time());
        {   /* new sync point: the gas SIDX is kept across the drift (every walk
             * reads it at the time of the search); the all-types SIDX is
             * released. domain_decomp boundary below triggers the full rebuild
             * via gpu_step_sidx_invalidate_full().
             *
             * Charged to its own bucket rather than left inside the enclosing
             * residual interval: its cost keys on the particle count, not on
             * how many particles are active, so a residual bucket hides it
             * exactly where it matters most. The span contains no
             * measure_time() chain call, so charging it as a child is
             * sufficient -- the enclosing chain call deducts it automatically. */
            const double t_sidx_start = my_second();
            const double child0_sidx = CPU_ChildCharged;
            gpu_step_sidx_invalidate();
            cpu_charge_child(CPU_SIDX_REFRESH,
                             cpu_minus_children(timediff(t_sidx_start, my_second()), child0_sidx));
        }
        output_sync_point_log();	/* write this sync point using the bin vote */
        cpu_charge(CPU_LOGMSG, measure_time());

        set_non_standard_physics_for_current_time();	/* update auxiliary physics for current time */
        cpu_charge(CPU_SNAPSHOT, measure_time());   /* dominated by external table reads */

        int reconstructed_tree = 0;
#if defined(SINGLE_STAR_SINK_DYNAMICS) || defined(GRAVITY_ACCURATE_FEWBODY_INTEGRATION) || defined(HERMITE_INTEGRATION)
        if(All.NumForcesSinceLastTreeBuild > All.TreeRebuild_ActiveFraction * All.TotNumPart) {TreeReconstructFlag_local = 1;}
#endif
        /* Rebuild the tree once this much of the system is active. GlobNumForceUpdate is already
           global, so folding this in here rather than testing it below costs nothing and keeps one
           flag, reduced once, as the single statement of whether a tree is wanted this step. */
        if(GlobNumForceUpdate > All.TreeRebuild_ActiveFraction * All.TotNumPart) {TreeReconstructFlag_local = 1;}
        /* Pick up a rebuild raised since the local copy was taken above. The drift/output in between
           can discard the tree (group finding on a snapshot does), and the reduce below overwrites
           the flag with that older copy, which would leave the reuse branch updating a tree that is
           no longer there. */
        if(TreeReconstructFlag) {TreeReconstructFlag_local = 1;}
        /* A particle drifted outside the domain extent needs the full decomposition, which re-measures it.
           Raised as 2 rather than 1 so the MAX reduction below also says whether this was the reason;
           every reader of the flag only tests it for nonzero. */
        if(DomainExtentOutgrownLocal) {DomainReconstructFlag = 2;}
#if defined(TRANSPORT_SUBCYCLE) && !defined(KETJU_REGULARIZATION) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES)
        double pre_min_transport_loc = MAX_REAL_NUMBER, pre_max_hydro_loc = 0.0;
        const bool tb_peek_ok = step_try_peek_drift_transport_bounds(pre_min_transport_loc, pre_max_hydro_loc);
        StepControlWithTransportReduction rebuild_tb{
            {ForceAddElementToTree_CallsSinceBuild,
             {TreeReconstructFlag_local, DomainReconstructFlag, tb_peek_ok ? 0 : 1}, 0},
            tb_peek_ok ? -pre_min_transport_loc : -MAX_REAL_NUMBER,
            tb_peek_ok ? pre_max_hydro_loc : 0.0
        };
        gizmo_reduce_step_control_with_transport(rebuild_tb);
        const StepControlReduction &rebuild = rebuild_tb.ctrl;
        const bool prereduced_tb_ready_global = (rebuild_tb.ctrl.max[2] == 0 && rebuild_tb.ctrl.stop == 0);
        const double prereduced_min_transport = -rebuild_tb.neg_min_transport;
        const double prereduced_max_hydro = rebuild_tb.max_hydro;
#else
        StepControlReduction rebuild{ForceAddElementToTree_CallsSinceBuild,
                                     {TreeReconstructFlag_local, DomainReconstructFlag, 0}, 0};
        gizmo_reduce_step_control(rebuild);
#endif
        TreeReconstructFlag = rebuild.max[0];
        DomainReconstructFlag = rebuild.max[1];
        /* Auto-rebuild guardrail.  force_add_element_to_tree
         * insertions stale the LET / pseudo-particle moments shipped on
         * the last full build.  When the global insertion count exceeds
         * 1% of TotNumPart, force a full rebuild on the next step.
         * Mass+CoM remain conserved so the bound is conservative; tighten
         * if a workload exposes drift in moment-sensitive diagnostics. */
        const long long add_elem_calls_global = rebuild.sum;
        if(add_elem_calls_global > (long long)(0.01 * All.TotNumPart))
        {
            if(ThisTask == 0)
                printf("Tree insertion limit: %lld force_add_element_to_tree insertions since last build "
                       "(> 1%% of TotNumPart=%lld) -- forcing tree rebuild this step.\n",
                       add_elem_calls_global, (long long) All.TotNumPart);
            TreeReconstructFlag = 1;
        }
        if(DomainReconstructFlag == 2 && ThisTask == 0) {printf("Domain: a particle has drifted outside the extent the domain was built on; doing a full decomposition.\n"); fflush(stdout);}
        const int domain_cadence_reached = (GlobNumForceUpdate > All.DomainBuild_ActiveFraction * All.TotNumPart);
#if defined(MHD_MODIFIED_GRADIENT) || defined(HYDRO_EXACT_FACE_CLOSURE)
        /* A global MG div(B)=0 solve drifts every inactive local gas cell to All.Ti_Current inside
         * hydro_corridor (moving Pos and rescaling KernelRadius AFTER force_update_hmax() ran on
         * active cells only) and then issues an all-gas symmetric ghost exchange that relies on
         * the gravity tree's per-type node opener bands. On a reused (dynamically updated) tree
         * those bands are stale for the drifted inactive gas, dropping cross-task faces
         * asymmetrically (ENDRUN 8801). Request a tree rebuild whenever active gas reaches
         * ActiveFractionForMGSweep so gizmo_full_drift_to() and force_treebuild() bring every gas
         * cell and node band current before hydro runs. Placed after the fused rebuild vote
         * and cadence checks so every input in the outer guard is rank-uniform and steps that already
         * rebuild (or cannot reach the MG threshold) skip the extra collective. */
        /* HYDRO_EXACT_FACE_CLOSURE drifts all gas and exchanges it the same way on the steps its global projection runs (hydro_corridor.cc decide_mg_step) */
        double mg_sweep_frac = 2.0, fc_sweep_frac = 2.0; /* above 1: never */
#ifdef MHD_MODIFIED_GRADIENT
        if(All.ActiveFractionForMGSweep <= 1.0) {mg_sweep_frac = All.ActiveFractionForMGSweep;}
#endif
#ifdef HYDRO_EXACT_FACE_CLOSURE /* same gate as decide_mg_step, which drifts all gas in every dimension */
        fc_sweep_frac = (All.NumCurrentTiStep <= 2) ? 0.0 : (double)(HYDRO_FACE_CLOSURE_ACTIVE_FRAC);
#endif
        const double all_gas_sweep_frac = DMIN(mg_sweep_frac, fc_sweep_frac);
        if(!TreeReconstructFlag && !DomainReconstructFlag && !domain_cadence_reached && All.TotN_gas > 0 && all_gas_sweep_frac <= 1.0 &&
           (double)GlobNumForceUpdate >= (1.0 - 1.0e-12) * all_gas_sweep_frac * (double)All.TotN_gas)
        {
            long long active_gas_glob = 0;
            if(!sync_point_global_active_gas_count(&active_gas_glob)) {
                long long active_gas_loc = 0;
                for(int b = 0; b < TIMEBINS; b++) {if(TimeBinActive[b]) {active_gas_loc += TimeBinCountGas[b];}}
                if(NTask > 1) {MPI_Allreduce(&active_gas_loc, &active_gas_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);}
                else {active_gas_glob = active_gas_loc;}
            }
            const double active_gas_frac = (double)active_gas_glob / (double)All.TotN_gas;
            if(active_gas_glob > 0 && (active_gas_frac >= mg_sweep_frac || (active_gas_frac >= fc_sweep_frac && active_gas_glob < (long long)All.TotN_gas))) /* the closure drifts all gas only when some is inactive */
            {
                TreeReconstructFlag = 1;
            }
        }
#endif
        /* Rebuild requests are rank-uniform here, and discovery has yet to run. */
        if(!DomainReconstructFlag && !domain_cadence_reached) {source_reach_map_preflight_decay();}
#ifdef RANDOMIZE_GRAVTREE
        /* The randomization is a change of the domain frame: it moves DomainCorner and DomainLen,
         * and DomainFac with them, and those are what turn a position into a Peano key and place
         * the top tree.  So a tree can only be built on a fresh random frame by a decomposition
         * that re-keys the particles onto it, which is what makes the decorrelation happen once
         * per scheduled rebuild, as the feature is for.  Two things therefore ask for a full
         * decomposition here: a request for a tree, and a domain step that would otherwise take
         * the lightweight repartition -- that path reuses the frame, yet it frees the tree and
         * asks for it to be rebuilt, which would stand a fresh tree on a stale frame.  The
         * in-call repair build in gravity_tree() is the one exception, and deliberately so: it
         * stays on the frame already in force.  Both flags are already reduced above, so every
         * rank derives the same answer.  The cost is that these runs give up reusing one
         * decomposition across several tree builds; the startup notice in begrun() says so. */
        if(TreeReconstructFlag || domain_cadence_reached) {DomainReconstructFlag = 1;}
#endif
        /* A decomposition always brings a new tree with it, but a new tree does not need a
         * decomposition: redistributing particles between tasks is a cost and balance question,
         * while how long a tree may be reused is an accuracy one.  The tree the rebuild below
         * produces stands on the decomposition already in place -- its extent, keys and top tree
         * are exactly the ones the reused tree was standing on, only the tree itself is fresher. */
        if(domain_cadence_reached || DomainReconstructFlag)
        {
            /* Under lazy-drift mode, move_particles only drifted ActiveParticleList;
             * non-active particles are still at their previous Ti_current. Domain
             * decomposition redistributes particles based on P[].Pos, and the
             * subsequent fresh SIDX build (post-invalidate_full) populates
             * compact_xyzh from P[].Pos — both require all-particles-at-time1.
             * Force a full eager drift before either decomp variant fires.
             * In eager mode this is a no-op (g_last_full_drift_Ti cache hit). */
            {
                const double t_drift_start = my_second();
                const double child0_drift = CPU_ChildCharged;
                gizmo_full_drift_to(All.Ti_Current);
                cpu_charge_child(CPU_DRIFT,
                                 cpu_minus_children(timediff(t_drift_start, my_second()), child0_drift));
            }
            domain_arm_step_prepay(1);   /* these also cost the step they are made for (domain.cc) */
#ifdef DOMAIN_LIGHTWEIGHT_REPARTITION
            /* Which of the two the step gets is a domain question.  This once keyed on
             * TreeReconstructFlag, so anything that merely wanted a fresh tree also suppressed the
             * lightweight repartition and bought the full decomposition; a tree request says
             * nothing about whether the top tree and the keys still describe the particles. */
            if(!DomainReconstructFlag) {domain_Decomposition_light(0, 1);}  /* lightweight repartition: reuse top tree, just rebalance */
            else
#endif
            {domain_Decomposition(0, 0, 1, 1);}  /* full decomposition needed */
            domain_arm_step_prepay(0);
#ifdef DOMAIN_LIGHTWEIGHT_REPARTITION
            if(domain_light_last_skipped_migration()) {
                /* Zero-churn light skip preserved particle slots & standing tree topology;
                 * rebuild ActiveParticleList (reconstruct_timebins was skipped) and request
                 * an exact tree refresh (device tree refit + LET refresh when eligible). */
                make_list_of_active_particles();
                TreeReconstructFlag = 1;
            } else
#endif
            {sync_point_invalidate_active_gas_receipt();}
            /* Cleared here rather than inside the decomposition, because the request is made to
               this loop: group finding raises it and then runs decompositions of its own, which
               would otherwise consume it and leave the tree storage it later frees unclaimed. */
            DomainReconstructFlag = 0;
            gravity_clear_pending_motion_bounds();
            reconstructed_tree = 1;
        }
        else if(TreeReconstructFlag)
        {
            /* Rebuild the tree, keeping the decomposition in place.  The build itself is left to
             * gravity_tree() below, which is where every build happens and which readies the
             * softenings the build reads.  The full drift is not required for the tree: it lets the
             * rebuilt tree be marked current for device-side gravity consumers, which otherwise
             * fall back to the host.  Domain steps do their own full drift before decomposing, and
             * get their active list from reconstruct_timebins(), so neither call belongs above. */
            {
                const double t_drift_start = my_second();
                const double child0_drift = CPU_ChildCharged;
                gizmo_full_drift_to(All.Ti_Current);
                cpu_charge_child(CPU_DRIFT,
                                 cpu_minus_children(timediff(t_drift_start, my_second()), child0_drift));
            }
            make_list_of_active_particles();
            gravity_clear_pending_motion_bounds();
            reconstructed_tree = 1;
        }
        else
        {
            /* update tree dynamically with kicks of last step so that it can be
             * reused. Charged to its own bucket: it only runs on reused-tree
             * steps, and on some of them its node drift covers the whole tree
             * whatever the number of active particles, so a residual bucket both
             * hides it and mixes it with unrelated per-step work. Same
             * child-charge argument as the spatial-index refresh above. */
            {
                const double t_tree_update_start = my_second();
                const double child0_tree_update = CPU_ChildCharged;
                force_update_tree();
                cpu_charge_child(CPU_FORCE_UPDATE_TREE,
                                 cpu_minus_children(timediff(t_tree_update_start, my_second()), child0_tree_update));
            }
            make_list_of_active_particles();	/* now we can set the new chain list of active particles */
        }

        if(reconstructed_tree) {
            /* Caches keyed on particle-slot identity are dropped by the
             * decomposition itself, not here: it re-indexes P[], and callers
             * outside this loop decompose too. See domain_particle_layout_changed. */
            /* Trigger a cpu.txt summary at the start of the NEXT iteration (when
             * write_cpu_log fires) — domain-decomp steps are inherently expensive,
             * a per-decomp summary is the most informative cheap-cadence sample. */
            gizmo_cpu_log_request_force_print();
        }

        /* Every rank arrives here together: the branch above is chosen from a globally summed
           active count and an all-reduced rebuild flag. A tree that could not be updated or
           rebuilt has already asked to stop, and walking it would hang rather than return, so
           drain the request here instead of carrying a broken tree into the force computation.
           On non-rebuild steps without an intervening PM or Ketju moment mutation, fold
           TreeMomentsStaleFlag into the same collective so gravity_tree() avoids a second one. */
        {
            gizmo_stop_poll_local_drains();
#ifndef KETJU_REGULARIZATION
            /* PM gravity never mutates TreeMomentsStaleFlag, so fold the poll on PM steps too. */
            const bool can_prepoll_moments = !reconstructed_tree;
            if(can_prepoll_moments) {
                int vote_loc[2] = {gizmo_controlled_stop_local_reason() != NULL ? 1 : 0, TreeMomentsStaleFlag};
                int vote_glob[2] = {0, 0};
                MPI_Allreduce(vote_loc, vote_glob, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                if(vote_glob[0] != 0) {
                    gizmo_exit_bad_stop_if_requested("run:after_tree_update");
                }
                gravity_note_prepolled_moments_stale(vote_glob[1]);
            } else {
                gizmo_exit_bad_stop_if_requested("run:after_tree_update");
            }
#else
            gizmo_exit_bad_stop_if_requested("run:after_tree_update");
#endif
        }

        compute_grav_accelerations(/*allow_active_horizon=*/true);	/* compute gravitational accelerations for synchronous particles */

#ifdef DM_DISPERSION_LOOP_ACTIVE
/*
#ifdef PMGRID
        //if(All.Ti_Current == All.PM_Ti_endstep && get_random_number(1+All.Ti_Current) < 0.05) // compute the DM velocity dispersion around gas particles every 20 PM steps, should be sufficient ? not ideal for many applications, in fact, now only acts on active //
#else
        //if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) // only acts on top-level timebin -- only enable this if you are trying to radically reduce the number of operations of this mode //
#endif
*/
        {
            disp_density();
        }
#endif

        /* flag particles which will be feedback centers, so kernel lengths can be computed for them */
#ifdef GALSF_FB_MECHANICAL
        determine_where_SNe_occur(); // for mechanical FB models
        cpu_charge(CPU_SNIIHEATING, measure_time());
#endif
#ifdef GALSF_FB_THERMAL
        determine_where_addthermalFB_events_occur(); // (same, but for simple thermal feedback models)
        cpu_charge(CPU_SNIIHEATING, measure_time());
#endif

#ifdef TRANSPORT_SUBCYCLE
#if !defined(KETJU_REGULARIZATION) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES)
        compute_transport_subcycle_count(!reconstructed_tree && prereduced_tb_ready_global,
                                         prereduced_min_transport, prereduced_max_hydro);
#else
        compute_transport_subcycle_count();
#endif
#endif
#if !(defined(GENERAL_RELATIVITY) && defined(GR_TEST_PARTICLE)) /* GR geodesic test particles: no hydro */
        compute_hydro_densities_and_forces(/*allow_defer_hf_final=*/true);	/* densities, gradients, & hydro-accels for synchronous particles */
#endif
        source_reach_map_build_if_due_no_discovery();	/* fallback if hydro/force_update_hmax did not run at All.Ti_Current (no-op if already built or discovery ran) */
#ifdef DM_HEATING
        hydro_force_finish_final_async();
        apply_dm_heating();  /* add continuous DM annihilation+decay heating into DtInternalEnergy (after hydro zeros it, before transport/cooling consumes it) */
        cpu_charge(CPU_COOLINGSFR, measure_time());
#endif

#if defined(GALSF) && defined(GALSF_FB_MECHANICAL) && !defined(HYDRO_DIFFERENTIABLE)
        int mechanical_fb_this_step_pre = (All.TotN_gas > 0);
#ifdef GALSF_LIMIT_FBTIMESTEPS_FROM_BELOW
        mechanical_fb_this_step_pre = mechanical_fb_this_step_pre && (All.Dt_Since_LastFBCalc_Gyr >= All.Dt_Min_Between_FBCalc_Gyr);
#endif
        /* Overlap closing kick with mechfb_select_active_device() on non-quiet steps, or with
         * sink_accretion / transport_subcycle / cooling under GIZMO_DEFER_SECOND_KICK_PAST_MECHFB. */
        const bool mechanical_fb_quiet_pre = mechanical_fb_this_step_pre && mechanical_fb_step_known_quiet();
        const bool defer_second_kick = (GIZMO_DEFER_SECOND_KICK_PAST_MECHFB != 0)
            || (mechanical_fb_this_step_pre
                && !mechanical_fb_quiet_pre
                && (mechfb_select_active_device_will_admit(step_active_iteration_count()) != 0));
#else
        const bool defer_second_kick = (GIZMO_DEFER_SECOND_KICK_PAST_MECHFB != 0);
#endif
        do_second_halfstep_kick(defer_second_kick);	/* this does the half-step kick at the end of the timestep */
        cpu_charge(CPU_KICKS, measure_time());
#ifdef HYDRO_DIFFERENTIABLE
        gpu_finish_second_halfstep_kick();
        gizmo_diff_after_forward_step(diff_step_idx);
        diff_step_idx++;
#endif

#if defined(GALSF) && defined(GALSF_FB_MECHANICAL)
        /* mechanical feedback after the closing kick: a step ending here closes with the forces of the gas it was taken in, not with a
           post-feedback pressure over half a step sized for the pre-feedback gas (which creates energy); the receivers' signal speed is
           raised at deposition, so the next step, which opens with this step's forces, is short */
        int mechanical_fb_this_step = (All.TotN_gas > 0);
#ifdef GALSF_LIMIT_FBTIMESTEPS_FROM_BELOW
        mechanical_fb_this_step = mechanical_fb_this_step && (All.Dt_Since_LastFBCalc_Gyr >= All.Dt_Min_Between_FBCalc_Gyr); /* the cadence decision compute_stellar_feedback made this step */
#endif
        LEDGER_STEP("pre_mech_feedback");
        if(mechanical_fb_this_step)
        {
            if(mechanical_fb_step_known_quiet()) {
#if (!defined(PARTICLE_EXCISION) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)) && !defined(TURB_DRIVING) \
    && (defined(SINK_PARTICLES) \
        || (GIZMO_POST_SINK_COLLECTIVE_STOP_POLL_GUARANTEED \
            && !(defined(FOF) && defined(GALSF_SUBGRID_WINDS))))
                /* Certified globally quiet by determine_where_SNe_occur(): skip mechanical_fb_calc_toplevel
                 * (0 launches, 0 fences, 0 mode_ar). Only enabled when no unchecked collective/neighbor-loop
                 * module intervenes before the next collective stop poll (sink_accretion, or a downstream
                 * transport_subcycle / cooling / SF collective when sink_accretion defers polling). */
#if GIZMO_DEFER_SECOND_KICK_PAST_MECHFB
                /* Keep deferred second kick overlapping sink_accretion / transport_subcycle / cooling. */
                gizmo_drain_selfshield_async_only();
#else
                gizmo_stop_poll_local_drains();
#endif
#else
                gizmo_exit_bad_stop_if_requested("run:after_mechanical_fb");
#endif
            } else {
#if defined(SINK_PARTICLES) && defined(SINK_WIND_SPAWN) && defined(GALSF_FB_MECHANICAL_SNE_SPAWN)
                sink_note_wind_spawn_possible();
#endif
                const bool mfb_stop_polled = mechanical_fb_calc_toplevel();
                gpu_finish_second_halfstep_kick();
                if(!mfb_stop_polled) {
                    gizmo_exit_bad_stop_if_requested("run:after_mechanical_fb");
                }
            }
            cpu_charge(CPU_SNIIHEATING, measure_time());
        }
#if !GIZMO_DEFER_SECOND_KICK_PAST_MECHFB
        gpu_finish_second_halfstep_kick();
#endif
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)
        single_star_feedback_finish(mechanical_fb_this_step || All.TotN_gas == 0); /* deaths done or still pending, the step's rows */
#endif
        LEDGER_STEP("post_mech_feedback"); /* after the finish, which empties a star that leaves nothing */
#endif

        calculate_non_standard_physics();	/* source terms are here treated in a strang-split fashion (sinks, cooling, FoF, RT subcycle) */
        LEDGER_STEP("step_end");

#ifdef HERMITE_INTEGRATION // we do a prediction step using the saved "old" pos, accel and jerk from the beginning of the timestep. Then we recompute accel and jerk and do the correction
        do_hermite_prediction();
        cpu_charge(CPU_KICKS, measure_time());
        HermiteOnlyFlag = 2;
        gravity_tree();	/* re-compute gravitational accelerations for synchronous particles */
        HermiteOnlyFlag = 0;
        do_hermite_correction();
        source_reach_map_drop();	/* Hermite corrector overwrites P[i].Pos; fall back to exact node bounds until next build */
        cpu_charge(CPU_KICKS, measure_time());
#endif
        /* Check whether we need to interrupt the run */
        int stopflag = 0;
        if(ThisTask == 0)
        {
            static double t_last_stopcheck = -1;
            double t_now = MPI_Wtime();
            if((t_last_stopcheck < 0) || (t_now - t_last_stopcheck >= STOP_FILE_CHECK_MIN_WALL_SECONDS))
            {
                t_last_stopcheck = t_now;
                FILE *fd;
                char stopfname[DEFAULT_PATH_BUFFERSIZE_TOUSE];
                snprintf(stopfname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%sstop", All.OutputDir);
                if((fd = fopen(stopfname, "r")))	/* Is the stop-file present? If yes, interrupt the run. */
                {
                    fclose(fd);
                    stopflag = 1;
                    unlink(stopfname);
                }
            }

            if(CPUThisRun > 0.85 * All.TimeLimitCPU)	/* are we running out of CPU-time ? If yes, interrupt run. */
            {
                printf("reaching time-limit. stopping.\n");
                stopflag = 2;
            }
            if(stopflag == 0 && (CPUThisRun - All.TimeLastRestartFile) >= All.CpuTimeBetRestartFile)
            {
                /* is it time to write one of the regularly spaced restart-files? */
                All.TimeLastRestartFile = CPUThisRun;
                stopflag = 3;
            }
        }

        MPI_Bcast(&stopflag, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if(stopflag == 1 || stopflag == 2)
        {
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
            rearrange_particle_sequence(); /* fold this step's promoted grains into the gas block, so the restart carries their cells */
#endif
            flush_step_logs();
            restart(0);		/* write restart file */
            MPI_Barrier(MPI_COMM_WORLD);

            if(stopflag == 2 && ThisTask == 0)
            {
                FILE *fd;
                char contfname[DEFAULT_PATH_BUFFERSIZE_TOUSE];
                snprintf(contfname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%scont", All.OutputDir);
                if((fd = fopen(contfname, "w")))
                    fclose(fd);

                if(All.ResubmitOn)
                    execute_resubmit_command();
            }
#ifdef HYDRO_DIFFERENTIABLE
            gizmo_diff_finalize();
#endif
            return;
        }

        if(stopflag == 3)
        {
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
            rearrange_particle_sequence(); /* as above */
#endif
            flush_step_logs();
            restart(0);		/* write an occasional restart file */
            stopflag = 0;
            All.TimeLastRestartFile += report_time();
        }

        if(Flag_FullStep || All.NumCurrentTiStep % 64 == 0) {report_memory_usage(&HighMark_run, "RUN");}

    }
    flush_step_logs();
}



void set_non_standard_physics_for_current_time(void)
{
#if defined(COOLING) && !defined(CHIMES)
    /* set UV background for the current time */
    IonizeParams();
#endif

#if defined(COOL_METAL_LINES_BY_SPECIES) && !defined(CHIMES)
    /* load the metal-line cooling tables appropriate for the UV background */
    if(All.ComovingIntegrationOn) {LoadMultiSpeciesTables();}
#endif

#if defined(GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF)
    update_stellarnumber_and_timedistribofstarformation();
#endif
}



#ifdef COOLING
extern "C" void cooling_get_abandon_totals(long long *elig, long long *queued, long long *ovf);
extern "C" void cooling_get_cr_replay_totals(long long *queued, long long *ovf, double *replay_s);
static constexpr int cool_imbal_metrics = 15;

static void reduce_cooling_imbalance(void *in, void *inout, int *len, MPI_Datatype *)
{
    const auto *src = static_cast<const double (*)[3][cool_imbal_metrics]>(in);
    auto *dst = static_cast<double (*)[3][cool_imbal_metrics]>(inout);
    for(int k = 0; k < *len; ++k) {
        for(int j = 0; j < cool_imbal_metrics; ++j) {
            dst[k][0][j] = fmin(dst[k][0][j], src[k][0][j]);
            dst[k][1][j] += src[k][1][j];
            dst[k][2][j] = fmax(dst[k][2][j], src[k][2][j]);
        }
    }
}

static void print_cooling_imbalance(long long calls, double stop_poll_s, double drain_s, double stop_mpi_s)
{
    CoolingRankTotals cooling;
    cooling_get_rank_totals(&cooling);
    long long ab_elig = 0, ab_queued = 0, ab_ovf = 0;
    cooling_get_abandon_totals(&ab_elig, &ab_queued, &ab_ovf);
    long long cr_queued = 0, cr_ovf = 0;
    double cr_replay_s = 0.0;
    cooling_get_cr_replay_totals(&cr_queued, &cr_ovf, &cr_replay_s);
    const double local[cool_imbal_metrics] = {cooling.cool_act_cells_cum, cooling.cool_total_s_cum,
                                              cooling.cool_gpu_s_cum, stop_poll_s, cooling.pre_cool_s_cum,
                                              (double)ab_elig, (double)ab_queued, (double)ab_ovf,
                                              cr_replay_s, (double)cr_queued, (double)cr_ovf,
                                              drain_s, stop_mpi_s,
                                              cooling.cool_pass2_s_cum, cooling.cool_pass2_s_max_call};
    double send[3][cool_imbal_metrics], reduced[3][cool_imbal_metrics];
    for(auto &row : send) {memcpy(row, local, sizeof(local));}
    MPI_Datatype type;
    MPI_Op op;
    MPI_Type_contiguous(3 * cool_imbal_metrics, MPI_DOUBLE, &type);
    MPI_Type_commit(&type);
    MPI_Op_create(reduce_cooling_imbalance, 1, &op);
    MPI_Allreduce(send, reduced, 1, type, op, MPI_COMM_WORLD);
    MPI_Op_free(&op);
    MPI_Type_free(&type);
    if(ThisTask == 0) {
        const double ab_frac = (reduced[1][5] > 0.0) ? (reduced[1][6] / reduced[1][5]) : 0.0;
        printf("..cool_imbal (calls=%lld): act r0/mean/max=%.0f/%.1f/%.0f"
               " cool_s r0/mean/max=%.6f/%.6f/%.6f gpu_s r0/mean/max=%.6f/%.6f/%.6f"
               " poll_s r0/mean/max=%.6f/%.6f/%.6f drain_s r0/mean/max=%.6f/%.6f/%.6f"
               " stop_mpi_s r0/mean/max=%.6f/%.6f/%.6f pass2_s r0/mean/max=%.6f/%.6f/%.6f pass2_max_call=%.6f"
               " pre_cool_s r0/mean/max=%.6f/%.6f/%.6f"
               " ab_all=%.0f/%.0f(%.3e) ab_max=%.0f ab_ovf=%.0f"
               " cr_replay_s r0/mean/max=%.6f/%.6f/%.6f cr_ab=%.0f cr_max=%.0f cr_ovf=%.0f\n",
               calls, local[0], reduced[1][0] / NTask, reduced[2][0],
               local[1], reduced[1][1] / NTask, reduced[2][1],
               local[2], reduced[1][2] / NTask, reduced[2][2],
               local[3], reduced[1][3] / NTask, reduced[2][3],
               local[11], reduced[1][11] / NTask, reduced[2][11],
               local[12], reduced[1][12] / NTask, reduced[2][12],
               local[13], reduced[1][13] / NTask, reduced[2][13], reduced[2][14],
               local[4], reduced[1][4] / NTask, reduced[2][4],
               reduced[1][6], reduced[1][5], ab_frac, reduced[2][6], reduced[1][7],
               local[8], reduced[1][8] / NTask, reduced[2][8],
               reduced[1][9], reduced[2][9], reduced[1][10]);
    }
}
#endif

/* These phases are charged to CPU_COOLINGSFR outside the cooling and SF kernels. */
#if defined(COOLING) || defined(NUCLEAR_NETWORK) || defined(COOL_DISK_BETA) || \
    defined(CBE_INTEGRATOR_COLLISIONS) || defined(COOL_PLANET_HEATING)
static void poll_cooling_stop_and_charge([[maybe_unused]] bool after_cooling = false,
                                         bool defer_stop_poll_to_sf = false)
{
    static long long calls = 0;
    static double stop_poll_s = 0.0;
    static double drain_s = 0.0;
    static double stop_mpi_s = 0.0;
#ifdef COOLING
    const bool time_poll = !defer_stop_poll_to_sf;
#else
    const bool time_poll = !defer_stop_poll_to_sf && ThisTask == 0;
#endif
#ifdef OTH_P0_SCOREBOARD
    OthSplitScope oth_split_scope(OTH_COOLING, after_cooling && !defer_stop_poll_to_sf && oth_split_enabled, true);
#endif
    const double t0 = time_poll ? MPI_Wtime() : 0.0;
#ifdef COOLING
    cooling_poll_device();
#endif
    const double t1 = time_poll ? MPI_Wtime() : 0.0;
    if(defer_stop_poll_to_sf) {
        gizmo_stop_poll_local_drains();
    } else {
        gizmo_exit_bad_stop_if_requested("run:after_cooling_sfr");
#ifdef COOLING
        cooling_scoped_finish_scatter();
#endif
    }
    const double t2 = time_poll ? MPI_Wtime() : 0.0;
    OTH_SPLIT_FINISH();
    if(time_poll) {
        drain_s += t1 - t0;
        stop_mpi_s += t2 - t1;
        stop_poll_s += t2 - t0;
        if(++calls % 100 == 0) {
            if(ThisTask == 0) {
                printf("..sfr_split (rank0, cooling_polls=%lld) cooling_stop_poll_s=%.6f drain_s=%.6f stop_mpi_s=%.6f\n",
                       calls, stop_poll_s, drain_s, stop_mpi_s);
            }
#ifdef COOLING
            print_cooling_imbalance(calls, stop_poll_s, drain_s, stop_mpi_s);
#endif
        }
    }
#ifdef COOLING
    cooling_set_step_start(my_second());
#endif
    cpu_charge(CPU_COOLINGSFR, measure_time());
}
#endif

void calculate_non_standard_physics(void)
{
#if !GIZMO_DEFER_SECOND_KICK_PAST_MECHFB
    gpu_finish_second_halfstep_kick();
#endif
#ifdef PARTICLE_EXCISION
    apply_excision();
#endif


#if defined(TURB_DRIVING) && defined(TURB_DRIVING_SPECTRUMGRID)
    if(All.Time >= All.TimeNextTurbSpectrum) {powerspec_turb(All.FileNumberTurbSpectrum++); All.TimeNextTurbSpectrum += All.TimeBetTurbSpectrum;}
#endif


#ifdef SINK_PARTICLES /***** sink accretion and feedback *****/
    cpu_charge(CPU_MISC, measure_time());
#ifdef GALSF_LIMIT_FBTIMESTEPS_FROM_BELOW
    if(All.Dt_Since_LastFBCalc_Gyr >= All.Dt_Min_Between_FBCalc_Gyr)
#endif
    {
        double Max_Unspawned_MassUnits_fromSink_global = 0.0;
        bool sink_stop_polled = sink_accretion(&Max_Unspawned_MassUnits_fromSink_global);
#ifdef SINK_WIND_SPAWN
        if(!sink_stop_polled)
        {
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
            sink_check_mech_sne_spawn_ready_local();
#endif
            gizmo_stop_poll_local_drains();
            double sink_red_loc[2] = {Max_Unspawned_MassUnits_fromSink,
                                      gizmo_controlled_stop_local_reason() != NULL ? 1.0 : 0.0};
            double sink_red_glob[2] = {0.0, 0.0};
            MPI_Allreduce(sink_red_loc, sink_red_glob, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            Max_Unspawned_MassUnits_fromSink_global = sink_red_glob[0];
            if(sink_red_glob[1] > 0.0) {
                gizmo_exit_bad_stop_if_requested("run:after_sinks");
            }
            if(Max_Unspawned_MassUnits_fromSink_global <= 1) {
                sink_note_wind_spawn_checked_quiet();
                sink_stop_polled = true;
            }
        }
        if(Max_Unspawned_MassUnits_fromSink_global > 1)
        {
            gpu_finish_second_halfstep_kick();
            gizmo_exit_bad_stop_if_requested("run:before_wind_spawn");
            spawn_sink_wind_feedback();
            int wind_rearrange_changed = 1;
            rearrange_particle_sequence(0, true, false, &wind_rearrange_changed, nullptr,
                                        /*allow_untouched_fast_path=*/true);
#ifdef TRANSPORT_SUBCYCLE
            if(wind_rearrange_changed) {transport_subcycle_invalidate_kept_topology();}
#endif
            Max_Unspawned_MassUnits_fromSink=Max_Unspawned_MassUnits_fromSink_global=0.;
            sink_note_wind_spawn_checked_quiet();
            sink_stop_polled = false;
        }
#endif
        if(!sink_stop_polled) {
            gizmo_exit_bad_stop_if_requested("run:after_sinks");
        }
        cpu_charge(CPU_SINKS, measure_time());
    }
#endif


#if (defined(SINK_PARTICLES) || defined(GALSF_SUBGRID_WINDS)) && defined(FOF)
    if(All.Time >= All.TimeNextOnTheFlyFoF) {ghost_pool_note_parked_mutation(1, 1); gizmo_full_drift_to(All.Ti_Current); fof_fof(-1); /* this will find new sink seed halos and/or assign host halo masses for the variable wind model */
        if(All.ComovingIntegrationOn) {All.TimeNextOnTheFlyFoF *= All.TimeBetOnTheFlyFoF;} else {All.TimeNextOnTheFlyFoF += All.TimeBetOnTheFlyFoF;}}
#endif
#ifdef SUBFIND_HBT
    hbt_run_cadence();
#endif
#if defined(SINK_PARTICLES) || defined(PARTICLE_EXCISION) || defined(FOF) || defined(SUBFIND_HBT)
    // Slot-changing source modules can invalidate the publication. Rebuild it
    // from the current bin membership before RT, transport and cooling borrow it.
    StepActiveDeviceView active;
    if(!step_borrow_active_device(active) && gizmo_particle_storage_device_reads_in_place()
       && !gizmo_gpu_is_host_backend() && !step_publish_active()
       && !gizmo_gpu_memory_is_host_coherent()) {
        gizmo_request_controlled_stop(7726, "run: active publication could not be repaired after source operations",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
#endif
#ifdef RADTRANSFER
    /* Under TRANSPORT_SUBCYCLE, standalone RT chemistry (when not subcycled with cooling)
       runs here before the subcycle topology build, while rt_source_injection() runs after
       the subcycle loop and all current-step cooling/chemistry below so newly injected
       photons are transported by the next sync's sub-steps rather than one step early.
       Non-subcycle builds: unchanged. */
#if !defined(TRANSPORT_SUBCYCLE) || defined(GALSF_RESOLVEDISM_PHOTOION_PER_DIRECTION) \
    || (defined(RT_CHEM_PHOTOION) && (!defined(COOLING) || (defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0))) \
        && !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)))
    cpu_charge(CPU_MISC, measure_time());
#if defined(RT_SOURCE_INJECTION) && !defined(TRANSPORT_SUBCYCLE)
    {
        int flag; flag=1;
#if !defined(RT_INJECT_PHOTONS_DISCRETELY)
        flag = Flag_FullStep; /* for continous injection, requires all sources and gas be active synchronously or else 2x-counts */
#endif
#if !defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)
        if(flag) {rt_source_injection();} /* source injection into neighbor gas particles (only on full timesteps, if using non-discrete scheme) */
#endif
    }
#endif
#if defined(RT_CHEM_PHOTOION) && (!defined(COOLING) || (defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0)))
#if !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING))
    rt_update_chemistry(); /* the ionization states, when no cooling chemistry evolves them (none, or grackle's tables). with subcycled cooling it runs in the sub-steps instead, below */
#ifdef OUTPUT_ADDITIONAL_RUNINFO
    if(Flag_FullStep) {rt_write_chemistry_stats();}
#endif
#endif
#endif
    gizmo_exit_bad_stop_if_requested("run:after_rt_nonflux"); cpu_charge(CPU_RTNONFLUXOPS, measure_time());
#else
    /* No RT nonflux physics compiled in here: preserve local async drains without an empty
     * collective barrier; transport_subcycle_prepare_topology() drains any prior local stop
     * collectively (kept-path flags vote or miss-path prepare_topology poll). */
#if GIZMO_DEFER_SECOND_KICK_PAST_MECHFB && defined(TRANSPORT_SUBCYCLE)
    gizmo_stop_poll_local_drains_keep_second_kick();
#else
    gizmo_stop_poll_local_drains();
#endif
#endif
#endif // RADTRANSFER block
#ifdef GALSF_RESOLVEDISM_PHOTOION_PER_DIRECTION
    ghost_pool_note_parked_mutation(0, 1);
    photoionization_per_direction(); cpu_charge(CPU_PHOTOION_PER_DIRECTION, measure_time()); /* marks the cells ionised by single stars until the next step */
#endif

#ifdef TRANSPORT_SUBCYCLE
    /* Keep a deferred second kick overlapping stream-ordered GPU kept-topology setup in
     * transport_subcycle_prepare_topology() (host fallback paths drain explicitly; collective
     * stop polls at prepare_topology / level-allreduce / setup_poll run full drains). */
#if GIZMO_DEFER_SECOND_KICK_PAST_MECHFB
    gizmo_stop_poll_local_drains_keep_second_kick();
#else
    gizmo_stop_poll_local_drains();
#endif
    /* Build the topology the subcycle consumes (active list + gas ghost pool +
       shared symmetric CSR) — AFTER sink accretion / wind spawning / rearrange
       and the RT block above, so nothing mutates the particle array or the
       ghost lifecycle between this build and the end of the loop. */
    transport_subcycle_prepare_topology();
    transport_subcycle_setup_poll("run:transport_subcycle_setup");
    cpu_charge(CPU_TRANSPORT_SYNC, measure_time());
    for(int transport_sub = 0; transport_sub < All.Transport_Subcycle_N; transport_sub += transport_subcycle_round_step()) {
    /* --- recompute transport fluxes every sub-step and apply kick --- */
    transport_subcycle_exchange_fluxes(transport_sub);
    transport_subcycle_kick(transport_sub);
#endif

#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
    /* do_the_cooling_for_particle preserves each cell's code-units DtInternalEnergy across sub-steps
       in a local register, avoiding per-substep host save/restore sweeps over ActiveParticleList.
       Both rt_update_chemistry() and cooling_parent_routine() are local and skip on a pending
       local stop, so poll_cooling_stop_and_charge(true) drains kick + cooling stops together and
       allows transport-kick rank skew to overlap local cooling. */
    {
#if defined(RT_CHEM_PHOTOION) && defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0)
        rt_update_chemistry(); /* grackle's tables do not evolve the ionization states: advance them with each sub-step's radiation, over that sub-step, before grackle cools with them */
#endif
        cooling_parent_routine();
    }
    /* Keep adjacent to cooling_parent_routine(): async cool_sc_scatter overlaps run:after_cooling_sfr
     * and drains inside poll_cooling_stop_and_charge() before any subsequent P[]/CellP[] consumer. */
    poll_cooling_stop_and_charge(true);
#endif

#ifdef TRANSPORT_SUBCYCLE
    } /* end transport subcycle loop */
    transport_subcycle_finish_topology();
    cpu_charge(CPU_TRANSPORT_TOPO, measure_time());
#if !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING))
#if defined(COOLING) && !defined(NUCLEAR_NETWORK)
    /* Cooling immediately follows with no intervening MPI collective and skips cleanly on any
     * local stop; deferring the collective poll to cooling/SF lets transport-subcycle rank skew
     * overlap local cooling while preserving local async drains. */
    gizmo_stop_poll_local_drains();
    cpu_charge(CPU_TRANSPORT_SYNC, measure_time());
#else
    gizmo_exit_bad_stop_if_requested("run:transport_subcycle_after_loop");
    cpu_charge(CPU_TRANSPORT_SYNC, measure_time());
#endif
#endif
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
    /* Zero DtInternalEnergy on GPU (when unsplit) and release cached per-step cooling active map. */
    static long long cooling_finish_calls = 0;
    static double cooling_finish_s = 0.0;
    const double finish_t0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
    cooling_subcycle_finish();
    cooling_poll_device();
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
    gizmo_exit_bad_stop_if_requested("run:after_cooling_subcycle_finish");
    if(ThisTask == 0) {
        cooling_finish_s += MPI_Wtime() - finish_t0;
        if(++cooling_finish_calls % 100 == 0) {
            printf("..sfr_split (rank0, cooling_finish_calls=%lld) cooling_finish_s=%.6f\n",
                   cooling_finish_calls, cooling_finish_s);
        }
    }
#endif
#if defined(RT_CHEM_PHOTOION) && defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0) && defined(TRANSPORT_SUBCYCLE_COOLING) && defined(OUTPUT_ADDITIONAL_RUNINFO)
    if(Flag_FullStep) {rt_write_chemistry_stats();} /* after the sub-steps that advanced the ionization states */
#endif
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
    cpu_charge(CPU_COOLINGSFR, measure_time());
#endif
#endif

#ifdef NUCLEAR_NETWORK
    nuclear_parent_routine(); // nuclear burning (operator-split, before cooling; fixup is done inside on compact arrays) //
    poll_cooling_stop_and_charge();
#endif

#if defined(COOLING) && !defined(TRANSPORT_SUBCYCLE_COOLING)
    cooling_parent_routine(); // top-level cooling and chemistry subroutine //
#ifdef TRANSPORT_SUBCYCLE
    /* Overlap deferred transport-subcycle wakeup MPI_Waitall with in-flight GPU cooling.
     * Note: cool_sc_scatter rewrites whole P[]/CellP[] records incl. P[].wakeup; safe because
     * gpu_domain_apply_home_wakeups is ordered after it on the default stream and the host
     * path's wait_host_ready(FG_TIMEBIN) covers its FG_COLD_ALL write event. */
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
#endif
    /* Keep adjacent to cooling_parent_routine(): async cool_sc_scatter drains inside this poll.
     * When star_formation_parent_routine() follows with no intervening MPI phase other than
     * rt_source_injection() (which polls any deferred cooling stop in its mandatory flags Allreduce
     * or returns immediately on globally zero active non-gas so SF polls it), defer the collective
     * stop vote out of cooling. */
#if defined(GALSF) \
    && !defined(COOL_DISK_BETA) && !defined(CBE_INTEGRATOR_COLLISIONS) && !defined(COOL_PLANET_HEATING) \
    && !(defined(TRANSPORT_SUBCYCLE) && defined(RADTRANSFER) && defined(RT_SOURCE_INJECTION) && defined(CBE_INTEGRATOR_RAD_OWN_MESH) && !defined(CBE_INTEGRATOR_ON_GAS_MESH)) \
    && !(defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)) \
    && !defined(OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS)
    poll_cooling_stop_and_charge(true, /*defer_stop_poll_to_sf=*/true);
#else
    poll_cooling_stop_and_charge(true); // finish time calc for SFR+cooling
#endif
#endif
#ifdef COOL_DISK_BETA
    gpu_finish_second_halfstep_kick();
    disk_betacool_parent_routine(); // simple beta-cooling for disk problems (mutually exclusive with COOLING) //
    poll_cooling_stop_and_charge(true);
#endif
#ifdef CBE_INTEGRATOR_COLLISIONS
    gpu_finish_second_halfstep_kick();
    cbe_collision_parent_routine(); // operator-split intra-cell CBE collision operators (relax basis DF toward local Maxwellian, etc.) //
    poll_cooling_stop_and_charge();
#endif
#ifdef COOL_PLANET_HEATING
    gpu_finish_second_halfstep_kick();
    planet_heating_parent_routine(); // radiogenic decay + accretional background heating for solid bodies //
    poll_cooling_stop_and_charge();
#endif

#if defined(TRANSPORT_SUBCYCLE) && defined(RADTRANSFER) && defined(RT_SOURCE_INJECTION) && !defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)
    /* The sub-steps and current-step cooling/chemistry above have finished advancing the step that ends now:
       inject the sources' photons for the coming step here (after ghost_exchange_cleanup() and every
       current-step radiation consumer, and before star formation) so they are transported by the next sync's
       sub-steps, as the half-kick scheme does without subcycling. */
    cpu_charge(CPU_MISC, measure_time());
    {
        int flag = 1;
#if !defined(RT_INJECT_PHOTONS_DISCRETELY)
        flag = Flag_FullStep;
#endif
#if defined(COOLING) && !defined(TRANSPORT_SUBCYCLE_COOLING) && defined(GALSF) \
    && !defined(COOL_DISK_BETA) && !defined(CBE_INTEGRATOR_COLLISIONS) && !defined(COOL_PLANET_HEATING) \
    && !(defined(CBE_INTEGRATOR_RAD_OWN_MESH) && !defined(CBE_INTEGRATOR_ON_GAS_MESH)) \
    && !(defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)) \
    && !defined(OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS)
        if(flag) {rt_source_injection(/*poll_deferred_stop=*/true);}
#else
        if(flag) {rt_source_injection();}
#endif
    }
#if defined(GALSF) && !(defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)) && !defined(OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS)
    gizmo_stop_poll_local_drains();
    cpu_charge(CPU_RTNONFLUXOPS, measure_time());
#else
    gizmo_exit_bad_stop_if_requested("run:after_rt_source_injection"); cpu_charge(CPU_RTNONFLUXOPS, measure_time());
#endif
#endif


#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
#ifdef TRANSPORT_SUBCYCLE
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
#endif
    grain_promotion_parent_routine();
#endif
#ifdef GALSF /* star/sink particle formation */
#ifdef TRANSPORT_SUBCYCLE
    /* Drain deferred transport-subcycle async wakeup writeback after cooling/RT injection
     * (which never read CellP[].Wakeup/WakeupDirty) and before SF/rearrange mutate slots. */
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
#endif
    LEDGER_STEP("pre_star_formation");
    star_formation_parent_routine(); // keep particle conversions last; its count vote also checks for a stop and charges CPU_COOLINGSFR //
    LEDGER_STEP("post_star_formation");
#endif

#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    if(!step_reset_sink_gas_search_device()) {
        step_materialize_active();
        for (int i : ActiveParticleList){if(P[i].Type == 5 && P[i].do_gas_search_this_timestep){P[i].dt_since_last_gas_search = 0;}}
    }
#endif
    /* Fail-closed backstop: no path may leave calculate_non_standard_physics() with an unchecked second kick
     * or an undrained async transport wakeup writeback. */
#ifdef TRANSPORT_SUBCYCLE
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
#endif
    gpu_finish_second_halfstep_kick();
}



void compute_statistics(void)
{
#ifdef OUTPUT_ENERGY_STEP_TRACE
    energy_step_trace(); /* work and one reduction only at full syncs */
#endif
    if((All.Time - All.TimeLastStatistics) >= All.TimeBetStatistics)
    {
        /* Lazy-drift global-read sync: energy_statistics sums predicted state
         * (VelPred, InternalEnergyPred, Density) over ALL gas particles. Under
         * lazy drift, particles not recently touched as neighbors still carry
         * their previous-Ti_current predicted state — the global reduction
         * would mix particles at different times. Drift everyone to the
         * current sync time so the reduction is consistent. Under eager mode
         * the call is a fast no-op (g_last_full_drift_Ti cache hit). Gated
         * on TimeBetStatistics so this doesn't fire every step. */
        gizmo_full_drift_to(All.Ti_Current);
        energy_statistics();	/* compute and output energy statistics */
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
        eos_limits_emit(0);
#endif
#if defined(CBE_INTEGRATOR) && (defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(CBE_INTEGRATOR_OUTPUT_MOREINFO))
        /*  emit per-output-interval CBE diagnostic line and
         * reset the per-rank accumulators. Co-located with energy_statistics
         * cadence so the cbe_diagnostics.txt line number matches energy.txt. */
        cbe_step_diagnostics_emit();
        cbe_step_diagnostics_reset();
#endif
        All.TimeLastStatistics += All.TimeBetStatistics;
    }
}



void execute_resubmit_command(void)
{
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s", All.ResubmitCommand);
    system(buf);
}



/*! This function finds the next synchronization point of the system
 * (i.e. the earliest point of time any of the particles needs a force
 * computation), and drifts the system to this point of time.  If the
 * system drifts over the desired time of a snapshot file, the
 * function will drift to this moment, generate an output, and then
 * resume the drift.
 */
void find_next_sync_point_and_drift(integertime ti_next_kick_global)
{
  int n, i, prev;
  int highest_active_bin = 0, highest_occupied_bin = 0;
  int lowest_occupied_bin = TIMEBINS;
  const double timeold = All.Time;

  All.NumCurrentTiStep++;

#ifdef HERMITE_INTEGRATION
  /* The extra gravity pass lies between timestep commit and this drift. */
  const integertime local_next_kick = step_local_next_kick();
  MPI_Allreduce(&local_next_kick, &ti_next_kick_global, 1, MPI_TYPE_TIME, MPI_MIN, MPI_COMM_WORLD);
#endif

  while(ti_next_kick_global >= All.Ti_nextoutput && All.Ti_nextoutput >= 0)
    {
        gpu_top_bounds_drain_async();
        gpu_finish_first_halfstep_kick(false);
        All.Ti_Current = All.Ti_nextoutput;

        if(All.ComovingIntegrationOn) {All.Time = All.TimeBegin * exp(All.Ti_Current * All.Timebase_interval);}
            else {All.Time = All.TimeBegin + All.Ti_Current * All.Timebase_interval;}

        set_cosmo_factors_for_current_time();

        move_particles(All.Ti_nextoutput);
        gizmo_exit_bad_stop_if_requested("run:after_drift"); cpu_charge(CPU_DRIFT, measure_time());

        /* Potential is computed by the unified gravity tree walk
         * (gravtree.cc with EVALPOTENTIAL).  COMPUTE_POTENTIAL_ENERGY and
         * OUTPUT_POTENTIAL now imply EVALPOTENTIAL via precompiler_logic.h, so
         * P[i].Potential is current after the most recent gravity walk and
         * stays drifted continuously under ADAPTIVE_TREEFORCE_UPDATE.  The
         * legacy compute_potential() (gravity/potential.cc) and
         * OUTPUT_RECOMPUTE_POTENTIAL flag are retired. */
        gizmo_full_drift_to(All.Ti_Current); /* lazy-drift sync: snapshot writes all-particle predicted state */
        flush_step_logs();
        savepositions(All.SnapshotFileCount++);	/* write snapshot file */
        All.Ti_nextoutput = find_next_outputtime(All.Ti_nextoutput + 1);
    }


  All.Previous_Ti_Current = All.Ti_Current;
  All.Ti_Current = ti_next_kick_global;
  let_fold_deferred_patch_kicks(All.Ti_Current);

  if(All.ComovingIntegrationOn) {All.Time = All.TimeBegin * exp(All.Ti_Current * All.Timebase_interval);}
    else {All.Time = All.TimeBegin + All.Ti_Current * All.Timebase_interval;}

  set_cosmo_factors_for_current_time();
  /* Every GPU dispatch refreshes All lazily via GIZMO_GPU_ENSURE_ALL_FRESH(), and
   * All.TimeStep / NumForcesSinceLastTreeBuild / HighestActiveTimeBin are updated
   * immediately below, so an eager gizmo_gpu_sync_all() here would only add fences. */
#ifdef BOX_SHEARING
    calc_shearing_box_pos_offset();
#endif

#ifdef GR_TABULATED_COSMOLOGY_G
  All.G = All.Gini * dGfak(All.Time);
#endif

  All.TimeStep = All.Time - timeold;

  /* mark the bins that will be active */
  TimeBinActive[0] = 1;
  NumForceUpdate = TimeBinCount[0];
  if(TimeBinCount[0]) {lowest_occupied_bin = 0;}
  for(n = 1; n < TIMEBINS; n++)
    {
      const integertime dt_bin = GET_INTEGERTIME_FROM_TIMEBIN(n);
      if(TimeBinCount[n])
        {
          highest_occupied_bin = n;
          if(lowest_occupied_bin == TIMEBINS) {lowest_occupied_bin = n;}
        }
      if((ti_next_kick_global % dt_bin) == 0)
	{
	  TimeBinActive[n] = 1;
	  NumForceUpdate += TimeBinCount[n];
	  if(TimeBinCount[n])
	    highest_active_bin = n;
	}
      else
	TimeBinActive[n] = 0;
    }

  /* Snapshot the count the coming step will actually integrate, before star formation,
   * sink swallows or merges can add to the live counter. Routing decisions that run
   * before make_list_of_active_particles rebuilds the list read this, not NumForceUpdate. */
  NumForceUpdateAtSyncPoint = NumForceUpdate;

  StepControlReduction bins{NumForceUpdate,
                            {highest_active_bin, highest_occupied_bin, -lowest_occupied_bin}, 0};
  reduce_sync_point_bins(bins);
  GlobNumForceUpdate = bins.sum;
  All.NumForcesSinceLastTreeBuild += GlobNumForceUpdate;
  All.HighestActiveTimeBin = bins.max[0];
  All.HighestOccupiedTimeBin = bins.max[1];
  LowestOccupiedTimeBinGlobal = -bins.max[2];

  if(GlobNumForceUpdate == All.TotNumPart)
    {
      Flag_FullStep = 1;
      if(All.HighestActiveTimeBin != All.HighestOccupiedTimeBin)
	{
	  if(ThisTask == 0) {printf("Something is wrong with the time bins (HighestActiveTimeBin=%d != HighestOccupiedTimeBin=%d)\n", All.HighestActiveTimeBin, All.HighestOccupiedTimeBin); fflush(stdout);}
	  endrun(90001001);
	  gizmo_exit_bad_stop_if_requested("run:timebins_inconsistent");  /* symmetric (post-Allreduce bins): all ranks poll together */
	}
    }
  else
    Flag_FullStep = 0;




  /* move the new set of active/synchronized particles. Note: We do not yet call make_list_of_active_particles(), since we
   * may still need to old list in the dynamic tree update */
  /* drift_particle modifies KernelRadius — batch-mark h-dirty for SIDX. */
  if(step_drift_candidates(All.Ti_Current)) {return;}
  gpu_top_bounds_drain_async();
  step_sync_legacy_timebin_links();
  std::vector<int> _drift_marked;
  /* Collect the active particles first, then drift them.  drift_particle reads and
   * writes only its own particle's entries, so the two passes do exactly what the
   * single interleaved loop did, in the same order, and the drift is then free to
   * run in parallel.  The collection stays a walk over the occupied bins and their
   * active lists, which is what a step with a handful of active particles needs --
   * it must not become a sweep over every particle on the rank. */
  for(n = 0, prev = -1; n < TIMEBINS; n++)
    {if(TimeBinActive[n]) {for(i = FirstInTimeBin[n]; i >= 0; i = NextInTimeBin[i]) {_drift_marked.push_back(i);}}}
  const int n_drift = (int)_drift_marked.size();
  drift_particles_batch(_drift_marked.data(), n_drift, All.Ti_Current);
  if(!_drift_marked.empty()) {
      gizmo_mark_kernel_radius_dirty_indices(_drift_marked.data(), (int)_drift_marked.size());
  }

}


void make_list_of_active_particles(bool prefer_host)
{
    if(!prefer_host && step_publish_active()) {return;}
    step_sync_legacy_timebin_links();
    step_invalidate_active();
    ActiveParticleList.clear();
    static std::vector<int> s_cand;
    static std::vector<unsigned char> s_keep;
    long long n_cand_est = 0;
    for(int n = 0; n < TIMEBINS; n++) {
        if(TimeBinActive[n]) {n_cand_est += TimeBinCount[n];}
    }
    const bool coherent_small = gizmo_gpu_memory_is_host_coherent() && n_cand_est < 32768;
    if(!prefer_host && gpu_domain_takes(n_cand_est) && !coherent_small)
    {
        bool ok = true;
        try {
            if(s_cand.capacity() < (size_t)n_cand_est) {s_cand.reserve((size_t)n_cand_est);}
            s_cand.clear();
            for(int n = 0; n < TIMEBINS; n++)
            {
                if(TimeBinActive[n])
                {
                    for(int i = FirstInTimeBin[n]; i >= 0; i = NextInTimeBin[i]) {s_cand.push_back(i);}
                }
            }
            s_keep.resize(s_cand.size());
        } catch(const std::bad_alloc &) {
            ok = false;
        }
        if(ok && gpu_domain_filter_positive_mass(s_cand.data(), (int) s_cand.size(), s_keep.data()))
        {
            ActiveParticleList.reserve(s_cand.size());
            for(size_t k = 0; k < s_cand.size(); k++)
            {
                if(s_keep[k]) {ActiveParticleList.push_back(s_cand[k]);}
            }
            return;
        }
    }
    for(int n = 0; n < TIMEBINS; n++)
    {
        if(TimeBinActive[n])
        {
            for(int i = FirstInTimeBin[n]; i >= 0; i = NextInTimeBin[i])
            {
                if(P[i].Mass > 0) {ActiveParticleList.push_back(i);}
            }
        }
    }
}





/*! this function returns the next output time that is equal or larger to
 *  ti_curr
 */
integertime find_next_outputtime(integertime ti_curr)
{
  long long i, iter = 0;
  integertime ti, ti_next;
  double next, time;

  DumpFlag = 1;
  ti_next = -1;


  if(All.OutputListOn)
    {
      for(i = 0; i < All.OutputListLength; i++)
	{
	  time = All.OutputListTimes[i];

	  if(time >= All.TimeBegin && time <= All.TimeMax)
	    {
	      if(All.ComovingIntegrationOn) {ti = (integertime) (log(time / All.TimeBegin) / All.Timebase_interval);}
          else {ti = (integertime) ((time - All.TimeBegin) / All.Timebase_interval);}

	      if(ti >= ti_curr)
		{
		  if(ti_next == -1)
		    {
		      ti_next = ti;
		      DumpFlag = All.OutputListFlag[i];
		      if(i > All.SnapshotFileCount) {All.SnapshotFileCount = i;}
		    }

		  if(ti_next > ti)
		    {
		      ti_next = ti;
		      DumpFlag = All.OutputListFlag[i];
		      if(i > All.SnapshotFileCount) {All.SnapshotFileCount = i;}
		    }
		}
	    }
	}
    }
  else
    {
      if(All.ComovingIntegrationOn)
	{
	  if(All.TimeBetSnapshot <= 1.0)
	    {
	      printf("TimeBetSnapshot > 1.0 required for your simulation.\n");
	      endrun(13123);
	    }
	}
      else
	{
	  if(All.TimeBetSnapshot <= 0.0)
	    {
	      printf("TimeBetSnapshot > 0.0 required for your simulation.\n");
	      endrun(13123);
	    }
	}
      time = All.TimeOfFirstSnapshot;

      iter = 0;

      while(time < All.TimeBegin)
	{
	  if(All.ComovingIntegrationOn)
	    time *= All.TimeBetSnapshot;
	  else
	    time += All.TimeBetSnapshot;

	  iter++;

	  if(iter > 10000000000)
	    {
          printf("Can't determine next output time. iter=%lld time=%g All.TimeBegin=%g All.TimeBetSnapshot=%g All.TimeOfFirstSnapshot=%g \n",iter,time,All.TimeBegin,All.TimeBetSnapshot,All.TimeOfFirstSnapshot);
	      endrun(110);
	    }
	}
      while(time <= All.TimeMax)
	{
	  if(All.ComovingIntegrationOn) {ti = (integertime) (log(time / All.TimeBegin) / All.Timebase_interval);}
        else {ti = (integertime) ((time - All.TimeBegin) / All.Timebase_interval);}

	  if(ti >= ti_curr)
	    {
	      ti_next = ti;
	      break;
	    }

	  if(All.ComovingIntegrationOn)
	    time *= All.TimeBetSnapshot;
	  else
	    time += All.TimeBetSnapshot;

	  iter++;

	  if(iter > 10000000000)
	    {
          printf("Can't determine next output time. iter=%lld time=%g All.TimeBegin=%g All.TimeMax=%g All.TimeBetSnapshot=%g All.TimeOfFirstSnapshot=%g All.Timebase_interval=%g \n",iter,time,All.TimeBegin,All.TimeMax,All.TimeBetSnapshot,All.TimeOfFirstSnapshot,All.Timebase_interval);
	      endrun(111);
	    }
	}
    }


  if(ti_next == -1)
    {
      ti_next = 2 * TIMEBASE;	/* this will prevent any further output */
      if(ThisTask == 0) {printf("\nThere is no valid time for a further snapshot file.\n");}
    }
  else
    {
      if(All.ComovingIntegrationOn) {next = All.TimeBegin * exp(ti_next * All.Timebase_interval);}
      else {next = All.TimeBegin + ti_next * All.Timebase_interval;}

      if(ThisTask == 0) {printf("\nSetting next time for snapshot file to Time_next= %.16g  (DumpFlag=%d)\n", next, DumpFlag);}

    }

  return ti_next;
}




/*! This routine writes for every synchronisation point in the timeline information to two log-files:
 * In FdInfo, we just list the timesteps that have been done, while in
 * FdTimebins we inform about the distribution of particles over the timebins, and which timebins are active on this step.
 * code is stored.
 */
void output_log_messages(void)
{
  const auto local = read_timebin_log_histogram();
  TimebinLogHistogram global{};
  MPI_Allreduce(local.data(), global.data(), 2 * TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  write_timebin_log(global);
}

namespace {
void write_timebin_log(const TimebinLogHistogram &histogram)
{
  double z;
  int i, j;
  long long tot, tot_gas;
  long long tot_count[TIMEBINS];
  long long tot_count_gas[TIMEBINS];
  long long tot_cumulative[TIMEBINS];
  double weight, corr_weight;   /* 2^(bins below the highest occupied): beyond an int after 31 bins */
  double sum, avg_CPU_TimeBin[TIMEBINS], frac_CPU_TimeBin[TIMEBINS];

  std::copy_n(histogram.data(), TIMEBINS, tot_count);
  std::copy_n(histogram.data() + TIMEBINS, TIMEBINS, tot_count_gas);

#if defined(IO_SUPPRESS_TIMEBIN_STDOUT)
    if((ThisTask == 0) && (All.HighestActiveTimeBin>=(TIMEBINS-IO_SUPPRESS_TIMEBIN_STDOUT)))
#else
    if(ThisTask == 0)
#endif
    {
        if(All.ComovingIntegrationOn)
        {
            z = 1.0 / (All.Time) - 1;
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdInfo, "Sync-Point %lld, Time: %.16g, Redshift: %g, Nf = %d%09d, Systemstep: %g, Dloga: %g\n",
                    (long long) All.NumCurrentTiStep, All.Time, z, (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), All.TimeStep, log(All.Time) - log(All.Time - All.TimeStep));
            fflush(FdInfo);
            fprintf(FdTimebin, "Sync-Point %lld, Time: %.16g, Redshift: %g, Systemstep: %g, Dloga: %g\n", (long long) All.NumCurrentTiStep, All.Time, z, All.TimeStep, log(All.Time) - log(All.Time - All.TimeStep));
#endif
            printf("\nSync-Point %lld, Time: %.16g, Redshift: %g, Systemstep: %g, Dloga: %g\n", (long long) All.NumCurrentTiStep, All.Time, z, All.TimeStep, log(All.Time) - log(All.Time - All.TimeStep));
        }
        else
        {
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdInfo, "Sync-Point %lld, Time: %.16g, Nf = %d%09d, Systemstep: %g\n", (long long) All.NumCurrentTiStep,
                    All.Time, (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), All.TimeStep);
            fflush(FdInfo);
            fprintf(FdTimebin, "Sync-Point %lld, Time: %.16g, Systemstep: %g\n", (long long) All.NumCurrentTiStep, All.Time, All.TimeStep);
#endif
            printf("\nSync-Point %lld, Time: %.16g, Systemstep: %g\n", (long long) All.NumCurrentTiStep, All.Time, All.TimeStep);
        }

        for(i = 1, tot_cumulative[0] = tot_count[0]; i < TIMEBINS; i++) {tot_cumulative[i] = tot_count[i] + tot_cumulative[i - 1];}


      for(i = 0; i < TIMEBINS; i++)
	{
	  for(j = 0, sum = 0; j < All.CPU_TimeBinCountMeasurements[i]; j++) {sum += All.CPU_TimeBinMeasurements[i][j];}
	  if(All.CPU_TimeBinCountMeasurements[i]) {avg_CPU_TimeBin[i] = sum / All.CPU_TimeBinCountMeasurements[i];} else {avg_CPU_TimeBin[i] = 0;}
	}

      /* Each bin's share of the CPU time, weighting its average cost by how often it is active relative to the
         highest occupied bin.  Every occupied bin is weighted, including those below an empty one. */
      for(i = 0; i < TIMEBINS; i++) {frac_CPU_TimeBin[i] = 0;}
      for(i = All.HighestOccupiedTimeBin, weight = 1, sum = 0; i >= 0; i--, weight *= 2)
	{
	  if(tot_count[i] <= 0) {continue;}
	  corr_weight = (weight > 1) ? weight / 2 : weight;
	  frac_CPU_TimeBin[i] = corr_weight * avg_CPU_TimeBin[i];
	  sum += frac_CPU_TimeBin[i];
	}

      for(i = All.HighestOccupiedTimeBin; i >= 0; i--) {if(sum) {frac_CPU_TimeBin[i] /= sum;}}


        printf("Occupied timebins: non-cells     cells       dt                 cumulative A D    avg-time  cpu-frac\n");
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        fprintf(FdTimebin,"Occupied timebins: non-cells     cells       dt                 cumulative A D    avg-time  cpu-frac\n");
#endif
        for(i = TIMEBINS - 1, tot = tot_gas = 0; i >= 0; i--)
            if(tot_count_gas[i] > 0 || tot_count[i] > 0)
            {
                printf(" %c  bin=%2d      %10llu  %10llu   %16.12f       %10llu %c %c  %10.2f    %5.1f%%\n", TimeBinActive[i] ? 'X' : ' ', i, tot_count[i] - tot_count_gas[i], tot_count_gas[i],
                       GET_INTEGERTIME_FROM_TIMEBIN(i) * All.Timebase_interval, tot_cumulative[i], (i == All.HighestActiveTimeBin) ? '<' : ' ',
                       (tot_cumulative[i] > All.DomainBuild_ActiveFraction * All.TotNumPart) ? '*' : ' ', avg_CPU_TimeBin[i], 100.0 * frac_CPU_TimeBin[i]);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
                fprintf(FdTimebin," %c  bin=%2d      %10llu  %10llu   %16.12f       %10llu %c %c  %10.2f    %5.1f%%\n", TimeBinActive[i] ? 'X' : ' ', i, tot_count[i] - tot_count_gas[i], tot_count_gas[i],
                        GET_INTEGERTIME_FROM_TIMEBIN(i) * All.Timebase_interval, tot_cumulative[i], (i == All.HighestActiveTimeBin) ? '<' : ' ',
                        (tot_cumulative[i] > All.DomainBuild_ActiveFraction * All.TotNumPart) ? '*' : ' ', avg_CPU_TimeBin[i], 100.0 * frac_CPU_TimeBin[i]);
#endif
                if(TimeBinActive[i])
                {
                    tot += tot_count[i];
                    tot_gas += tot_count_gas[i];
                }
            }
        printf("               ------------------------\n");
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        fprintf(FdTimebin, "               ------------------------\n");
#endif
#ifdef PMGRID
        if(All.PM_Ti_endstep == All.Ti_Current)
        {
            printf("PM-Step. Total: %10llu  %10llu    Sum: %10llu\n\n", tot - tot_gas, tot_gas, tot);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdTimebin, "PM-Step. Total: %10llu  %10llu    Sum: %10llu\n", tot - tot_gas, tot_gas, tot);
#endif
        }
        else
#endif
        {
            printf("Total active:   %10llu  %10llu    Sum: %10llu\n\n", tot - tot_gas, tot_gas, tot);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdTimebin, "Total active:   %10llu  %10llu    Sum: %10llu\n", tot - tot_gas, tot_gas, tot);
#endif
        }
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        fprintf(FdTimebin, "\n");
        fflush(FdTimebin);
#endif
    }

  output_extra_log_messages();
}
} // namespace



/* Force-print flag for cpu.txt: set by the run.cc step loop when domain
 * decomposition (any variant) just ran in the previous step iteration.
 * write_cpu_log consumes it (read-and-clear) so the cpu.txt summary fires
 * on those steps in addition to global timesteps. Single-int state, so the
 * out-of-band signaling avoids threading another argument through the call.
 * No effect when OUTPUT_ADDITIONAL_RUNINFO is set (cpu.txt always fires). */
static int g_cpu_log_force_print = 0;
extern "C" void gizmo_cpu_log_request_force_print(void) { g_cpu_log_force_print = 1; }
extern "C" int  gizmo_cpu_log_consume_force_print(void) { int v = g_cpu_log_force_print; g_cpu_log_force_print = 0; return v; }

#if defined(OUTPUT_TIMING_BREAKDOWN) || defined(OTH_P0_SCOREBOARD)
/* Rank 0: per-task means of the breakdown of each bucket since this run started (gpu, wait, omp, launches,
 * fences, and the bucket's wall time as the last field).  Not in the restart files, unlike All.CPU_Sum. */
static double tb_sum[CPU_PARTS][TIMING_BREAKDOWN_FIELDS + 1];
#ifdef OTH_P0_SCOREBOARD
static double oth_max_wall[CPU_PARTS];
#endif
#endif

void write_cpu_log(void)
{
  double max_CPU_Step[CPU_PARTS], avg_CPU_Step[CPU_PARTS], t0, t1, tsum; int i; t0=0; t1=0; tsum=0;
  cpu_charge(CPU_MISC, measure_time());
#ifdef OTH_P0_SCOREBOARD
  timing_breakdown_set_mpi_suppress(1);
#endif
#if defined(OUTPUT_TIMING_BREAKDOWN) || defined(OTH_P0_SCOREBOARD)
  static double tb_step_avg[CPU_PARTS][TIMING_BREAKDOWN_FIELDS];
  {
    double tb_step_local[CPU_PARTS][TIMING_BREAKDOWN_FIELDS];
    timing_breakdown_end_step(&tb_step_local[0][0]);
    MPI_Reduce(tb_step_local, tb_step_avg, CPU_PARTS * TIMING_BREAKDOWN_FIELDS, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  }
#endif

  for(i = 1, CPU_Step[0] = 0; i < CPU_PARTS; i++) {CPU_Step[0] += CPU_Step[i];}


  /* Ledger closure check. CPU_Step[0] is the SUM of the buckets, so it can never
   * reveal a gap on its own: compare it against the true elapsed wall since the
   * previous call. Any positive difference is wall time charged to no bucket --
   * the failure mode that follows from advancing the timing chain without
   * charging the interval it skipped. Reduced across ALL ranks, because the leak
   * need not be on rank 0. One my_second() and one double per log call. */
  {
    static double wall_prev = -1.0;
    const double wall_now = my_second();
    if(wall_prev > 0.0)
      {
        struct {double v; int r;} loss_loc, loss_max;
        const double elapsed = wall_now - wall_prev;
        loss_loc.v = elapsed - CPU_Step[0]; loss_loc.r = ThisTask;
        MPI_Reduce(&loss_loc, &loss_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
        if(ThisTask == 0 && loss_max.v > 1.0 && loss_max.v > 0.05 * elapsed)
          {
            printf("WARNING: timing ledger lost %.2f s (%.0f%% of the step) on task %d: "
                   "wall time was charged to no bucket. A routine in the step loop is "
                   "missing its cpu_charge(..., measure_time()), or a timing bracket "
                   "advanced the chain past an uncharged interval.\n",
                   loss_max.v, 100.0 * loss_max.v / elapsed, loss_max.r);
            fflush(stdout);
          }
      }
    wall_prev = wall_now;
  }

#ifdef OTH_P0_SCOREBOARD
  /* write_cpu_log() closes the just-completed step at the top of the next iteration,
     after GlobNumForceUpdate has already been updated for that step (matching Nactive
     printed below). Omit only the startup sample (++intervals == 0). */
  static long long intervals = -1;
  const long long step_active = GlobNumForceUpdate;
  const bool report = ++intervals > 0 && intervals % 100 == 0;
  const bool report_split = report && oth_split_enabled;
  constexpr int hot = CPU_PARTS + 2, hot_dep = hot + 1, lease = hot_dep + 1;
  constexpr int debt = lease + 9, publish = debt + 2, split = publish + 2;
  constexpr int mem = split + OTH_SPLIT_FIELDS;
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
  /* Sum 64-bit census counters in two exact double limbs using the existing
     scoreboard reduction. Each limb sum is exact through 2^21 ranks. */
  constexpr int census_lanes = 2 * OTH_B0_COUNTERS;
#else
  constexpr int census_lanes = 0;
#endif
  constexpr int control_lanes = 2 * OTH_CONTROL_SITES;
  double local[mem + 2 + census_lanes + control_lanes], maxima[mem + 2];
  double sums[mem + 2 + census_lanes + control_lanes];
  memcpy(local, CPU_Step, sizeof(CPU_Step));
  local[CPU_PARTS] = oth_dep_depth;
  local[CPU_PARTS + 1] = oth_host_acq;
  local[hot] = oth_host_acq_hot;
  local[hot_dep] = oth_dep_depth_hot;
  memcpy(local + publish, oth_host_publish, sizeof(oth_host_publish));
  memcpy(local + lease, oth_host_lease, sizeof(oth_host_lease));
  memcpy(local + debt, oth_active_list_debt, sizeof(oth_active_list_debt));
  oth_dep_depth = oth_host_acq = oth_host_acq_hot = oth_dep_depth_hot = 0;
  memset(oth_host_publish, 0, sizeof(oth_host_publish));
  memset(oth_host_lease, 0, sizeof(oth_host_lease));
  memset(oth_active_list_debt, 0, sizeof(oth_active_list_debt));
  if(report_split) {memcpy(local + split, oth_split_totals, sizeof(oth_split_totals));}
  const int count = split + (report_split ? OTH_SPLIT_FIELDS : 0);
  int sum_count = count;
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
  if(report) {
      sum_count += census_lanes;
      for(int k = 0; k < OTH_B0_COUNTERS; k++) {
          local[count + 2*k] = (uint32_t) oth_b0_counts[k];
          local[count + 2*k + 1] = (uint32_t) (oth_b0_counts[k] >> 32);
      }
  }
#endif
  const int control_offset = sum_count;
  if(report) {
      for(int k = 0; k < OTH_CONTROL_SITES; ++k) {
          local[sum_count++] = (uint32_t)oth_control_sites[k];
          local[sum_count++] = (uint32_t)(oth_control_sites[k] >> 32);
      }
  }
  if(report || intervals == 0) {memset(oth_control_sites, 0, sizeof(oth_control_sites));}
  MPI_Reduce(local, sums, sum_count, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(local, maxima, count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  if(report) {
      oth_mem_peaks(&local[mem], &local[mem + 1]);
      MPI_Reduce(local + mem, maxima + mem, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  }
  if(ThisTask == 0) {
      memcpy(max_CPU_Step, maxima, sizeof(max_CPU_Step));
      memcpy(avg_CPU_Step, sums, sizeof(avg_CPU_Step));
      static double dep_total, host_total;
      static struct {
          long long steps;
          double dep, host, hot, hot_max, dep_hot, dep_hot_max, debt_calls, debt_rows, leases[9], published[2];
      } bins[4];
      if(intervals > 0) {
          const double dep = sums[CPU_PARTS] / NTask, host = sums[CPU_PARTS + 1] / NTask;
          const int bin = step_active <= 256 ? 0 : step_active <= 4096 ? 1 : step_active <= 65536 ? 2 : 3;
          ++bins[bin].steps;
          bins[bin].dep += dep;
          bins[bin].host += host;
          bins[bin].hot += sums[hot] / NTask;
          bins[bin].dep_hot += sums[hot_dep] / NTask;
          bins[bin].dep_hot_max = DMAX(bins[bin].dep_hot_max, maxima[hot_dep]);
          bins[bin].published[0] += sums[publish];
          bins[bin].published[1] += sums[publish + 1];
          bins[bin].hot_max = DMAX(bins[bin].hot_max, maxima[hot]);
          bins[bin].debt_calls += sums[debt];
          bins[bin].debt_rows += sums[debt + 1];
          for(int k = 0; k < 9; ++k) {bins[bin].leases[k] += sums[lease + k];}
          dep_total += dep;
          host_total += host;
          fprintf(cpu_log_buffer.writer(FdCPU), "..oth_step step=%lld nactive=%lld dep_depth=%.2f host_acq=%.2f cum_dep_depth=%.2f cum_host_acq=%.2f\n",
                  (long long)All.NumCurrentTiStep, step_active, dep, host, dep_total, host_total);
      }
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
      if(report) {
          uint64_t census[OTH_B0_COUNTERS];
          for(int k = 0; k < OTH_B0_COUNTERS; k++) {
              census[k] = (uint64_t) sums[count + 2*k] + ((uint64_t) sums[count + 2*k + 1] << 32);
          }
          oth_b0_print(census);
      }
#endif
      if(report) {
          static const char *bin_name[] = {"tiny", "small", "med", "large"};
          printf("..oth_burndown intervals=%lld kokkos_hbm_peak_MiB=%.3f kokkos_pinned_peak_MiB=%.3f [steps,dep_depth/step,host_acq/step]",
                 intervals, maxima[mem] / 1048576., maxima[mem + 1] / 1048576.);
          for(int b = 0; b < 4; b++) {
              const auto &bin = bins[b];
              printf(" %s=%lld,%.2f,%.2f", bin_name[b], bin.steps,
                     bin.steps ? bin.dep / bin.steps : 0., bin.steps ? bin.host / bin.steps : 0.);
          }
          printf("\n");
          const char *use[] = {"legacy", "module", "cold"};
          for(int b = 0; b < 4; ++b) {
              const auto &bin = bins[b];
              if(!bin.steps) {continue;}
              printf("..oth_authority bin=%s host_acq_hot_mean=%.3f host_acq_hot_max=%.0f dep_depth_hot_mean=%.3f dep_depth_hot_max=%.0f A3_gravity_active_list_calls=%.0f A3_gravity_active_list_rows=%.0f published_rows=%.0f published_bytes=%.0f",
                     bin_name[b], bin.hot / bin.steps, bin.hot_max, bin.dep_hot / bin.steps, bin.dep_hot_max,
                     bin.debt_calls, bin.debt_rows, bin.published[0], bin.published[1]);
              for(int g = 0; g < 3; ++g) {
                  printf(" %s_lease[calls,rows,bytes]=%.0f,%.0f,%.0f", use[g],
                         bin.leases[3*g], bin.leases[3*g+1], bin.leases[3*g+2]);
              }
              printf("\n");
          }
      }
      if(report) {
          printf("[OTH_CONTROL_SITES] interval=%lld ranks=%d", intervals, NTask);
          for(int k = 0; k < OTH_CONTROL_SITES; ++k) {
              const uint64_t total = (uint64_t)sums[control_offset + 2*k]
                                   + ((uint64_t)sums[control_offset + 2*k + 1] << 32);
              if(total) {printf(" %s=%llu", oth_control_site_names[k], (unsigned long long)total);}
          }
          printf("\n");
          particle_arena::report_host_leases();
      }
      if(report_split) {
          static const char *boundary[] = {"tsub_ghost", "gi_corridor", "density", "treebuild", "domain", "cooling"};
          printf("..oth_barrier_split intervals=%lld [skew_s(max/mean),comm_s(max/mean)]", intervals);
          for(int b = 0; b < OTH_SPLIT_COUNT; b++) {
              const int s = split + 2 * b;
              printf(" %s=%.6f/%.6f,%.6f/%.6f", boundary[b],
                     maxima[s], sums[s] / NTask, maxima[s+1], sums[s+1] / NTask);
          }
          printf("\n");
      }
      if(report) {fflush(stdout);}
  }
  if(report) {particle_arena::reduce_host_lease_sites();}
#else
  MPI_Reduce(CPU_Step, max_CPU_Step, CPU_PARTS, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(CPU_Step, avg_CPU_Step, CPU_PARTS, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#endif

  if(ThisTask == 0)
    {
      for(i = 0; i < CPU_PARTS; i++) {avg_CPU_Step[i] /= NTask;}

#ifdef OUTPUT_ADDITIONAL_RUNINFO
      put_symbol(0.0, 1.0, '#');
      for(i = 1, tsum = 0.0; i < CPU_PARTS; i++)
      {
            if(max_CPU_Step[i] > 0)
            {
              t0 = tsum; t1 = t0 + avg_CPU_Step[i] * (avg_CPU_Step[i] / max_CPU_Step[i]);
              put_symbol(t0 / avg_CPU_Step[0], t1 / avg_CPU_Step[0], CPU_Symbol[i]);
              tsum += t1 - t0;

              t0 = tsum; t1 = t0 + avg_CPU_Step[i] * ((max_CPU_Step[i] - avg_CPU_Step[i]) / max_CPU_Step[i]);
              put_symbol(t0 / avg_CPU_Step[0], t1 / avg_CPU_Step[0], CPU_SymbolImbalance[i]);
              tsum += t1 - t0;
            }
      }
      put_symbol(tsum / max_CPU_Step[0], 1.0, '-');
      fprintf(balance_log_buffer.writer(FdBalance), "Step=%7lld  sec=%10.3f  Nf=%2d%09d  %s\n", (long long) All.NumCurrentTiStep, max_CPU_Step[0], (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), CPU_String);
#endif

      if(All.CPU_TimeBinCountMeasurements[All.HighestActiveTimeBin] == NUMBER_OF_MEASUREMENTS_TO_RECORD)
	{
	  All.CPU_TimeBinCountMeasurements[All.HighestActiveTimeBin]--;
	  memmove(&All.CPU_TimeBinMeasurements[All.HighestActiveTimeBin][0], &All.CPU_TimeBinMeasurements[All.HighestActiveTimeBin][1], (NUMBER_OF_MEASUREMENTS_TO_RECORD - 1) * sizeof(double));
	}

      All.CPU_TimeBinMeasurements[All.HighestActiveTimeBin][All.CPU_TimeBinCountMeasurements[All.HighestActiveTimeBin]++] = max_CPU_Step[0];
    }

    CPUThisRun += CPU_Step[0];

    for(i = 0; i < CPU_PARTS; i++) {CPU_Step[i] = 0;}
    if(ThisTask == 0)
    {
        for(i = 0; i < CPU_PARTS; i++) {All.CPU_Sum[i] += avg_CPU_Step[i];}
#if defined(OUTPUT_TIMING_BREAKDOWN) || defined(OTH_P0_SCOREBOARD)
        for(i = 0; i < CPU_PARTS; i++)
        {
            for(int f = 0; f < TIMING_BREAKDOWN_FIELDS; f++) {tb_step_avg[i][f] /= NTask; tb_sum[i][f] += tb_step_avg[i][f];}
            tb_sum[i][TIMING_BREAKDOWN_FIELDS] += avg_CPU_Step[i];
#ifdef OTH_P0_SCOREBOARD
            oth_max_wall[i] += max_CPU_Step[i];
#endif
        }
#endif
    }

#if !defined(OUTPUT_ADDITIONAL_RUNINFO) && !defined(OTH_P0_SCOREBOARD)
    /* Default trigger: fire on global timesteps. Step-15 optimization addition:
     * also fire on steps where domain decomposition just ran (set via
     * gizmo_cpu_log_request_force_print() in the run.cc step loop) — those
     * are inherently expensive steps and a per-decomp summary gives much
     * better visibility for the long-running production case where
     * OUTPUT_ADDITIONAL_RUNINFO is off. */
    if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin || gizmo_cpu_log_consume_force_print())
#endif
  if(ThisTask == 0)
    {
      fprintf(cpu_log_buffer.writer(FdCPU), "Step %lld, Time: %.16g, CPUs: %d\n",(long long) All.NumCurrentTiStep, All.Time, NTask);
      fprintf(cpu_log_buffer.writer(FdCPU), "Nactive=%lld, Imbal(Max/Mean)=%g \n", (long long) GlobNumForceUpdate, (max_CPU_Step[0]/(MIN_REAL_NUMBER + avg_CPU_Step[0])-1.)*NTask+1.);
      /* One line per row: its label and the buckets it sums, in this order (so a row prints the same sum it
       * always has).  The total is CPU_ALL, the sum of every bucket. */
      static const struct {const char *label; int bucket[8];} rows[] = {
          {"total",         {CPU_ALL, -1}},
          {"tree+gravity",  {CPU_TREEWALK1, CPU_TREEWAIT2, CPU_TREEBUILD, CPU_TREEMISC, -1}},
          {"   treebuild",  {CPU_TREEBUILD, -1}},
          {"   treewalk",   {CPU_TREEWALK1, -1}},
          {"   treeimbal",  {CPU_TREEWAIT2, -1}},
          {"   treemisc",   {CPU_TREEMISC, -1}},
#ifdef PMGRID
          {"pm-gravity",    {CPU_MESH, -1}},
#endif
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
          {"ags-nongas",    {CPU_AGSDENSCOMPUTE, CPU_AGSDENSWAIT, CPU_AGSDENSCOMM, CPU_AGSDENSMISC, -1}},
          {"   agsdensity", {CPU_AGSDENSCOMPUTE, -1}},
          {"   agscomm",    {CPU_AGSDENSCOMM, -1}},
          {"   agsimbal",   {CPU_AGSDENSWAIT, -1}},
          {"   agsmisc",    {CPU_AGSDENSMISC, -1}},
#endif
#ifdef TURB_DIFF_DYNAMIC
          {"dyndiff",       {CPU_DYNDIFFCOMPUTE, CPU_DYNDIFFWAIT, CPU_DYNDIFFCOMM, CPU_DYNDIFFMISC, -1}},
          {"   compute",    {CPU_DYNDIFFCOMPUTE, -1}},
          {"   misc",       {CPU_DYNDIFFMISC, -1}},
          {"velsmooth",     {CPU_IMPROVDIFFCOMPUTE, CPU_IMPROVDIFFWAIT, CPU_IMPROVDIFFCOMM, CPU_IMPROVDIFFMISC, -1}},
          {"   compute",    {CPU_IMPROVDIFFCOMPUTE, -1}},
#endif
          {"hydro/fluids",  {CPU_DENSCOMPUTE, CPU_DENSWAIT, CPU_DENSMISC, CPU_HYDCOMPUTE, CPU_TREEHMAXUPDATE, -1}},
          {"   density",    {CPU_DENSCOMPUTE, -1}},
          {"   gradients",  {CPU_DENSWAIT, -1}},
          {"   hydro_frc",  {CPU_HYDCOMPUTE, -1}},
          {"   hmaxupdate", {CPU_TREEHMAXUPDATE, -1}},
          {"   misc_hydro", {CPU_DENSMISC, -1}},
#ifdef MHD_MODIFIED_GRADIENT
          {"mhd_mg_solve",  {CPU_MHD_MG, -1}},
#endif
          {"ghost import",  {CPU_GHOSTIMPORT, CPU_GHOSTIMPORT_SYMM, -1}},
          {"   gi_loops",   {CPU_GHOSTIMPORT, -1}},
          {"   gi_corridor",{CPU_GHOSTIMPORT_SYMM, -1}},
          {"ngb build",     {CPU_NGB_BUILD, -1}},
          {"pair kernel",   {CPU_PAIR_KERNEL, -1}},
          {"domain",        {CPU_DOMAIN, -1}},
          {"peano",         {CPU_PEANO, -1}},
#ifdef FOF
          {"fof/subfind",   {CPU_FOF, -1}},
#endif
          {"drift/splitmg", {CPU_DRIFT, -1}},
          {"kicks",         {CPU_KICKS, -1}},
          {"log/stats",     {CPU_LOGMSG, -1}},
          {"find_timestep", {CPU_FIND_TIMESTEPS, -1}},
          {"io/snapshots",  {CPU_SNAPSHOT, -1}},
#ifdef COOLING
          {"cooling+chem",  {CPU_COOLINGSFR, -1}},
#endif
#ifdef CHIMES
          {" coolchmimbal", {CPU_COOLSFRIMBAL, -1}},
#endif
#ifdef SINK_PARTICLES
          {"sinks",         {CPU_SINKS, CPU_SINK_ENV, CPU_SINK_FEEDSWK, -1}},
          {"   sink_env",   {CPU_SINK_ENV, -1}},
          {"   sink_swk",   {CPU_SINK_FEEDSWK, -1}},
#endif
#ifdef GRAIN_FLUID
          {"grains",        {CPU_DRAGFORCE, -1}},
#endif
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL)
          {"mechanical",    {CPU_SNIIHEATING, -1}},
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
          {"hII_fb_loop",   {CPU_HIIHEATING, -1}},
#elif defined(GALSF_RESOLVEDISM_PHOTOION_PER_DIRECTION)
          {"photoion_dir",  {CPU_PHOTOION_PER_DIRECTION, -1}},
#endif
#if defined(GALSF_FB_FIRE_RT_LOCALRP)
          {"localwindkik",  {CPU_LOCALWIND, -1}},
#elif defined(GALSF_RESOLVEDISM_RADPRESSURE)
          {"stella_radp",   {CPU_STELLA_RADPRESSURE, -1}},
#endif
#if defined(RADTRANSFER)
          {"rt_nonfluxops", {CPU_RTNONFLUXOPS, -1}},
#endif
#ifdef TRANSPORT_SUBCYCLE
          {"transport sub", {CPU_TRANSPORT_TOPO, CPU_TRANSPORT_GHOST, CPU_TRANSPORT_FLUX1, CPU_TRANSPORT_FLUXN, CPU_TRANSPORT_SYNC, CPU_TRANSPORT_KICK, -1}},
          {"   tsub_topo",  {CPU_TRANSPORT_TOPO, -1}},
          {"   tsub_ghost", {CPU_TRANSPORT_GHOST, -1}},
          {"   tsub_flux1", {CPU_TRANSPORT_FLUX1, -1}},
          {"   tsub_fluxn", {CPU_TRANSPORT_FLUXN, -1}},
          {"   tsub_sync",  {CPU_TRANSPORT_SYNC, -1}},
          {"   tsub_kick",  {CPU_TRANSPORT_KICK, -1}},
#endif
          {"sidx refresh",  {CPU_SIDX_REFRESH, -1}},
          {"tree update",   {CPU_FORCE_UPDATE_TREE, -1}},
          {"misc",          {CPU_MISC, -1}},
      };
#if defined(OUTPUT_TIMING_BREAKDOWN) || defined(OTH_P0_SCOREBOARD)
      {
        double step_total[TIMING_BREAKDOWN_FIELDS] = {0};
        for(i = 1; i < CPU_PARTS; i++) {for(int f = 0; f < TIMING_BREAKDOWN_FIELDS; f++) {step_total[f] += tb_step_avg[i][f];}}
#ifdef OTH_P0_SCOREBOARD
        fprintf(cpu_log_buffer.writer(FdCPU), "this step: avg_wall %.3f s, max_wall %.3f s, gpu_kern %.3f s, gpu_wait %.3f s, evt_wait %.3f s, mpi_coll %.3f s, mpi_p2p %.3f s, barrier_skew %.3f s, host_omp %.3f s, launches %.0f, fences %.0f\n",
                avg_CPU_Step[0], max_CPU_Step[0], step_total[TIMING_BREAKDOWN_GPU], step_total[TIMING_BREAKDOWN_WAIT],
                step_total[TIMING_BREAKDOWN_EVT_WAIT], step_total[TIMING_BREAKDOWN_MPI_COLL], step_total[TIMING_BREAKDOWN_MPI_P2P],
                step_total[TIMING_BREAKDOWN_BARRIER_SKEW], step_total[TIMING_BREAKDOWN_OMP], step_total[TIMING_BREAKDOWN_LAUNCHES],
                step_total[TIMING_BREAKDOWN_FENCES]);
        fprintf(cpu_log_buffer.writer(FdCPU), "%-14s%10s  %6s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s %10s %9s\n",
                "", "cum_wall", "", "max_wall", "step_avg", "step_max", "gpu_kern", "gpu_wait", "evt_wait",
                "mpi_coll", "mpi_p2p", "barrier", "host_omp", "host_1thr", "launches", "fences");
        fprintf(cpu_log_buffer.writer(FdCPU), "Wall maxima for grouped rows sum the constituent bucket maxima.\n");
#else
        fprintf(cpu_log_buffer.writer(FdCPU), "this step, mean per task: wall %.3f s, gpu_kern %.3f s, gpu_wait %.3f s, host_omp %.3f s, launches %.0f, fences %.0f\n",
                avg_CPU_Step[0], step_total[TIMING_BREAKDOWN_GPU], step_total[TIMING_BREAKDOWN_WAIT], step_total[TIMING_BREAKDOWN_OMP],
                step_total[TIMING_BREAKDOWN_LAUNCHES], step_total[TIMING_BREAKDOWN_FENCES]);
        fprintf(cpu_log_buffer.writer(FdCPU), "%-14s%10s  %6s %9s %9s %9s %9s %10s %9s   (since this run started)\n",
                "", "wall", "", "gpu_kern", "gpu_wait", "host_omp", "host_1thr", "launches", "fences");
#endif
      }
#endif
      for(size_t r = 0; r < sizeof(rows) / sizeof(rows[0]); r++)
      {
          double wall = 0;
          for(int k = 0; rows[r].bucket[k] >= 0; k++) {wall += All.CPU_Sum[rows[r].bucket[k]];}
          fprintf(cpu_log_buffer.writer(FdCPU), "%-14s%10.2f  %5.1f%%", rows[r].label, wall, (rows[r].bucket[0] == CPU_ALL) ? 100.0 : wall / All.CPU_Sum[CPU_ALL] * 100);
#if defined(OUTPUT_TIMING_BREAKDOWN) || defined(OTH_P0_SCOREBOARD)
          double sum[TIMING_BREAKDOWN_FIELDS + 1] = {0};
          for(int k = 0; rows[r].bucket[k] >= 0; k++)
          {
              const int b0 = rows[r].bucket[k], b1 = (b0 == CPU_ALL) ? CPU_PARTS : b0 + 1;   /* CPU_ALL: every bucket */
              for(int b = (b0 == CPU_ALL) ? 1 : b0; b < b1; b++) {for(int f = 0; f <= TIMING_BREAKDOWN_FIELDS; f++) {sum[f] += tb_sum[b][f];}}
          }
#ifdef OTH_P0_SCOREBOARD
          double step_avg = 0, step_max = 0, cum_max = 0;
          for(int k = 0; rows[r].bucket[k] >= 0; k++) {
              const int b = rows[r].bucket[k];   /* grouped rows sum their constituent bucket maxima */
              step_avg += avg_CPU_Step[b];
              step_max += max_CPU_Step[b];
              cum_max += oth_max_wall[b];
          }
          const double host_1thr = sum[TIMING_BREAKDOWN_FIELDS] - sum[TIMING_BREAKDOWN_WAIT] - sum[TIMING_BREAKDOWN_OMP]
              - sum[TIMING_BREAKDOWN_EVT_WAIT] - sum[TIMING_BREAKDOWN_MPI_COLL] - sum[TIMING_BREAKDOWN_MPI_P2P]
              - sum[TIMING_BREAKDOWN_BARRIER_SKEW];
          fprintf(cpu_log_buffer.writer(FdCPU), " %9.2f %9.4f %9.4f %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f %10.0f %9.0f",
                  cum_max, step_avg, step_max, sum[TIMING_BREAKDOWN_GPU], sum[TIMING_BREAKDOWN_WAIT], sum[TIMING_BREAKDOWN_EVT_WAIT],
                  sum[TIMING_BREAKDOWN_MPI_COLL], sum[TIMING_BREAKDOWN_MPI_P2P], sum[TIMING_BREAKDOWN_BARRIER_SKEW], sum[TIMING_BREAKDOWN_OMP],
                  host_1thr, sum[TIMING_BREAKDOWN_LAUNCHES], sum[TIMING_BREAKDOWN_FENCES]);
#else
          fprintf(cpu_log_buffer.writer(FdCPU), " %9.2f %9.2f %9.2f %9.2f %10.0f %9.0f", sum[TIMING_BREAKDOWN_GPU], sum[TIMING_BREAKDOWN_WAIT], sum[TIMING_BREAKDOWN_OMP],
                  sum[TIMING_BREAKDOWN_FIELDS] - sum[TIMING_BREAKDOWN_WAIT] - sum[TIMING_BREAKDOWN_OMP], sum[TIMING_BREAKDOWN_LAUNCHES], sum[TIMING_BREAKDOWN_FENCES]);
#endif
#endif
          fprintf(cpu_log_buffer.writer(FdCPU), "\n");
      }

    fprintf(cpu_log_buffer.writer(FdCPU), "\n");
    if(Flag_FullStep || All.NumCurrentTiStep % 64 == 0) {flush_step_logs();}
    }
#ifdef OTH_P0_SCOREBOARD
    timing_breakdown_set_mpi_suppress(0);
#endif
}


void put_symbol(double t0, double t1, char c)
{
    int i, j;
    i = (int) (t0 * CPU_STRING_LEN + 0.5);
    j = (int) (t1 * CPU_STRING_LEN);
    if(i < 0) {i = 0;}
    if(j < 0) {j = 0;}
    if(i >= CPU_STRING_LEN) {i = CPU_STRING_LEN;}
    if(j >= CPU_STRING_LEN) {j = CPU_STRING_LEN;}
    while(i <= j) {CPU_String[i++] = c;}
    CPU_String[CPU_STRING_LEN] = 0;
}




/*! This routine first calls a computation of various global
 * quantities of the particle distribution, and then writes some
 * statistics about the energies in the various particle components to
 * the file FdEnergy.
 */
void energy_statistics(void)
{
  particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_GEOM), "energy_statistics");
#ifdef OUTPUT_ADDITIONAL_RUNINFO
  compute_global_quantities_of_system();

  if(ThisTask == 0)
    {
      fprintf(FdEnergy,
	      "%.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g",
	      All.Time, SysState.EnergyInt, SysState.EnergyPot, SysState.EnergyKin, SysState.EnergyIntComp[0],
	      SysState.EnergyPotComp[0], SysState.EnergyKinComp[0], SysState.EnergyIntComp[1],
	      SysState.EnergyPotComp[1], SysState.EnergyKinComp[1], SysState.EnergyIntComp[2],
	      SysState.EnergyPotComp[2], SysState.EnergyKinComp[2], SysState.EnergyIntComp[3],
	      SysState.EnergyPotComp[3], SysState.EnergyKinComp[3], SysState.EnergyIntComp[4],
	      SysState.EnergyPotComp[4], SysState.EnergyKinComp[4], SysState.EnergyIntComp[5],
	      SysState.EnergyPotComp[5], SysState.EnergyKinComp[5], SysState.MassComp[0],
	      SysState.MassComp[1], SysState.MassComp[2], SysState.MassComp[3], SysState.MassComp[4],
	      SysState.MassComp[5]);

      fprintf(FdEnergy," \n");
      fflush(FdEnergy);
    }
#endif
}



void output_extra_log_messages(void)
{
#if defined(TURB_DRIVING) && defined(OUTPUT_ADDITIONAL_RUNINFO)
    log_turb_temp();
#endif

#if defined(GR_TABULATED_COSMOLOGY) && defined(OUTPUT_ADDITIONAL_RUNINFO)
    if((ThisTask == 0) && (All.ComovingIntegrationOn == 1))
    {
        double hubble_a;

        hubble_a = hubble_function(All.Time);
        fprintf(FdDE, "%lld %.16g %e ", (long long) All.NumCurrentTiStep, All.Time, hubble_a);
#ifndef GR_TABULATED_COSMOLOGY_W
        fprintf(FdDE, "%e ", All.DarkEnergyConstantW);
#else
        fprintf(FdDE, "%e %e ", get_wa(All.Time), DarkEnergy_a(All.Time));
#endif
#ifdef GR_TABULATED_COSMOLOGY_G
        fprintf(FdDE, "%e %e", dHfak(All.Time), dGfak(All.Time));
#endif
        fprintf(FdDE, "\n");
        fflush(FdDE);
    }
#endif
}
