/* ghost_symlist_lifecycle.h — ghost-exchange + symmetric-CSR lifecycle helpers.
 *
 * These helpers absorb the ghost_exchange / symlist setup-and-teardown that
 * used to be copy-pasted at every call site of density(), hydro_gradient_calc(),
 * and hydro_force() (in accel.cc, init.cc, run.cc).  The three top-level
 * functions now include the lifecycle inline, so any caller gets the correct
 * sequencing automatically — you cannot forget to prep or clean up.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */
#ifndef GHOST_SYMLIST_LIFECYCLE_H
#define GHOST_SYMLIST_LIFECYCLE_H

#include <atomic>
#include "neighbor_list.h"
#include "sfc_tiles.h"
#include "ghost_exchange_spec.h"
#include "ghost_writeback.h"
#include "../system/gpu_particles_arena.h"
#include "../core/timestep_control.h"
#include "../hydro/hydro_corridor.h"   /* gizmo_hydro_corridor_import_gas_ghosts */
#include "gpu_neighbor_list.h"           /* gpu_build_symmetric_neighbor_list, gizmo_sym_neighbor_list_device */

/* Forward declaration of the out-of-line host All accessor (defined in
 * core/predict.cc). Retained as a stylistic intent-tag for host-snapshot
 * reads; bare All.* in host code is equally correct. */
#ifdef __cplusplus
extern "C" {
#endif
struct global_data_all_processes *gizmo_host_all_ptr(void);
integertime gizmo_host_ti_current(void);
#ifdef __cplusplus
}
#endif

/* Shared search/ghost-inflation factor (only grows when TURB_DIFF_DYNAMIC
   widens the dynamic-diffusion kernel). */
static inline double gizmo_ghost_safety_factor(void)
{
    double f = 1.0;
#ifdef TURB_DIFF_DYNAMIC
    f = DMAX(f, gizmo_host_all_ptr()->TurbDynamicDiffFac);
#endif
    return f;
}

/* Prologue for density(): drift all particles to current time and import
   ghost particles from neighbouring ranks.  Unconditional — both underlying
   routines early-out for NTask==1.

   NB: this is the ALL-TYPES variant. Many callers (sinks, AGS gravity,
   stellar feedback, DM dispersion, fuzzy DM, grain physics, etc.) need
   cross-type ghosts and route here. Pure-hydro callers (density iteration,
   gradient prep/refresh) should call gizmo_hydro_prep_ghosts / use
   ghost_exchange_hydro directly to avoid DM/star kernel pollution of tile
   hmax that inflates hydro search radii by 10-100x. */
static inline void gizmo_density_prep_ghosts(double safety)
{
    double t0 = my_second();
    move_particles(gizmo_host_ti_current());
    double t_drift = timediff(t0, my_second());
    cpu_charge_child(CPU_DENSMISC, t_drift);   /* charged when its span ends (see cpu_charge) */
    double t1 = my_second(); double child0_gi = CPU_ChildCharged;
    ghost_exchange(safety);
    cpu_charge_child(CPU_GHOSTIMPORT, cpu_minus_children(timediff(t1, my_second()), child0_gi));
}

/* gizmo_request_filtered_ghost_import — drift + caller-list ghost import.
 *
 * Performs a full global drift via move_particles(All.Ti_Current), then runs
 * ghost_exchange_run with the caller's exact active-source list and search
 * semantics. Result: ghost particles for the caller-named loop appended at
 * P[NumPart..NumPart+N_ghost], ready for kernel walks that read imported
 * ghost state.
 *
 * IMPORTANT NAMING: this routine performs full global drift AND ghost import.
 * "request_filtered" means the GHOST POOL is filtered to the caller's active
 * source list — it does NOT mean the routine is request-driven in the
 * Mode B P2P sense. Callers needing ghostless P2P request/reply should NOT
 * call this; they go through run_neighbor_loop<Spec> which selects the
 * Mode B path that does no global drift and no ghost import.
 *
 * Runner-migrated loops (those whose dispatch flows through
 * mesh/neighbor_loop_runner::run_neighbor_loop<Spec>) MUST NOT call this
 * directly. The runner decides whether to call it based on the chosen path
 * (only paths that need imported ghosts use it; Mode B paths skip it
 * entirely, by design, to preserve the lazy-drift / no-global-mutation
 * tiny-N corridor).
 *
 * Legacy non-runner callers may continue to use this API until each is
 * migrated to the runner. New callers should NOT be added — express the
 * loop as a Spec for the runner.
 *
 * Most loops are symmetric; only use NGB_SEARCH_ONEWAY when the actual
 * kernel predicate is strictly r_ij < h_i (density-like calls).
 */
/* radius_policy + j_radius_scale are REQUIRED args (no defaults) so every
 * caller threads the SSOT supply-side reach contract explicitly.  Runner
 * Mode A passes Spec::radius_policy + nlr_spec_symmetric_j_radius_scale<Spec>();
 * legacy non-runner callers explicitly pass MODE_B_RADIUS_LEGACY_KERNEL_ALLTYPES
 * + 1.0 to preserve their pre-policy behavior byte-for-byte.  Compiler enforces
 * explicit-thread at every call site (no silent LEGACY fallback default). */
/* The callback runs after the shared drift, before any host query capture.
 * Returning true means the collective import was handled by the callback. */
using GizmoPreparedGhostImport = bool (*)(const ghost_exchange_spec_t &, void *);

static inline void gizmo_request_filtered_ghost_import(const char *caller_name,
                                                       int search_mode,
                                                       unsigned int supply_type_mask,
                                                       const int *active_indices,
                                                       int num_active,
                                                       const double *active_radii,
                                                       double safety,
                                                       mode_b_radius_policy_t radius_policy,
                                                       double j_radius_scale,
                                                       GizmoPreparedGhostImport try_prepared = nullptr,
                                                       void *prepared_context = nullptr)
{
    double t0 = my_second();
    move_particles(gizmo_host_ti_current());
    double t_drift = timediff(t0, my_second());
    cpu_charge_child(CPU_DENSMISC, t_drift);   /* charged when its span ends (see cpu_charge) */

    struct ghost_exchange_spec_t sp = {
        0u,
        supply_type_mask,
        search_mode,
        safety,
        caller_name,
        num_active,
        nullptr,
        nullptr,
        radius_policy,
        j_radius_scale
    };

    if(try_prepared) {
        const double prepare_t0 = my_second(), child_before = CPU_ChildCharged;
        const bool handled = try_prepared(sp, prepared_context);
        cpu_charge_child(CPU_GHOSTIMPORT, cpu_minus_children(timediff(prepare_t0, my_second()), child_before));
        if(handled) {return;}
    }

    int alloc_n = (num_active > 0 ? num_active : 1);
    double (*qpos)[3] = (double (*)[3]) malloc((size_t)alloc_n * sizeof(double[3]));
    double *qh = (double *) malloc((size_t)alloc_n * sizeof(double));
    for(int a = 0; a < num_active; a++) {
        int i = active_indices[a];
        qpos[a][0] = P[i].Pos[0];
        qpos[a][1] = P[i].Pos[1];
        qpos[a][2] = P[i].Pos[2];
        qh[a] = active_radii[a];
    }
    sp.query_pos = qpos;
    sp.query_h = qh;

    double t1 = my_second(); double child0_gi = CPU_ChildCharged;
    ghost_exchange_run(&sp);
    cpu_charge_child(CPU_GHOSTIMPORT, cpu_minus_children(timediff(t1, my_second()), child0_gi));
    free(qh);
    free(qpos);
}

/* gizmo_request_filtered_ghost_import_fresh — collective-safe variant.
 *
 * Same semantics as gizmo_request_filtered_ghost_import, with a preceding
 * unconditional ghost_exchange_cleanup so every rank enters the import in
 * the same state. A local ghost-count guard is illegal here: exporter-only
 * ranks can have zero received ghosts while importer ranks have nonzero
 * ghosts, causing only some ranks to enter the collective exchange.
 *
 * Same caller restriction as the base routine: loop/Spec/consumer code whose
 * dispatch flows through run_neighbor_loop<Spec> MUST NOT call this directly —
 * the runner is the sanctioned caller and decides, per the chosen path, whether
 * an imported-ghost prep is needed (Mode B paths skip it entirely). The runner's
 * Mode-A prep (neighbor_loop_runner.cc) calling this IS the intended path, not a
 * violation of the restriction.
 */
static inline int gizmo_request_filtered_ghost_import_fresh(const char *caller_name,
                                                           int search_mode,
                                                           unsigned int supply_type_mask,
                                                           const int *active_indices,
                                                           int num_active,
                                                           const double *active_radii,
                                                           double safety,
                                                           mode_b_radius_policy_t radius_policy,
                                                           double j_radius_scale,
                                                           GizmoPreparedGhostImport try_prepared = nullptr,
                                                           void *prepared_context = nullptr)
{
    ghost_exchange_cleanup();
    gizmo_request_filtered_ghost_import(caller_name, search_mode, supply_type_mask,
                                        active_indices, num_active, active_radii, safety,
                                        radius_policy, j_radius_scale, try_prepared, prepared_context);
    return 1;
}

/* Hydro-density variant of gizmo_density_prep_ghosts: gas-only pool, gas-only
   active gate, ONE-WAY criterion (r_ij < h_i — correct for density; symmetric
   max(h_i, h_j) is wrong here and over-imports by orders of magnitude, per
   direct waste-ratio measurement). Use from hydro density iteration only. */
static inline void gizmo_hydro_density_prep_ghosts(double safety)
{
    double t0 = my_second();
    move_particles(gizmo_host_ti_current());
    double t_drift = timediff(t0, my_second());
    cpu_charge_child(CPU_DENSMISC, t_drift);   /* charged when its span ends (see cpu_charge) */
    double t1 = my_second(); double child0_gi = CPU_ChildCharged;
    ghost_exchange_hydro_oneway(safety);
    cpu_charge_child(CPU_GHOSTIMPORT, cpu_minus_children(timediff(t1, my_second()), child0_gi));
}

/* Fresh broad downstream-handoff import after the runner-based density()
   path — IMPORT ONLY, NO DRIFT. The iterative runner's
   Mode A imports an EXACT-QUERY ghost pool sized to current iter actives+
   radii — narrower than the legacy broad hydro-oneway envelope, and
   unsuitable as the downstream pool consumed by cellcorrections /
   gradients / hydro_force. Legacy density() handled this implicitly
   because its top-of-routine prep_ghosts was already a broad pool that
   persisted through finalize. The runner path cleans its exact-query pool at
   runner-return; this helper then rebuilds the broad downstream pool from
   converged radii.
   Cleanup-first is safe even if no pool exists (ghost_exchange_cleanup
   early-returns on NumPart_before_ghost < 0).

   The name avoids "prep_ghosts" because that historically implies the
   drift+import combo (gizmo_hydro_density_prep_ghosts calls
   move_particles(All.Ti_Current) followed by ghost_exchange_hydro_oneway).
   Including the drift here is WRONG for the post-density handoff: by the
   time density() returns, All.Ti_Current is the current step's source time
   for the about-to-run hydro/cellcorrections drift. A second
   move_particles() at the same Ti_Current is nominally a no-op but breaks
   lazy-drift semantics in subtle ways. Concretely it caused SP4
   drift_particle() abort 'no prediction into past allowed' with
   time1 = 0.5 * dt_step (an earlier-than-Ti_current target) when used
   post-density. */
static inline void gizmo_hydro_density_import_ghosts_fresh_no_drift(double safety)
{
    ghost_exchange_cleanup();
    double t0 = my_second(); double child0_gi = CPU_ChildCharged;
    ghost_exchange_hydro_oneway(safety);
    cpu_charge_child(CPU_GHOSTIMPORT, cpu_minus_children(timediff(t0, my_second()), child0_gi));
}

static inline bool gizmo_sym_has_native_query_rows(const gpu_neighbor_list_t *device, int count, double scale)
{
    return count > 0 && scale == 1.0 && device && device->num_active == count
        && device->d_active && device->d_radii && gizmo_particle_storage_device_reads_in_place()
        && !gizmo_gpu_is_host_backend();
}

/* Corridor/subcycle-INTERNAL shared-topology build (no direct consumer
   callers: gizmo_hydro_corridor_begin owns the per-step call, the corridor
   refresh full path rebuilds through the epilogue below, and
   transport_subcycle_prepare_topology rebuilds after particle mutations):
   allocate the per-step active-index array, refresh ghost CellP with
   converged density/h, and build the symmetric CSR neighbor list used by
   gradients and hydro_force.

   Multi-rank tiny-N gate: when no rank has any active gas particle, the
   ghost refresh + symlist build are pure overhead (~1-2s/step on Vista
   2-rank). One flag reduction decides whether any rank has active gas; if none,
   skip the collective ghost_exchange and the kernel-side symlist build,
   leaving an empty symlist that the gradient/hydro kernels fast-path on.

   is_mode_b: when the corridor runs Mode B (request-driven, tiny-N), the
   gradient/hydro walkers use ONLY the active-index list below; they never
   read imported ghosts (Mode B walks local particles + P2P request/reply)
   and nothing reads the shared CSR (the only CSR consumers are Mode-A
   external_csr and transport_subcycle, and TRANSPORT_SUBCYCLE forces Mode A).
   So on Mode B the ghost exchange + CSR build are pure dead work — skipped
   here; only the active-index list is built. */
static inline void gizmo_gradients_prep_symlist(double safety, double search_fac, bool is_mode_b, int keep_for_substeps,
                                                gpu_neighbor_list_t *keep_device,   /* the list's device copy, for device consumers; or NULL */
                                                int copy_host_neighbors = 1, std::vector<double> *raw_radii = nullptr,
                                                int **deferred_rows = nullptr,
                                                bool defer_forward_stop_poll = false,
                                                gpu_ngb_prepared_build_t prepared_builder = nullptr)
{
    defer_forward_stop_poll = defer_forward_stop_poll && (NTask > 1) && (keep_device != nullptr)
        && !copy_host_neighbors && !gizmo_gpu_is_host_backend();
    struct ActiveGasLease {
        const int *ids = nullptr;
        ~ActiveGasLease() {if(ids) {gpu_sym_release_active_gas();}}
    } gas_device;
    const auto alloc_rows = [keep_for_substeps](size_t count) -> int * {
        const size_t bytes = (count > 0 ? count : 1) * sizeof(int);
        int *rows = keep_for_substeps ? (int *)malloc(bytes) : nullptr;
        gizmo_sym_active_indices_on_heap = rows != nullptr;
        gizmo_sym_active_heap_bytes = rows ? bytes : 0;
        if(rows) {gizmo_kept_list_grow((long long)bytes);}
        return rows ? rows : (int *)mymalloc("sym_active", bytes);
    };
    bool defer_host_rows = false;
    /* active-index allocation (persists across gradients + hydro; used by the
       request-driven Mode B walkers as their active list) */
    {
        StepActiveDeviceView active;
        const bool native = gizmo_particle_storage_device_reads_in_place()
            && !gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent()
            && step_borrow_active_device(active);
        int n_gas_gpu = 0;
        int *gpu_tmp = nullptr;
        bool filtered_on_gpu = false;
        if(native && gpu_sym_filter_active_gas(active.ids, active.count, &gas_device.ids,
                                                &gizmo_sym_num_active, &gizmo_sym_all_active_gas_eligible)) {
            const bool native_handoff = deferred_rows && !is_mode_b && keep_device && !copy_host_neighbors
                && search_fac == 1.0;
            if(native_handoff && gizmo_sym_num_active > 0) {
                *deferred_rows = static_cast<int *>(malloc((size_t)gizmo_sym_num_active * sizeof(int)));
                defer_host_rows = *deferred_rows != nullptr;
            }
            const bool empty_native = native_handoff && gizmo_sym_num_active == 0;
            gizmo_sym_active_indices = (defer_host_rows || empty_native) ? nullptr : alloc_rows((size_t)gizmo_sym_num_active);
            filtered_on_gpu = defer_host_rows || gizmo_sym_num_active == 0 ||
                gizmo_gpu_copy_from_device_staged(gizmo_sym_active_indices, gas_device.ids,
                                                  (size_t)gizmo_sym_num_active * sizeof(int));
            OTH_HOST_ACQ_IF(filtered_on_gpu && !defer_host_rows && gizmo_sym_num_active > 0);
            OTH_HOT_DEP_IF(filtered_on_gpu && !defer_host_rows && gizmo_sym_num_active > 0);
            if(!filtered_on_gpu) {
                /* The staged copy requested a controlled stop. Leave a valid empty local list. */
                gizmo_sym_num_active = 0;
                gizmo_sym_all_active_gas_eligible = false;
                filtered_on_gpu = true;
            }
        }
        if(!filtered_on_gpu) {step_materialize_active();}
        const long n_ap = filtered_on_gpu ? 0 : (long)ActiveParticleList.size();
        if(n_ap >= 256 && gizmo_particle_storage_device_reads_in_place()
           && gizmo_gpu_is_host_backend() == 0 && !gizmo_gpu_memory_is_host_coherent())
        {
            gpu_tmp = alloc_rows((size_t)n_ap);
            if(gpu_domain_filter_active_gas(ActiveParticleList.data(), (int) n_ap, gpu_tmp, &n_gas_gpu, &gizmo_sym_all_active_gas_eligible)) {
                gizmo_sym_num_active = n_gas_gpu;
                gizmo_sym_active_indices = gpu_tmp;
                filtered_on_gpu = true;
            } else {
                if(gizmo_sym_active_indices_on_heap) {
                    gizmo_kept_list_grow(-(long long)gizmo_sym_active_heap_bytes);
                    free(gpu_tmp);
                } else {
                    myfree(gpu_tmp);
                }
            }
        }
        if(!filtered_on_gpu) {
            std::atomic<bool> all_active_gas_eligible{true};
            auto active_gas = [&all_active_gas_eligible](long k) {
                const int i = ActiveParticleList[k];
                if(P[i].Type != 0) {return false;}
                if(P[i].Mass > 0) {return true;}
                all_active_gas_eligible.store(false, std::memory_order_relaxed);
                return false;
            };
            GizmoOrderedSelection selection;
            gizmo_sym_num_active = (int) selection.count(n_ap, HOST_THREAD_BOOKKEEPING, active_gas);
            gizmo_sym_active_indices = alloc_rows((size_t)gizmo_sym_num_active);
            selection.fill(active_gas, [](long k, long aa) {gizmo_sym_active_indices[aa] = ActiveParticleList[k]; return 0;});
            gizmo_sym_all_active_gas_eligible = all_active_gas_eligible.load(std::memory_order_relaxed);
        }
    }

    double import_start = 0, import_children = 0;
    const bool preflight_handled = deferred_rows && NTask > 1
        && gizmo_hydro_corridor_import_preflight(safety, gizmo_sym_num_active, gas_device.ids,
                                                gizmo_sym_any_active_global, import_start, import_children,
                                                defer_forward_stop_poll);
    /* Whether any rank has active gas: decides, identically on every rank, the
       collective ghost refresh below and refresh's matching skip. A flag, not a
       summed count: nothing needs the magnitude, and a 32-bit sum wraps above
       2^31 active cells. */
    if(!preflight_handled) {
        int any_local = (gizmo_sym_num_active > 0) ? 1 : 0;
        if(NTask > 1) {
            MPI_Allreduce(&any_local, &gizmo_sym_any_active_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        } else {
            gizmo_sym_any_active_global = any_local;
        }
    }

    if(is_mode_b) {
        /* Mode B imports no ghosts and reads no shared CSR — both would be dead
           work. But it MUST still enter with no live ghost extension in NumPart:
           dematerialize any ghosts left materialized by an earlier phase (safe
           no-op when none). Skip ONLY the fresh ghost import + the CSR build.
           Other per-step code (conservation sums, timestep, next-step setup)
           iterates NumPart, so leftover ghosts here would corrupt it. */
        ghost_exchange_cleanup();
        return;
    }

    /* With no active gas anywhere the CSR still needs one writable offset.
       The native corridor can lease an empty offset from its pool; other
       builds retain the standard backstop. */
    if(gizmo_sym_any_active_global && NTask > 1) {
        double t_refresh = import_start;
        if(!preflight_handled) {
            t_refresh = my_second();
            ghost_exchange_cleanup();
            import_start = my_second();
            import_children = CPU_ChildCharged;
            gizmo_hydro_corridor_import_gas_ghosts(safety, /*allow_compact=*/1, defer_forward_stop_poll);
        }
        /* Corridor SYMMETRIC import. Charged to its own import sub-row: leaving it
         * in the caller's residual hid it in misc_hydro, which is where the
         * `ghost import` row lost most of its meaning.  The charge starts after the
         * teardown of the previous import so both corridor sites measure the same
         * span. */
        cpu_charge_child(CPU_GHOSTIMPORT_SYMM, cpu_minus_children(timediff(import_start, my_second()), import_children));
        if(ThisTask == 0) {PRINT_STATUS("Ghost refresh before gradients (%.4f s)", timediff(t_refresh, my_second()));}
    }

    /* build the symmetric CSR list (max(h_i,h_j) search radius) */
    double t_sym = my_second();
    if(defer_forward_stop_poll && gizmo_sym_any_active_global && gizmo_controlled_stop_local_reason() != NULL) {
        /* A deferred forward_exchange failure withheld ghost publication on this rank;
         * skip rank-local device-only ngb build and let corridor_plan_build_for_corridor()
         * drain the stop collectively across all ranks. */
        if(raw_radii) {raw_radii->clear();}
        gizmo_sym_num_active = 0;
        gizmo_sym_csr_free();
        if(keep_device) {gpu_ngb_list_free(keep_device);}
        return;
    }
    if(!is_mode_b && defer_forward_stop_poll && gizmo_sym_any_active_global
       && gizmo_controlled_stop_local_reason() == NULL) {
        ghost_corridor_plan_prepare_async();
    }
    if(raw_radii) {raw_radii->resize(defer_host_rows ? 0 : (size_t)gizmo_sym_num_active);}
    const bool prepared_build_handled = prepared_builder && prepared_builder(P, NumPart,
        gizmo_sym_active_indices, gizmo_sym_num_active, &gizmo_sym_neighbor_list, search_fac,
        keep_for_substeps, keep_device, copy_host_neighbors,
        raw_radii && !defer_host_rows ? raw_radii->data() : nullptr, gas_device.ids);
    if(!prepared_build_handled) {
    gpu_build_symmetric_neighbor_list(P, NumPart, gizmo_sym_active_indices, gizmo_sym_num_active, &gizmo_sym_neighbor_list, search_fac,
                                      keep_for_substeps, keep_device, copy_host_neighbors,
                                      raw_radii && !defer_host_rows ? raw_radii->data() : nullptr, gas_device.ids);
    }
    /* Ghost capacity growth can replace device-preferred particle storage
     * with host-preferred storage. Check the actual publication contract. */
    if(defer_host_rows && !gizmo_sym_has_native_query_rows(keep_device, gizmo_sym_num_active, search_fac)) {
        gizmo_sym_active_indices = *deferred_rows;
        *deferred_rows = nullptr;
        gizmo_sym_active_indices_on_heap = 1;
        gizmo_sym_active_heap_bytes = (size_t)gizmo_sym_num_active * sizeof(int);
        gizmo_kept_list_grow((long long)gizmo_sym_active_heap_bytes);
        const bool copied = gizmo_gpu_copy_from_device_staged(gizmo_sym_active_indices, gas_device.ids,
                                                              gizmo_sym_active_heap_bytes);
        if(!copied) {
            /* Preserve the reservation for the transport vote. The failed
             * copy already requested a stop, so expose no usable rows. */
            gizmo_sym_num_active = 0;
            gizmo_sym_csr_free();
        } else {
            OTH_HOST_ACQ_IF(gizmo_sym_active_heap_bytes > 0);
            OTH_HOT_DEP_IF(gizmo_sym_active_heap_bytes > 0);
            if(raw_radii) {
                raw_radii->resize((size_t)gizmo_sym_num_active);
                for(int aa = 0; aa < gizmo_sym_num_active; ++aa) {
                    (*raw_radii)[aa] = (double)P[gizmo_sym_active_indices[aa]].KernelRadius;
                }
            }
        }
    }
    if(ThisTask == 0) {PRINT_STATUS("Symmetric neighbor list: %d active, %lld pairs (%.4f s)",
                                    gizmo_sym_num_active, (long long)gizmo_sym_neighbor_list.total_pairs, timediff(t_sym, my_second()));}
}

/* Corridor-INTERNAL full ghost re-import + CSR rebuild (no direct consumer
   callers: gizmo_hydro_corridor_refresh_ghost_values owns the call as its
   fail-closed full path and republishes the view afterwards). Refreshes
   ghosts so downstream pairs see updated owner fields on both sides, and
   rebuilds the CSR (ghost indices may shift after re-exchange). Skipped
   when no rank had active gas in prep — no work in either direction. The
   size-1 backstop symlist from prep stays valid for the (no-op) kernels. */
static inline void gizmo_gradients_refresh_symlist(double safety, double search_fac, bool is_mode_b, int keep_for_substeps,
                                                   gpu_neighbor_list_t *keep_device,   /* as for gizmo_gradients_prep_symlist */
                                                   int copy_host_neighbors = 1, double *raw_radii = nullptr,
                                                   gpu_ngb_prepared_build_t prepared_builder = nullptr)
{
    if(!gizmo_sym_any_active_global) return;
    if(is_mode_b) {
        /* Mode B built no CSR + no ghosts in prep; nothing to refresh. */
        return;
    }
    if(NTask > 1) {
        double t_refresh = my_second();
        gizmo_sym_csr_free();
        ghost_exchange_cleanup();
        const double t_gi_symm = my_second(); const double child0_gi_symm = CPU_ChildCharged;
        gizmo_hydro_corridor_import_gas_ghosts(safety, /*allow_compact=*/0); /* fail-closed full P+CellP re-import */
        cpu_charge_child(CPU_GHOSTIMPORT_SYMM, cpu_minus_children(timediff(t_gi_symm, my_second()), child0_gi_symm));
        const bool prepared_build_handled = prepared_builder && prepared_builder(P, NumPart,
            gizmo_sym_active_indices, gizmo_sym_num_active, &gizmo_sym_neighbor_list, search_fac,
            keep_for_substeps, keep_device, copy_host_neighbors, raw_radii, nullptr);
        if(!prepared_build_handled) {
        gpu_build_symmetric_neighbor_list(P, NumPart, gizmo_sym_active_indices, gizmo_sym_num_active, &gizmo_sym_neighbor_list, search_fac,
                                          keep_for_substeps, keep_device, copy_host_neighbors, raw_radii);
        }
        if(ThisTask == 0) {PRINT_STATUS("Ghost refresh + CSR rebuild after gradients: %lld pairs (%.4f s)",
                                        (long long)gizmo_sym_neighbor_list.total_pairs, timediff(t_refresh, my_second()));}
    }
}

/* Epilogue for hydro_force(): free the symlist and remove ghost particles.
   Under TRANSPORT_SUBCYCLE the list and the pool may instead be set aside for the
   transport sub-steps (transport_subcycle_keep_topology): the pool is parked, never
   left live, because sink accretion, wind spawning, rearrange_particle_sequence and
   RT source injection run in between and must see only local particles. */
static inline void gizmo_hydro_cleanup_symlist_and_ghosts(void)
{
#ifdef TRANSPORT_SUBCYCLE
    if(transport_subcycle_keep_topology()) {return;}   /* the transport sub-steps take the list, device CSR, and pool over */
#endif
    gizmo_sym_neighbor_list_free();
    ghost_exchange_cleanup();
}

/* init.cc only: density() was called for initial h-convergence, no subsequent
   gradients/hydro in this context, so just tear down ghosts. */
static inline void gizmo_density_init_cleanup(void)
{
    if(NTask > 1) {ghost_exchange_cleanup();}
}

#endif /* GHOST_SYMLIST_LIFECYCLE_H */
