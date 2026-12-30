/* mesh/neighbor_loop_runner.cc — generic NeighborLoopSpec runner.
 *
 * Mode A (GPU NGL pipeline): stages caller-supplied radii and per-call
 * CallScalars host-side pre-arena, runs gpu_particles_arena_acquire +
 * gpu_ngb_list_build (or stages a caller-injected external CSR), then a
 * Kokkos parallel_for calling Spec::load_active to fill ActiveData[] in
 * UVM (same device epoch as the pair walk), then the parametric
 * pair-kernel parallel_for calling Spec::load_neighbor + Spec::pair_kernel.
 * Launches go through gizmo_gpu_kernel_launch (parallel_for + fence +
 * check_last_error).
 *
 * Mode B (request-driven walker, local + cross-rank peer-to-peer) and the
 * host-side invocation with the
 * lazy-drift boundary structurally encoded as collect_candidates_pre_drift
 * -> drift_and_filter_candidates -> evaluate_pairs_post_drift; it uses
 * the SAME drift epoch as Mode B.
 *
 * The Spec contract (hard-required members, hooks, invariants) is
 * documented in mesh/neighbor_loop_runner.h.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <array>
#include <atomic>
#include <cstdarg>                                   /* va_list, vfprintf for nlr_warn_once_rank0 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <climits>                                   /* INT_MAX */
#include <new>
#include <type_traits>
#include <utility>                                   /* std::declval for SFINAE hook detection */
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>

#include "../declarations/gpu_all_mirror.h"          /* per-TU AllDeviceMirror + device-pass `All` redirect; include before allvars.h */
#include "../declarations/allvars.h"
#include "../declarations/lifecycle_counters.h"      /* g_global_drift_counter etc. for Mode B corridor */
#include "../core/proto.h"
#include "../gravity/gpu_gravity_tree.h"
#include "../gravity/gpu_peano_walk.h"
#include "../system/gpu_particles_arena.h"
#include "../declarations/gpu_dispatch_templates.h"  /* gizmo_gpu_kernel_launch */

#include "neighbor_loop_runner.h"
#include "gpu_neighbor_list.h"
#include "device_tree_walk.h"          /* the one device traversal; Mode D enters it from the root */
#include "device_packet_walk.h"        /* packets: several queries sharing one traversal (shared with the gravity walk) */
#include "mode_d_export.h"             /* Mode D's device export decision, envelope packing and reply merge */
#include "../declarations/gpu_recorder_claim.h"   /* gx_touched_set_claim_in, the fused walk's touched-set claim */
#include "kernel.h"  /* MUST precede sink_env1_loop.h (kernel_main, NEAREST_XYZ) */
#include "ghost_writeback.h"             /* ghost_get_num_local */
#include "ghost_symlist_lifecycle.h"     /* gizmo_request_filtered_ghost_import_fresh, ghost_exchange_cleanup */
#include "mode_b_local_walker.h"         /* mode_b_local_neighbor_walk, brute */
#ifdef _OPENMP
#include <omp.h>
#endif

#include <vector>
#include <algorithm>   /* nth_element / max_element (coverage percentiles) */
#include <cmath>

#include "mode_b_p2p_transport.h"  /* ModeBBoundedExchange (query/reply transport) */

/* Spec instantiations. Each #include declares one Spec type whose explicit
 * template instantiation appears at the bottom of this file. */
#include "../sinks/sink_env1_loop.h"
#include "../sinks/sink_feed_loop.h"
#include "../sinks/sink_swk_loop.h"
#if defined(SINK_PARTICLES) && defined(SINK_GRAVACCRETION) && (SINK_GRAVACCRETION == 0)
#include "../sinks/sink_env2_loop.h"
#endif

#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
#include "../gravity/ags_density_loop.h"
#include "../gravity/ags_force_loop.h"
#endif

#if (defined(CBE_INTEGRATOR_OWN_MESH) || defined(CBE_INTEGRATOR_RAD_OWN_MESH)) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
#include "../sidm/cbe_integrator_gradients.h"
#endif
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
#include "../radiation/cbe_rad_packet_loop.h"
#endif

#include "../hydro/density_loop.h"

#ifdef GALSF_FB_MECHANICAL
#include "../galaxy_sf/mechfb_loop.h"
#endif

#ifdef GALSF_FB_THERMAL
#include "../galaxy_sf/thermal_fb_loop.h"
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION_PER_DIRECTION
#include "../galaxy_sf/photoion_per_direction.h"
#endif
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
#include "../galaxy_sf/sfr_collect_gas_loop.h"
#endif

#ifdef HYDRO_VOLUME_CORRECTIONS
#include "../hydro/cellcorrections_loop.h"
#endif

/* GradientsSpec always built (gradients has no master #ifdef gate — every
 * hydro build runs hydro_gradient_calc). */
#include "../hydro/gradients_loop.h"

/* HydroForceSpec always built (every hydro build runs hydro_force). */
#include "../hydro/hydro_force_loop.h"
#include "../hydro/hydro_corridor.h"

#ifdef GALSF_FB_FIRE_RT_LOCALRP
#include "../galaxy_sf/radfb_rp_loop.h"
#endif
#ifdef GALSF_RESOLVEDISM_RADPRESSURE
#include "../galaxy_sf/stella_radpressure_loop.h"
#endif
#ifdef DM_DISPERSION_LOOP_ACTIVE
#include "../galaxy_sf/dm_dispersion_loop.h"
#endif
#ifdef TURB_DIFF_DYNAMIC
#include "../turb/difffilter_loop.h"
#endif

#ifdef DM_FUZZY
#include "../sidm/dm_fuzzy_loop.h"
#endif

#ifdef DO_FLUID_ALTSPECIES_DRAG_CALCULATION
#include "../solids/grain_physics_loop.h"
#endif

#ifdef RT_SOURCE_INJECTION
#include "../radiation/rt_source_injection_loop.h"
#endif

#ifdef OTH_P0_SCOREBOARD
static unsigned long long nlr_corridor_first_reads[static_cast<int>(NlrCorridorReadSite::Count)];
static unsigned long long nlr_tiny_gradient_calls;
static unsigned long long nlr_tiny_gradient_below_cutoff;
static unsigned long long nlr_tiny_gradient_zero_mass_host;
static unsigned long long nlr_tiny_gradient_shadow_rows;

void nlr_note_tiny_resident_gradients(bool below_cutoff, bool zero_mass_host, int device_shadow_rows)
{
    if(ThisTask != 0) {return;}
    ++nlr_tiny_gradient_calls;
    nlr_tiny_gradient_below_cutoff += below_cutoff;
    nlr_tiny_gradient_zero_mass_host += zero_mass_host;
    nlr_tiny_gradient_shadow_rows += device_shadow_rows;
}

void nlr_corridor_print_read_sites()
{
    printf("..corridor_read_sites (rank0, cum): grad_init=%llu grad_iter=%llu grad_host=%llu grad_cbe=%llu"
           " force_shock=%llu grad_tiny=%llu grad_tiny_below_cutoff=%llu grad_tiny_zero_mass_host=%llu"
           " grad_tiny_shadow_rows_requested=%llu\n",
           nlr_corridor_first_reads[0], nlr_corridor_first_reads[1], nlr_corridor_first_reads[2],
           nlr_corridor_first_reads[3], nlr_corridor_first_reads[4], nlr_tiny_gradient_calls,
           nlr_tiny_gradient_below_cutoff, nlr_tiny_gradient_zero_mass_host, nlr_tiny_gradient_shadow_rows);
}
#endif

const nlr_external_csr *nlr_corridor_compat_csr(bool need_host_rows, NlrCorridorReadSite site)
{
#ifdef OTH_P0_SCOREBOARD
    if(!need_host_rows || ThisTask != 0) {return gizmo_hydro_corridor_external_csr(need_host_rows);}
    const auto *before = gizmo_hydro_corridor_external_csr(false);
    const bool first = before && before->num_active > 0 && !before->active_indices;
    const auto *csr = gizmo_hydro_corridor_external_csr();
    if(first && csr && csr->num_active > 0 && csr->active_indices) {
        ++nlr_corridor_first_reads[static_cast<int>(site)];
    }
    return csr;
#else
    (void)site;
    return gizmo_hydro_corridor_external_csr(need_host_rows);
#endif
}

/* ============================================================================
 * Shared NLR utility helpers (used by env-config and threshold blocks below).
 * File-scope static; TU-local linkage. Defined here so the threshold helpers
 * (which are file-scope `extern` for runner.h API) can call them.
 * ========================================================================== */

/* One-shot rank-0 warning helper.
 *
 * Cached set keyed by string CONTENT (strcmp), not pointer identity, so
 * dynamically-constructed keys dedupe correctly per distinct key rather than
 * per category. Costs a 64x192
 * BSS array (~12 KB) and an O(N) lookup per call; both fine for a warning
 * surface.
 *
 * Cap is generous (64 distinct keys); if hit, subsequent warnings are
 * silently dropped — they are diagnostics, not correctness gates. */
static void nlr_warn_once_rank0(const char *key, const char *fmt, ...)
{
    if(ThisTask != 0) return;
    static char seen[64][192];
    static int  seen_n = 0;
    for(int i = 0; i < seen_n; i++) {
        if(strcmp(seen[i], key) == 0) return;
    }
    if(seen_n < 64) {
        size_t n = strlen(key);
        if(n >= sizeof(seen[0])) n = sizeof(seen[0]) - 1;
        memcpy(seen[seen_n], key, n);
        seen[seen_n][n] = '\0';
        seen_n++;
    }
    fprintf(stderr, "[NLR env] ");
    va_list ap; va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
}

/* ============================================================================
 * Caller-side helpers (declared in runner.h).
 *
 * Out-of-line so changes to global plumbing (NumPart, P, CellP fetch site,
 * ghost-safety-factor source, etc.) are caller-invisible.
 * ========================================================================== */

/* Thin wrapper over the canonical host accessor; retained for callers
 * that already route through this name. With the per-TU AllDeviceMirror
 * scheme's device-pass-gated `#define All AllDeviceMirror`, bare `All.*`
 * in host code reads the host extern unconditionally, so this
 * indirection is no longer load-bearing — kept for stability of
 * existing call sites. */
const struct global_data_all_processes * nlr_host_all_ptr(void)
{
    return gizmo_host_all_ptr();
}

NlrCommonScalars nlr_common_scalars_from_all(void)
{
    const struct global_data_all_processes *h = nlr_host_all_ptr();
    NlrCommonScalars s;
    s.cf_atime                = h->cf_atime;
    s.cf_a2inv                = h->cf_a2inv;
    s.cf_a3inv                = h->cf_a3inv;
    s.cf_hubble_a             = h->cf_hubble_a;
    s.newton_G                = h->G;
    s.hubble                  = h->HubbleParam;
    s.comoving_integration_on = h->ComovingIntegrationOn;
    return s;
}

neighbor_loop_args nlr_default_args(void)
{
    neighbor_loop_args args;
    args.P                   = P;
    args.CellP               = (gizmo_host_all_ptr()->TotN_gas > 0) ? CellP : nullptr;
    args.num_total           = NumPart;
    args.active_list         = nullptr;       /* caller fills */
    args.num_active          = 0;             /* caller fills */
    args.active_call_slot    = nullptr;       /* the caller's list is the call's list */
    args.aux                 = nullptr;       /* caller fills */
    args.extra_ghost_record  = nullptr;
    args.ghost_safety_factor = gizmo_ghost_safety_factor();
    args.neighbor_type_mask_override = 0;      /* 0 => use Spec::neighbor_type_mask */
    args.external_csr        = nullptr;        /* nullptr => runner builds its own CSR */
    args.dispatch_override   = NlrForceMode::None; /* None => adaptive threshold */
    return args;
}

void nlr_free_active_list(int *active_list)
{
    if(active_list) myfree(active_list);
}

/* ============================================================================
 * Mode-A/B/D dispatch thresholds
 *
 * Mode-B resolution precedence (first wins):
 *   1. parameterfile NeighborLoopModeBThreshold{Sum,Max} (-1 = unset;
 *      any other value overrides, <= 0 disables Mode B)
 *   2. Spec::modeb_threshold_{sum,max} constexpr, where a Spec declares one
 *   3. the default for the loop's search mode (nlr_default_modeb_thresholds)
 *
 * Mode D, on the calls Mode B does not take, needs the summed count at or above
 * NeighborLoopModeDThresholdSum (else Mode A) and the busiest rank at or above
 * the larger of NeighborLoopModeDThresholdMax and the fewest actives one device batch
 * holds (nlr_mode_d_min_actives_per_rank; else Mode B), the latter also after every
 * iteration; unset, the pair is 0 and MODE_D_DEFAULT_RANK_BOUND.
 *
 * The thresholds are settable ONLY from the parameterfile, so the values a run
 * used are recorded in its parameter log.
 * ========================================================================== */

int gizmo_nlr_modeb_threshold_sum_for(const char *loop_name, int spec_default)
{
    (void)loop_name;
    /* Parameterfile override (the supported interface): -1 = unset -> use the
       Spec default; any other value overrides it (<= 0 disables Mode B). */
    { int p = nlr_host_all_ptr()->NeighborLoopModeBThresholdSum; if(p != -1) return p; }
    return spec_default;
}
int gizmo_nlr_modeb_threshold_max_for(const char *loop_name, int spec_default)
{
    (void)loop_name;
    /* Parameterfile override (the supported interface): -1 = unset -> use the
       Spec default; any other value overrides it (<= 0 disables Mode B). */
    { int p = nlr_host_all_ptr()->NeighborLoopModeBThresholdMax; if(p != -1) return p; }
    return spec_default;
}

bool nlr_mode_b_rule(long long sum_active, int max_active, int default_sum, int default_max)
{
    const int TS = gizmo_nlr_modeb_threshold_sum_for(nullptr, default_sum);
    const int TM = gizmo_nlr_modeb_threshold_max_for(nullptr, default_max);
    return (sum_active > 0) && (sum_active <= TS) && (max_active <= TM);
}

/* The fewest actives some rank must hold before Mode D takes a call: one device batch (the tree-walk offload count,
 * GPU_OFFLOAD_TREE_WALK: 4096 unless GPUTreeWalkOffloadMinCount or GPUTreeOffloadMinCount says otherwise).
 * When no rank holds that many the request-driven host walker is the faster path: a device batch of fewer queries loses
 * to the host per query (measured on FIRE-dwarf and fire2ics, 3-7x below 4096), and a Mode D iteration's fixed cost --
 * export walks, count exchange, termination -- is then more than Mode B's whole iteration (Poisson box, 128 ranks: the
 * remainder of a density call finishing on Mode B below this took the call from 31-38 to 21.6 ms).  The busiest rank is
 * the test, not an average, so a call whose work sits on a few ranks still gives those ranks the device.  The parameter
 * file's NeighborLoopModeDThresholdMax raises this bound for a run.  Asked when a call is routed and again after every
 * iteration of an iterative Mode D call (nlr_mode_d_feeds_device). */
static inline int nlr_mode_d_min_actives_per_rank(void) {const int one_batch = gizmo_gpu_offload_min_count(GPU_OFFLOAD_TREE_WALK); return (one_batch > 1) ? one_batch : 1;}
/* The busiest-rank bound when the parameter file leaves NeighborLoopModeDThresholdMax unset: the count from which Mode D
 * measurably beats Mode B on density.  Measured per call on Frontier, 64 GPUs (a FIRE nuclear-zoom run): Mode B / Mode D
 * 1.09 at 1e5-2e5 actives on the busiest rank (1.08 on the slowest rank), 1.4 at 2e5-3e5, 2.2-2.7 above; and on a FIRE
 * run at 128 GPUs every call Mode D lost had 4k-42k on its busiest rank.  Ties go to the device. */
static constexpr int MODE_D_DEFAULT_RANK_BOUND      = 100000;
/* Lower the default entry and continuation bounds on discrete HBM GPUs, where
 * host walks over device-resident particles cross the host-device link. Use the
 * backend's coherence property so dispatch is independent of rank-local placement. */
static constexpr int MODE_D_DEFAULT_HBM_RANK_BOUND  = 32768;
static constexpr int MODE_D_DEFAULT_CONT_RANK_BOUND = 8192;
static int g_mode_d_discrete_hbm_agreed = -1;
static bool nlr_mode_d_discrete_hbm(void)
{
    if(g_mode_d_discrete_hbm_agreed >= 0) {return g_mode_d_discrete_hbm_agreed != 0;}
    return !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent();
}
int nlr_mode_d_rank_bound(void);

/* Built-in Mode-B thresholds by search mode, used where neither the parameterfile
 * nor the Spec sets one.
 *   One-way loops: Mode B up to 64 active globally (and 64 on any rank); above
 *   that an eligible loop uses Mode D, which needs no ghost import either, once the
 *   busiest rank holds Mode D's per-rank bound (Mode B below that, while Mode B is on).
 *   Symmetric loops: Mode B up to an average of 320 active per rank, with no rank
 *   above 3200.  Measured on Frontier, Mode A's import and list build stop paying
 *   for themselves below a few hundred active per rank.  The per-rank cap is a
 *   separate, absolute guard against imbalance (ten times the 320 cutoff): a step
 *   goes to Mode A when any one rank holds more than 3200, which keeps a hot rank's
 *   request-driven walks and its export rounds bounded. */
void nlr_default_modeb_thresholds(int search_mode, int *threshold_sum, int *threshold_max)
{
    if(search_mode == MODE_B_SEARCH_SYMMETRIC) {
        const long long per_rank_average = 320, per_rank_max = 3200;
        const long long sum = per_rank_average * (long long)NTask;
        *threshold_sum = (sum > INT_MAX) ? INT_MAX : (int)sum;
        *threshold_max = (int)per_rank_max;
    } else {
        *threshold_sum = 64;
        *threshold_max = 64;
    }
}

void gizmo_nlr_report_dispatch_thresholds(void)
{
    const int local_discrete_hbm = (!gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent()) ? 1 : 0;
    int agreed_discrete_hbm = local_discrete_hbm;
    if(NTask > 1) {
        MPI_Allreduce(&local_discrete_hbm, &agreed_discrete_hbm, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    }
    g_mode_d_discrete_hbm_agreed = agreed_discrete_hbm;
    if(ThisTask != 0) return;
    int oneway_sum, oneway_max, symm_sum, symm_max, d_sum;
    nlr_default_modeb_thresholds(MODE_B_SEARCH_ONEWAY, &oneway_sum, &oneway_max);
    nlr_default_modeb_thresholds(MODE_B_SEARCH_SYMMETRIC, &symm_sum, &symm_max);
    oneway_sum = gizmo_nlr_modeb_threshold_sum_for(nullptr, oneway_sum);
    oneway_max = gizmo_nlr_modeb_threshold_max_for(nullptr, oneway_max);
    symm_sum = gizmo_nlr_modeb_threshold_sum_for(nullptr, symm_sum);
    symm_max = gizmo_nlr_modeb_threshold_max_for(nullptr, symm_max);
    gizmo_nlr_moded_thresholds(&d_sum, nullptr);
    const int rank0_d_rank_bound = nlr_mode_d_rank_bound();
    printf("Neighbor loops: Mode B at or below summed/per-rank-max active %d/%d (one-way), %d/%d (symmetric). "
           "Eligible one-way loops use Mode D with at least %d summed and the agreed minimum on the busiest rank "
           "(%d on rank 0 at startup, dispatch takes the highest bound across ranks). Mode D iterations switch to "
           "Mode B below that minimum when Mode B is enabled\n",
           oneway_sum, oneway_max, symm_sum, symm_max, d_sum, rank0_d_rank_bound);
}

void gizmo_nlr_moded_thresholds(int *threshold_sum, int *threshold_max)
{
    const int p_sum = nlr_host_all_ptr()->NeighborLoopModeDThresholdSum;
    const int p_max = nlr_host_all_ptr()->NeighborLoopModeDThresholdMax;
    /* Unset (-1): 0 summed, and MODE_D_DEFAULT_HBM_RANK_BOUND on discrete HBM GPUs
     * (MODE_D_DEFAULT_RANK_BOUND elsewhere) on the busiest rank. */
    if(threshold_sum) {*threshold_sum = (p_sum == -1) ? 0 : p_sum;}
    if(threshold_max) {
        const int coherent_hbm_bound = NTask <= 8 ? 8192 : 49152;
        const int default_bound = nlr_mode_d_discrete_hbm() ? MODE_D_DEFAULT_HBM_RANK_BOUND
            : (gizmo_particle_storage_is_device_resident() ? coherent_hbm_bound : MODE_D_DEFAULT_RANK_BOUND);
        *threshold_max = p_max != -1 ? p_max : default_bound;
    }
}


/* ============================================================================
 * NeighborLoopPlan path predicates — single source of truth keyed on path.
 *
 * New paths (future Mode C, dual-tree large-N, etc.) extend the switch
 * statements below; never add fields to NeighborLoopPlan.
 * ========================================================================== */
bool nlr_path_uses_imported_ghosts(NeighborLoopPlan::Path path)
{
    switch(path) {
        case NeighborLoopPlan::Path::ModeA_GpuNgl: return true;
        case NeighborLoopPlan::Path::ModeB_Local:  return false;
        case NeighborLoopPlan::Path::ModeB_Remote: return false;
        case NeighborLoopPlan::Path::ModeD_DeviceFused: return false;
    }
    return false;
}

/* Caller-owned ghost pool: a caller supplying external_csr owns the live
 * particle+ghost pool the CSR indexes (see the GHOST-POOL OWNERSHIP contract
 * in neighbor_loop_runner.h). The runner must not import (slot renumbering
 * would silently invalidate the CSR) and must not cleanup (the pool outlives
 * this call). Single ownership signal by design — no separate flag that
 * could be set inconsistently with external_csr. */
static inline bool nlr_caller_owns_ghost_pool(const neighbor_loop_args &args)
{
    return args.external_csr != nullptr;
}

/* The iterative form: the subgroups carry caller-built lists (all or none,
 * checked at the iterative entry, so the first subgroup answers for all). */
static inline bool nlr_subgroups_carry_caller_lists(const neighbor_loop_args_iterative &args)
{
    return args.num_subgroups > 0 && args.subgroups[0].external_csr != nullptr;
}

/* A caller that owns the ghost pool a list indexes must hand the runner a live
 * pool with its provenance, and arguments built after its import (num_total
 * spans the ghosts).  At NTask==1 there is no pool to check (imports early-out).
 * ghost_get_num_ghosts()==0 is NOT a liveness signal (also 0 for a live
 * zero-ghost pool); ghost_pool_is_live() is.  Soft stop on a violation. */
static void nlr_check_caller_owned_ghost_pool(const neighbor_loop_args &args, const char *loop_name)
{
    if(NTask <= 1) {return;}
    const char *own_err = nullptr;
    if(!ghost_pool_is_live())                 own_err = "ghost pool not live";
    else if(ghost_get_home_rank()  == nullptr ||
            ghost_get_home_index() == nullptr) own_err = "ghost provenance maps absent";
    else if(args.num_total != NumPart)         own_err = "args.num_total != NumPart (args built before caller's import?)";
    if(own_err != nullptr) {
        fprintf(stderr, "[neighbor_loop_runner rank=%d caller=%s] caller-owned ghost-pool "
                "contract violation: %s\n", ThisTask, loop_name, own_err);
        fflush(stderr);
        endrun(7313);
    }
}

bool nlr_path_uses_gpu_arena(NeighborLoopPlan::Path path)
{
    switch(path) {
        case NeighborLoopPlan::Path::ModeA_GpuNgl: return true;
        case NeighborLoopPlan::Path::ModeB_Local:  return false;
        case NeighborLoopPlan::Path::ModeB_Remote: return false;
        case NeighborLoopPlan::Path::ModeD_DeviceFused: return true;
    }
    return false;
}

bool nlr_path_permits_global_numpart_mutation(NeighborLoopPlan::Path path)
{
    switch(path) {
        case NeighborLoopPlan::Path::ModeA_GpuNgl: return true;
        case NeighborLoopPlan::Path::ModeB_Local:  return false;
        case NeighborLoopPlan::Path::ModeB_Remote: return false;
        case NeighborLoopPlan::Path::ModeD_DeviceFused: return false;
    }
    return false;
}

bool nlr_path_uses_lazy_drift(NeighborLoopPlan::Path path)
{
    switch(path) {
        case NeighborLoopPlan::Path::ModeA_GpuNgl: return false;
        case NeighborLoopPlan::Path::ModeB_Local:  return true;
        case NeighborLoopPlan::Path::ModeB_Remote: return true;
        case NeighborLoopPlan::Path::ModeD_DeviceFused: return true;
    }
    return false;
}

const char *nlr_path_label(NeighborLoopPlan::Path path)
{
    switch(path) {
        case NeighborLoopPlan::Path::ModeA_GpuNgl: return "gpu_ngl";
        case NeighborLoopPlan::Path::ModeB_Local:  return "mode_b_local";
        case NeighborLoopPlan::Path::ModeB_Remote: return "mode_b_remote";
        case NeighborLoopPlan::Path::ModeD_DeviceFused: return "mode_d_fused";
    }
    return "unknown";
}



/* ============================================================================
 * SIDX cache kind resolver (private to runner; see neighbor_loop_runner.h
 * SidxCacheKind enum doc).
 * ========================================================================== */

static gpu_spatial_index_t* nlr_resolve_sidx_cache(SidxCacheKind k,
                                                    const char *loop_name)
{
    switch(k) {
        case SidxCacheKind::AllTypes:
            return gpu_step_sidx_alltypes_ptr();
        case SidxCacheKind::GasOnly:
            return gpu_step_sidx_ptr();
        case SidxCacheKind::None:
            return nullptr;
    }
    /* Unreachable today — kept exhaustive for compiler warnings on enum
     * additions. Other kinds land alongside their first caller. */
    fprintf(stderr, "neighbor_loop_runner: SidxCacheKind=%d not implemented "
            "for loop '%s'\n",
            (int)k, loop_name ? loop_name : "?");
    fflush(stderr);
    endrun(81030);
    return nullptr;
}

/* ============================================================================
 * Mode B local self-rank helpers
 *
 * These three helpers STRUCTURALLY ENCODE the lazy-drift invariant from the
 * neighbor-loop binding contract:
 *
 *     collect_candidates_pre_drift<Spec>   — the tree walk records every
 *                                            eligible particle under the nodes
 *                                            it opens, without reading P[j]'s
 *                                            possibly-stale position
 *     drift_and_filter_candidates<Spec>    — drift_particle on every j to
 *                                            All.Ti_Current (a j already
 *                                            current returns at once), then
 *                                            keep exactly the neighbours at
 *                                            current positions
 *     evaluate_pairs_post_drift<Spec>      — calls Spec::pair_kernel via the
 *                                            same KOKKOS_INLINE_FUNCTION
 *                                            Spec::load_active /
 *                                            Spec::load_neighbor used by
 *                                            run_mode_a (host invocation here)
 *
 * Candidate sets are collected before any drift. Annotation
 * on each helper makes the ordering enforcement structural.
 *
 * Self-rank only here: candidates are local real P[] indices in
 * [0, num_local). Cross-rank peer-to-peer comes below.
 *
 * Walker buffer sized to num_local (worst-case SYMMETRIC, no h-bound
 * pre-pruning).
 * ========================================================================== */

/* Mode-B discovery-walk OpenMP threading. The self/receiver walks write into
 * disjoint per-item output slots, so they parallelize over the item index with
 * no shared writes. Threading engages only from the shared host-thread count for
 * neighbour-loop work (gizmo_host_threads_take, never a caller name); below it the
 * serial code runs verbatim (tiny-N steps pay nothing). Chunk sizes are separate
 * constants because received-query work variance differs from self-active variance. */
static constexpr int MODEB_OMP_CHUNK_ACTIVE   = 16;   /* upper cap for schedule(dynamic) chunk on self-active loops */
static inline int nlr_modeb_omp_chunk(int n, int max_chunk)
{
    const int nthr = gizmo_host_thread_count();
    if(n <= 0 || nthr <= 1 || max_chunk <= 1) {return 1;}
    const int c = n / (4 * nthr);
    if(c < 1) {return 1;}
    return (c > max_chunk) ? max_chunk : c;
}
static constexpr int MODEB_OMP_CHUNK_RECV     = 16;   /* upper cap for schedule(dynamic) chunk on received-query loops */


/* Host writeback of n evaluated actives, slots [first, first+n), from accums[0..n). A Spec whose
 * writeback touches only its own particle (nlr_spec_writeback_writes_only_own_particle) runs it on
 * several threads once there is enough work: the actives are distinct, so the writes are disjoint
 * and their order cannot change the result. Every other Spec writes back serially in active order. */
template <typename Spec>
static void nlr_apply_active_writebacks(const neighbor_loop_args& args, int first, int n,
                                        const typename Spec::AccumData *accums)
{
    OTH_HOST_ACQ_IF(n > 0 && (std::is_same_v<Spec, HydroForceSpec> || std::is_same_v<Spec, DensitySpec>));
    OTH_HOT_DEP_IF(n > 0 && (std::is_same_v<Spec, HydroForceSpec> || std::is_same_v<Spec, DensitySpec>));
    if constexpr (nlr_spec_writeback_writes_only_own_particle_v<Spec>) {
        const bool threaded = gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, n);
        (void) threaded;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
        for(int kk = 0; kk < n; kk++) {
            Spec::apply_active_writeback(args, first + kk, args.active_list[first + kk], accums[kk]);
        }
    } else {
        for(int kk = 0; kk < n; kk++) {
            Spec::apply_active_writeback(args, first + kk, args.active_list[first + kk], accums[kk]);
        }
    }
}

/* WHERE one batch of fused-walk sources runs: device, host threads, or one host
 * core. Every fused walk goes through here -- the source loop and the placement
 * decision exist once, and the five walks that use it (record and evaluate, from
 * the root and resumed from a peer's start nodes, plus the single-rank evaluator)
 * keep their own surrounding protocol and share nothing else. Adding a sixth walk
 * means calling this, not writing another loop.
 *
 * Nothing about the traversal, the leaf policy, the drift, the exchange or the
 * reply protocol varies with the choice -- only the execution space. The body is a
 * `KOKKOS_LAMBDA`, which both device compilers expand to `[=] __host__ __device__`,
 * so one body serves all three arms unchanged.
 *
 * The count is the batch's OWN source count, never a step-level or global one: a
 * rank walking ten sources of its own is a different question from the same rank
 * answering ten thousand imported ones, and on a clustered run those differ by
 * three orders of magnitude within a single call.
 *
 * CAPTURE RESIDENCE -- the one way this can go silently wrong. The body captures by
 * value, so a CallScalars, a device context or a tree view it captures lives INSIDE
 * the closure: on the host stack when called here, device-resident when copied to a
 * launch. A leaf built inside the body therefore points into whichever space is
 * executing, which is what makes all three arms correct. Every other pointer a leaf
 * holds -- particles, accumulators, the touched set, the anomaly word -- is
 * SharedSpace and valid in both. Capturing any of the first group BY REFERENCE
 * would leave a leaf pointing at a host stack object on the device arm, which is a
 * fault or a wrong answer rather than a compile error. Those captures must also
 * stay unmodified for the whole batch, and no pointer into the closure may outlive
 * the call.
 *
 * Two preconditions, both true at present call sites: any device work this batch
 * reads from has already completed (each producer fences at its own launch), and no
 * caller is already inside a parallel region. */
/* Whether nlr_walk_for_sources runs a batch of n on the device; smaller batches run on the host. */
static inline bool nlr_walk_runs_on_device(int n) {return gizmo_gpu_offload_takes(GPU_OFFLOAD_TREE_WALK, n) != 0;}

template <class F>
static inline void nlr_walk_for_sources(const char *tag, int n, F &&body)
{
    if(n <= 0) {return;}
    if(nlr_walk_runs_on_device(n)) {
        gizmo_gpu_kernel_launch(tag, n, std::forward<F>(body));
        return;
    }
    if(gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, n)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, MODEB_OMP_CHUNK_ACTIVE)
#endif
        for(int kk = 0; kk < n; kk++) {body(kk);}
        return;
    }
    for(int kk = 0; kk < n; kk++) {body(kk);}
}

/* Eval-threading policy for evaluate_pairs_post_drift. The production tree eval
 * may thread (BitwiseReadonly or EpsilonAtomic specs, i.e. any non-SerialOnly tier).
 * Passed explicitly at every call site (no default) so production vs
 * reference eval is greppable and can never be silently mis-gated. */
enum class EvalOMPPolicy { AllowProduction, ForceSerialReference };


template <typename Spec>
static void nlr_prepare_mode_b_particle_shadow(int work)
{
    if constexpr (nlr_spec_modeb_envelope_iter_cache_v<Spec>) {
        /* This cache is only for one-way, read-only iterations. A cold shadow
         * packs all local particles, while small walks can read just the rows
         * they touch. Any ready shadow is still used by the walker. */
        if(work < MODE_B_HOST_PACK_MIN_QUERIES) {return;}
    }
    host_walk_shadow_ensure_built();
}

/* Trait for fixed-radius iterative receiver-side Mode-B peer candidate caching
 * only (covers Iterative Specs with fixed radii across iterations: MechFBSpec,
 * RadFBRPSpec, StellaRadPressureSpec; does not alter raw-walk or GPU-filter eligibility). */
template <typename Spec, typename = void>
struct NlrSpecHasNoIterScratch : std::false_type {};
template <typename Spec>
struct NlrSpecHasNoIterScratch<Spec, std::void_t<typename Spec::IterScratch>>
    : std::bool_constant<std::is_same_v<typename Spec::IterScratch, NoIterScratch>> {};

template <typename Spec>
constexpr bool nlr_spec_modeb_fixed_iter_peer_cache_v =
    std::is_same_v<typename Spec::IterControl, Iterative> &&
    !nlr_spec_mode_a_rebuild_csr_every_iter_v<Spec> &&
    NlrSpecHasNoIterScratch<Spec>::value &&
    !nlr_spec_modeb_envelope_iter_cache_v<Spec>;

/* WALK-ONLY. Does NOT mutate P[].Pos/Vel — drift_particle must not be
 * called from inside this helper. (Audited 2026-05-08: walker calls only
 * force_drift_node on tree-internal nodes, which is search-side state.)
 *
 * Per-active variant: walks args.P[i].Pos at radii[aa] for each
 * aa in [0,args.num_active). Self-rank queries.
 */
template <typename Spec>
static void collect_candidates_pre_drift(const neighbor_loop_args& args,
                                          const double *radii,
                                          unsigned int neighbor_type_mask,
                                          DispatchPath backend,
                                          std::vector<std::vector<int>>& per_active_cands)
{
    /* neighbor_type_mask is an explicit caller parameter (mask-threading
     * refactor). Non-iter callers pass Spec::neighbor_type_mask (unchanged
     * behavior); iter dispatch passes sg.j_type_bitmask for per-subgroup walks. */
    const int N = args.num_active;
    const int num_local = ghost_get_num_local();
    /* Per-call ownership: each inner vector owns its capacity for the
     * duration of this call. .assign(N, {}) clobbers any stale residue
     * from a previous call. Walker-append contract: appends via
     * push_back; geometric growth handles any-size match set without
     * imposing the previous full-pool .assign(num_local, 0) cost
     * (~24 MB × N_active on fire_m11i). */
    per_active_cands.assign(N, std::vector<int>{});
    if(num_local <= 0) return;
    if(backend != DispatchPath::ModeB_HostWalker) {
        fprintf(stderr, "neighbor_loop_runner: collect_candidates_pre_drift "
                "called with non-Mode-B backend (%d) for loop '%s'\n",
                (int)backend, Spec::loop_name);
        fflush(stderr);
        endrun(81033);
        return;
    }
    if constexpr (!nlr_spec_writes_neighbour_mass<Spec>::value) {
        if(N > 0) {nlr_prepare_mode_b_particle_shadow<Spec>(N);}
    }
    const double jscale = nlr_spec_symmetric_j_radius_scale<Spec>();
    /* Thread the tree walk above the work threshold; below it stays serial. */
    const bool use_omp = (backend == DispatchPath::ModeB_HostWalker) &&
                         gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK,
                                                 (long long)N * nlr_spec_modeb_omp_work_per_active_v<Spec>);
    if(use_omp) {
        mode_b_host_walk_lease();   /* the walks below read the node arrays when the host view is absent */
        const int omp_chunk = nlr_modeb_omp_chunk(N, MODEB_OMP_CHUNK_ACTIVE);
        /* Each thread mutates only its own per_active_cands[aa] (outer vector
         * pre-sized; no shared push) and its own drift counter (diagnostic
         * only — allocated iff a counter sink was requested). */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, omp_chunk)
#endif
        for(int aa = 0; aa < N; aa++) {
            const int i = args.active_list[aa];
            const double h_q = radii[aa];
            if(h_q <= 0) continue;
            std::vector<int>& cands = per_active_cands[aa];
            cands.clear();
            if(cands.capacity() == 0) cands.reserve(64);
            double pos_arr[3] = {(double)args.P[i].Pos[0],
                                  (double)args.P[i].Pos[1],
                                  (double)args.P[i].Pos[2]};
            if constexpr (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 && Spec::search_mode == MODE_B_SEARCH_SYMMETRIC) {
                if(gizmo_particle_storage_is_device_resident()) {
                    mode_b_local_neighbor_walk_raw(pos_arr, h_q, neighbor_type_mask,
                                                   Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                   cands, jscale);
                } else {
                    mode_b_local_neighbor_walk(pos_arr, h_q, neighbor_type_mask,
                                               Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                               cands, jscale);
                }
            } else {
                mode_b_local_neighbor_walk(pos_arr, h_q, neighbor_type_mask,
                                           Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                           cands, jscale);
            }
        }
        return;
    }
    for(int aa = 0; aa < N; aa++) {
        const int i = args.active_list[aa];
        const double h_q = radii[aa];
        if(h_q <= 0) continue;
        std::vector<int>& cands = per_active_cands[aa];
        cands.clear();
        if(cands.capacity() == 0) cands.reserve(64); /* small initial; grows geometrically */
        double pos_arr[3] = {(double)args.P[i].Pos[0],
                              (double)args.P[i].Pos[1],
                              (double)args.P[i].Pos[2]};
        if constexpr (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 && Spec::search_mode == MODE_B_SEARCH_SYMMETRIC) {
            if(gizmo_particle_storage_is_device_resident()) {
                mode_b_local_neighbor_walk_raw(pos_arr, h_q, neighbor_type_mask,
                                               Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                               cands, jscale);
            } else {
                mode_b_local_neighbor_walk(pos_arr, h_q, neighbor_type_mask,
                                           Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                           cands, jscale);
            }
        } else {
            mode_b_local_neighbor_walk(pos_arr, h_q, neighbor_type_mask,
                                       Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                       cands, jscale);
        }
    }
}

/* WALK-ONLY. Peer-side variant: walks against the LOCAL pool using each
 * remote query's pos/h_search drawn from peer_actives[k].{pos,h_search}.
 * Used for queries received from other ranks via the peer-to-peer transport.
 *
 * Pulls pos/h_search directly from Spec::ActiveData fields. The current
 * convention is that every Spec exposes `pos` and `h_search` as flat
 * ActiveData fields (matches sink_env1_loop.h template). Generalizing
 * this access pattern (e.g. to a Spec::query_pos/query_h trait pair) is
 * tracked for the runner-template-hardening pass.
 */
template <typename Spec>
static void collect_candidates_for_remote_queries(
    const std::vector<typename Spec::ActiveData>& peer_actives,
    const std::vector<int>& peer_nodelist_flat,   /* K*NODELISTLENGTH; exported start-nodes per query */
    const std::vector<int>& peer_nnodes,          /* K; valid entries per query's NodeList */
    unsigned int neighbor_type_mask,
    DispatchPath backend,
    std::vector<std::vector<int>>& per_query_cands)
{
    /* neighbor_type_mask is an explicit caller parameter (mask-threading
     * refactor). Non-iter callers pass Spec::neighbor_type_mask; iter
     * dispatch passes sg.j_type_bitmask.
     *
     * ModeB_HostWalker resumes the walk from the exported NodeList
     * start-nodes (legacy mode==1). */
    const int K = (int)peer_actives.size();
    const int num_local = ghost_get_num_local();
    per_query_cands.assign(K, std::vector<int>{});
    if(num_local <= 0) return;
    if(backend != DispatchPath::ModeB_HostWalker) {
        fprintf(stderr, "neighbor_loop_runner: collect_candidates_for_remote_queries"
                " bad backend %d for loop '%s'\n", (int)backend, Spec::loop_name);
        fflush(stderr);
        endrun(81033);
        return;
    }
    if constexpr (!nlr_spec_writes_neighbour_mass<Spec>::value) {
        if(K > 0) {nlr_prepare_mode_b_particle_shadow<Spec>(K);}
    }
    const double jscale = nlr_spec_symmetric_j_radius_scale<Spec>();
    /* Thread the received-query tree walk above the work threshold; brute
     * below-threshold stays serial (byte-identical). */
    const bool use_omp = (backend == DispatchPath::ModeB_HostWalker) &&
                         gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK,
                                                 (long long)K * nlr_spec_modeb_omp_work_per_active_v<Spec>);
    if(use_omp) {
        mode_b_host_tree_ensure_for_host_fallback_if_worth((long)K);
        const int omp_chunk = nlr_modeb_omp_chunk(K, MODEB_OMP_CHUNK_RECV);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, omp_chunk)
#endif
        for(int k = 0; k < K; k++) {
            const auto& active = peer_actives[k];
            const double h_q = (double)active.h_search;
            if(h_q <= 0) continue;
            std::vector<int>& cands = per_query_cands[k];
            cands.clear();
            if(cands.capacity() == 0) cands.reserve(64);
            double pos_arr[3] = {(double)active.pos[0], (double)active.pos[1], (double)active.pos[2]};
            if(peer_nnodes[k] > 0) {
                if constexpr (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 && Spec::search_mode == MODE_B_SEARCH_SYMMETRIC) {
                    if(gizmo_particle_storage_is_device_resident()) {
                        mode_b_walk_from_start_nodes_raw(pos_arr, h_q, neighbor_type_mask,
                                                         Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                         &peer_nodelist_flat[(size_t)k * NODELISTLENGTH],
                                                         peer_nnodes[k], cands, jscale);
                    } else {
                        mode_b_walk_from_start_nodes(pos_arr, h_q, neighbor_type_mask,
                                                     Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                     &peer_nodelist_flat[(size_t)k * NODELISTLENGTH],
                                                     peer_nnodes[k], cands, jscale);
                    }
                } else {
                    mode_b_walk_from_start_nodes(pos_arr, h_q, neighbor_type_mask,
                                                 Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                 &peer_nodelist_flat[(size_t)k * NODELISTLENGTH],
                                                 peer_nnodes[k], cands, jscale);
                }
            } else {
                if constexpr (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 && Spec::search_mode == MODE_B_SEARCH_SYMMETRIC) {
                    if(gizmo_particle_storage_is_device_resident()) {
                        mode_b_local_neighbor_walk_raw(pos_arr, h_q, neighbor_type_mask,
                                                       Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                       cands, jscale);
                    } else {
                        mode_b_local_neighbor_walk(pos_arr, h_q, neighbor_type_mask,
                                                   Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                   cands, jscale);
                    }
                } else {
                    mode_b_local_neighbor_walk(pos_arr, h_q, neighbor_type_mask,
                                               Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                               cands, jscale);
                }
            }
        }
        return;
    }
    const bool serial_use_raw = (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 &&
                                 Spec::search_mode == MODE_B_SEARCH_SYMMETRIC &&
                                 gizmo_particle_storage_is_device_resident() &&
                                 !gizmo_gpu_memory_is_host_coherent());
    for(int k = 0; k < K; k++) {
        const auto& active = peer_actives[k];
        const double h_q = (double)active.h_search;
        if(h_q <= 0) continue;
        std::vector<int>& cands = per_query_cands[k];
        cands.clear();
        if(cands.capacity() == 0) cands.reserve(64);
        double pos_arr[3] = {(double)active.pos[0], (double)active.pos[1], (double)active.pos[2]};
        if(peer_nnodes[k] > 0) {
            /* Targeted query: bounded resume from the exported start-nodes. */
            if(serial_use_raw) {
                mode_b_walk_from_start_nodes_raw(pos_arr, h_q, neighbor_type_mask,
                                                 Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                 &peer_nodelist_flat[(size_t)k * NODELISTLENGTH],
                                                 peer_nnodes[k], cands, jscale);
            } else {
                mode_b_walk_from_start_nodes(pos_arr, h_q, neighbor_type_mask,
                                             Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                             &peer_nodelist_flat[(size_t)k * NODELISTLENGTH],
                                             peer_nnodes[k], cands, jscale);
            }
        } else {
            /* Broadcast query (n_nodes==0): the sender took the broadcast
             * path (uncovered radius policy) — full local
             * walk from root (the prior broadcast behavior). */
            if(serial_use_raw) {
                mode_b_local_neighbor_walk_raw(pos_arr, h_q, neighbor_type_mask,
                                               Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                               cands, jscale);
            } else {
                mode_b_local_neighbor_walk(pos_arr, h_q, neighbor_type_mask,
                                            Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                            cands, jscale);
            }
        }
    }
}

/* Drift each query's walk candidates to the current time and keep exactly its neighbours at their
 * current positions (mode_b_drift_and_filter_candidates).  query_at(aa, pos, h_q) must give the query
 * that list was walked with; every query is read before any candidate is drifted, since a query's own
 * particle may be another query's candidate.  Serial, as drift_particle requires; drift_particle
 * returns at once for a particle already current, so one reached by several queries is drifted once.
 * It runs only after every walk has finished (the walks' OpenMP loop ends in its barrier), so no particle
 * is drifted while a walk reads its clock and position -- which is why the walker's leaf reads them
 * plainly.  Drifting candidates while walks are still running would need deduplication across threads
 * and a synchronised clock and position, not just a different load in the leaf. */
template <typename Spec, typename QueryAt>
static void drift_and_filter_candidates(std::vector<std::vector<int>>& per_active_cands,
                                        unsigned int neighbor_type_mask,
                                        QueryAt query_at)
{
    const double jscale = nlr_spec_symmetric_j_radius_scale<Spec>();
    const size_t n_queries = per_active_cands.size();
    std::vector<double> queries(4 * n_queries);   /* pos[3], h_q per query */
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_queries))
#endif
    for(size_t aa = 0; aa < n_queries; aa++) {
        if(per_active_cands[aa].empty()) continue;
        query_at((int)aa, &queries[4 * aa], queries[4 * aa + 3]);
    }
    if constexpr (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 && Spec::search_mode == MODE_B_SEARCH_SYMMETRIC) {
        if(gizmo_particle_storage_is_device_resident()) {
            size_t total_raw = 0;
            std::vector<int> raw_off(n_queries + 1, 0), raw;
            for(size_t aa = 0; aa < n_queries; aa++) {
                total_raw += per_active_cands[aa].size();
                if(total_raw > (size_t)INT_MAX) break;
                raw_off[aa + 1] = (int)total_raw;
            }
            const size_t min_raw = mode_b_gpu_filter_min_raw();
            if(total_raw == (size_t)raw_off.back() && total_raw >= min_raw) {
                raw.reserve(total_raw);
                for(const auto& row : per_active_cands) raw.insert(raw.end(), row.begin(), row.end());
                std::vector<ModeBDeviceQuery> q(n_queries);
                for(size_t aa = 0; aa < n_queries; aa++) {
                    q[aa].pos[0] = queries[4 * aa + 0]; q[aa].pos[1] = queries[4 * aa + 1];
                    q[aa].pos[2] = queries[4 * aa + 2]; q[aa].h_search = queries[4 * aa + 3];
                }
                std::vector<int> filtered_off, filtered;
                if(mode_b_gpu_filter_drift_filter(q.data(), (int)n_queries, raw_off.data(), raw.data(),
                                                  total_raw, neighbor_type_mask, Spec::search_mode,
                                                  nlr_spec_modeb_sym_step_cache_policy_v<Spec>, jscale,
                                                  filtered_off, filtered)) {
                    for(size_t aa = 0; aa < n_queries; aa++) {
                        per_active_cands[aa].assign(filtered.begin() + filtered_off[aa],
                                                   filtered.begin() + filtered_off[aa + 1]);
                    }
                    return;
                }
            }
        }
    }
    mode_b_drift_and_filter_candidates_batch(queries.data(), n_queries, neighbor_type_mask,
                                             Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>, jscale,
                                             per_active_cands);
}

/* Optional Spec opt-in for Mode-B raw-leaf GPU filtering & device pair evaluation
 * (evaluate_pairs_mode_b_device / evaluate_pairs_mode_b_device_fused) and runtime
 * predicate (e.g. SinkFeedSpec under SINGLE_STAR_MERGE_AWAY_CLOSE_BINARIES,
 * DensitySpec gas_mirror==nullptr). */
template <typename Spec, typename = void>
struct NlrSpecModeBRawGpuFilterSupported : std::false_type {};
template <typename Spec>
struct NlrSpecModeBRawGpuFilterSupported<Spec, std::void_t<decltype(Spec::mode_b_raw_gpu_filter_supported)>>
    : std::integral_constant<bool, Spec::mode_b_raw_gpu_filter_supported> {};
template <typename Spec>
constexpr bool nlr_spec_modeb_raw_gpu_filter_v =
    NlrSpecModeBRawGpuFilterSupported<Spec>::value ||
    (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 && Spec::search_mode == MODE_B_SEARCH_SYMMETRIC);

template <typename Spec, typename = void>
struct NlrSpecModeBDeviceEvalSupported : std::false_type {};
template <typename Spec>
struct NlrSpecModeBDeviceEvalSupported<Spec, std::void_t<decltype(Spec::mode_b_device_eval_supported)>>
    : std::integral_constant<bool, Spec::mode_b_device_eval_supported> {};
template <typename Spec>
constexpr bool nlr_spec_mode_b_device_eval_supported_v = NlrSpecModeBDeviceEvalSupported<Spec>::value;

/* Separate opt-in for specs that want ONLY the 1-fence discrete-HBM fused filter+drift+eval
 * path (e.g. DensitySpec) without enabling standalone post-host-drift evaluate_pairs_mode_b_device. */
template <typename Spec, typename = void>
struct NlrSpecModeBFusedGpuEvalSupported : std::false_type {};
template <typename Spec>
struct NlrSpecModeBFusedGpuEvalSupported<Spec, std::void_t<decltype(Spec::mode_b_fused_gpu_eval_supported)>>
    : std::integral_constant<bool, Spec::mode_b_fused_gpu_eval_supported> {};
template <typename Spec>
constexpr bool nlr_spec_mode_b_fused_gpu_eval_supported_v = NlrSpecModeBFusedGpuEvalSupported<Spec>::value;

template <typename Spec>
constexpr bool nlr_spec_modeb_fused_filter_eval_eligible_v =
    nlr_spec_modeb_raw_gpu_filter_v<Spec> &&
    Spec::write_pattern == WritePattern::ActiveReduceOnly &&
    nlr_spec_modeb_eval_omp<Spec>() != ModeBEvalOMP::SerialOnly &&
    sizeof(typename Spec::AccumData) <= 512u &&
    (nlr_spec_mode_b_device_eval_supported_v<Spec> ||
     nlr_spec_mode_b_fused_gpu_eval_supported_v<Spec> ||
     (!nlr_spec_writes_neighbour_motion_v<Spec> &&
      nlr_mode_a_pair_policy<Spec>() != ModeAPairAssignment::RowSerial &&
      !nlr_spec_has_bind_active_to_eval_context_v<Spec> &&
      nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 &&
      Spec::search_mode == MODE_B_SEARCH_SYMMETRIC));

template <typename Spec>
static inline int nlr_spec_modeb_fused_min_n(void)
{
    /* RowSerial / light one-way specs (DensitySpec) require >=256 active queries (4+ full
     * 64-lane wavefronts) to beat Zen3 L3 OpenMP and keep tiny-N (<=1k) steps zero-launch
     * on CPU. Heavy symmetric specs (Sink*) use team-per-query parallelism down to N=1. */
    return (nlr_spec_modeb_omp_work_per_active_v<Spec> < 64) ? 256 : 1;
}

template <typename Spec>
static inline size_t nlr_spec_modeb_fused_min_raw(void)
{
    return (nlr_spec_modeb_omp_work_per_active_v<Spec> < 64) ? 4096u : mode_b_gpu_filter_min_raw();
}

template <typename Spec, typename DeviceCtx, typename = void>
struct NlrSpecHasModeBDeviceEvalAllowed : std::false_type {};
template <typename Spec, typename DeviceCtx>
struct NlrSpecHasModeBDeviceEvalAllowed<
    Spec, DeviceCtx,
    std::void_t<decltype(Spec::mode_b_device_eval_allowed(std::declval<const DeviceCtx&>()))>>
    : std::true_type {};

template <typename Spec, typename DeviceCtx>
static inline bool nlr_spec_mode_b_device_eval_allowed(const DeviceCtx& ctx)
{
    if constexpr (NlrSpecHasModeBDeviceEvalAllowed<Spec, DeviceCtx>::value) {
        return Spec::mode_b_device_eval_allowed(ctx);
    } else {
        (void)ctx;
        return true;
    }
}

/* Whether a multi-rank Mode D call (or fused Mode-B local-epoch epilogue) of this loop iterates on
 * the device: its after_iter has the device entry point (Spec::after_iter_device, called with
 * NlrDeviceIterContext), and it declares no host step that runs after every iteration over the whole
 * active set (after_iter_global). */
template <typename Spec, typename = void>
struct nlr_spec_has_after_iter_device : std::false_type {};
template <typename Spec>
struct nlr_spec_has_after_iter_device<Spec, std::void_t<decltype(&Spec::after_iter_device)>> : std::true_type {};
template <typename Spec>
constexpr bool nlr_mode_d_iterates_on_device_v =
    nlr_spec_has_after_iter_device<Spec>::value && !nlr_spec_has_after_iter_global_v<Spec>;

/* Opt in only when advancing a slot changes no inputs to another slot or to the walk.
 * Host epochs use each slot's logical iteration and device epochs may replay the
 * after_iter hook from its saved scratch and radius. */
template <typename Spec, typename = void>
struct nlr_local_epochs : std::false_type {};
template <typename Spec>
struct nlr_local_epochs<Spec, std::void_t<decltype(Spec::independent_local_epochs)>>
    : std::bool_constant<Spec::independent_local_epochs> {};

template <typename Spec, typename = void>
struct nlr_spec_iter_scratch_or_dummy { using type = int; };
template <typename Spec>
struct nlr_spec_iter_scratch_or_dummy<Spec, std::void_t<typename Spec::IterScratch>> {
    using type = typename Spec::IterScratch;
};

template <typename Spec>
constexpr bool nlr_spec_modeb_fused_local_epoch_eligible_v =
    nlr_spec_modeb_fused_filter_eval_eligible_v<Spec> &&
    nlr_local_epochs<Spec>::value &&
    nlr_mode_d_iterates_on_device_v<Spec> &&
    !nlr_spec_has_is_active_for_iter_v<Spec> &&
    !nlr_spec_writes_neighbour_motion_v<Spec> &&
    std::is_same_v<typename Spec::ScatterData, NoScatter> &&
    ((nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::RowSerial) ||
     (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly));

/* Per-subgroup slot-indexed handoff between run_neighbor_loop_iterative and
 * mode_b_remote_evaluate_into_buffer for Wave 77W fused GPU local-epoch epilogue.
 * Stays empty (zero allocation/touch) on tiny-N steps below nlr_spec_modeb_fused_min_n<Spec>(). */
template <typename Spec>
struct ModeBFusedLocalEpochSlotState {
    using IterScratch = typename nlr_spec_iter_scratch_or_dummy<Spec>::type;
    std::vector<unsigned char> done;
    std::vector<int>           next_iter;
    double                    *slot_radii    = nullptr;
    IterScratch               *slot_scratch  = nullptr;
    int                        num_slots     = 0;
    int                        iter_index    = 0;
    int                        this_task     = 0;
    integertime                ti_current    = 0;
    int                        stop_code     = 0;
    int                        stop_particle = -1;
    bool                       any_done      = false;

    void reset_for_iter(int iter) {
        if(any_done) {
            std::fill(done.begin(), done.end(), (unsigned char)0u);
            any_done = false;
        }
        iter_index    = iter;
        stop_code     = 0;
        stop_particle = -1;
    }
};

/* Compact per-miss [0 .. n_miss) host buffers transferred H2D/D2H behind the exact same
 * single fence inside evaluate_pairs_mode_b_device_fused. */
template <typename Spec>
struct ModeBFusedLocalEpochKernelIO {
    using IterScratch = typename nlr_spec_iter_scratch_or_dummy<Spec>::type;
    const int           *particle_idx   = nullptr;
    const int           *call_slot      = nullptr;
    const unsigned char *is_interior    = nullptr;
    const double        *cached_radius  = nullptr;
    const double        *cached_pos     = nullptr; /* [3 * n_miss] when check_pos is true */
    double              *radii          = nullptr; /* in/out */
    IterScratch         *scratch        = nullptr; /* in/out */
    int                 *next_iter      = nullptr; /* out (valid iff done[mi] != 0) */
    unsigned char       *done           = nullptr; /* out (zeroed before launch) */
    int                  iter_index     = 0;
    int                  this_task      = 0;
    integertime          ti_current     = 0;
    bool                 envelope_mode  = false;
    bool                 check_pos      = false;
    int                  stop_code      = 0;
    int                  stop_particle  = -1;
};

/* Persistent grow-only device scratch pool for evaluate_pairs_mode_b_device(),
 * eliminating per-call cudaMalloc/cudaFree across thousands of tiny/medium Mode-B steps.
 * Trimmed in nlr_mode_a_hbm_mirror_trim_if_idle() and released in
 * nlr_mode_b_neighbor_cache_release(). */
struct ModeBDeviceEvalPool {
    static constexpr size_t kRetainCapBytes    = 32ULL * 1024ULL * 1024ULL;
    static constexpr size_t kRetainPinCapBytes = 16ULL * 1024ULL * 1024ULL;
    void  *buf = nullptr;
    size_t cap = 0;
    bool   in_use = false;
    void  *h_pin = nullptr;
    size_t h_pin_cap = 0;
    bool   h_pin_in_use = false;

    static size_t align256(size_t n) { return (n + 255u) & ~((size_t)255u); }

    void *acquire(size_t need_bytes, bool &from_pool)
    {
        from_pool = false;
        if(need_bytes == 0) {return nullptr;}
        if(!in_use && need_bytes <= kRetainCapBytes) {
            if(need_bytes > cap || !buf) {
                if(buf) {
                    Kokkos::fence("modeb_eval_pool_grow");
                    gizmo_gpu_free_device(buf);
                    buf = nullptr;
                    cap = 0;
                }
                size_t alloc_b = (need_bytes < (256u << 10)) ? (256u << 10) : (need_bytes + (need_bytes >> 1));
                if(alloc_b > kRetainCapBytes) {alloc_b = kRetainCapBytes;}
                buf = gizmo_gpu_alloc_device(alloc_b, "modeb_pair_eval_pool");
                if(buf) {cap = alloc_b;}
            }
            if(buf && cap >= need_bytes) {
                from_pool = true;
                return buf;
            }
        }
        return gizmo_gpu_alloc_device(need_bytes, "modeb_pair_eval_tmp");
    }

    void *acquire_pinned(size_t need_bytes, bool &from_pool)
    {
        from_pool = false;
        if(need_bytes == 0) {return nullptr;}
        if(!h_pin_in_use && need_bytes <= kRetainPinCapBytes) {
            if(need_bytes > h_pin_cap || !h_pin) {
                if(h_pin) {
                    Kokkos::fence("modeb_eval_pin_grow");
                    gizmo_gpu_free_pinned_host(h_pin);
                    h_pin = nullptr;
                    h_pin_cap = 0;
                }
                size_t alloc_b = (need_bytes < (256u << 10)) ? (256u << 10) : (need_bytes + (need_bytes >> 1));
                if(alloc_b > kRetainPinCapBytes) {alloc_b = kRetainPinCapBytes;}
                h_pin = gizmo_gpu_alloc_pinned_host(alloc_b, "modeb_pair_eval_pin");
                if(h_pin) {h_pin_cap = alloc_b;}
            }
            if(h_pin && h_pin_cap >= need_bytes) {
                from_pool = true;
                return h_pin;
            }
        }
        return gizmo_gpu_alloc_pinned_host(need_bytes, "modeb_pair_eval_pin_tmp");
    }

    int trim_if_idle()
    {
        int trimmed = 0;
        if(!in_use && buf) {
            Kokkos::fence("modeb_eval_pool_trim");
            gizmo_gpu_free_device(buf);
            buf = nullptr;
            cap = 0;
            trimmed = 1;
        }
        if(!h_pin_in_use && h_pin) {
            if(!trimmed) {Kokkos::fence("modeb_eval_pin_trim");}
            gizmo_gpu_free_pinned_host(h_pin);
            h_pin = nullptr;
            h_pin_cap = 0;
            trimmed = 1;
        }
        return trimmed;
    }

    void release()
    {
        if(buf || h_pin) {
            Kokkos::fence("modeb_eval_pool_release");
        }
        if(buf) {
            gizmo_gpu_free_device(buf);
            buf = nullptr;
            cap = 0;
        }
        if(h_pin) {
            gizmo_gpu_free_pinned_host(h_pin);
            h_pin = nullptr;
            h_pin_cap = 0;
        }
        in_use = false;
        h_pin_in_use = false;
    }
};

static ModeBDeviceEvalPool g_mode_b_eval_pool;

enum class ModeBRowStorage : uint8_t { Missing, HostRows, DeviceRows };

struct ModeBNativePairRow {
    int offset = 0;
    int length = 0;
    int cache_offset = -1;
    ModeBRowStorage storage = ModeBRowStorage::HostRows;
    ModeBDeviceQuery filter_query{};
};

struct ModeBNativePairRows {
    const ModeBNativePairRow *rows = nullptr;
    const int *staged_ids = nullptr;
    int *retained_ids = nullptr;
    unsigned char *retained_keep = nullptr;
    unsigned int type_mask = 0;
    int search_mode = MODE_B_SEARCH_ONEWAY;
    mode_b_radius_policy_t radius_policy = MODE_B_RADIUS_DEFAULT;
    double jscale = 1.0;

    KOKKOS_INLINE_FUNCTION
    int candidate(int row, int entry) const {
        const auto &span = rows[row];
        return span.storage == ModeBRowStorage::DeviceRows
            ? retained_ids[span.offset + entry] : staged_ids[span.offset + entry];
    }

    KOKKOS_INLINE_FUNCTION
    bool accept(int row, int entry, int particle, const struct particle_data *particles) const {
        const auto &span = rows[row];
        if(span.storage == ModeBRowStorage::DeviceRows) {return retained_keep[span.offset + entry] != 0;}
        const auto &neighbor = particles[particle];
        const int type = neighbor.Type;
        bool keep = type >= 0 && type < 32 && (type_mask & (1u << type)) && neighbor.Mass > 0;
        if(keep) {
            const double reach = search_mode == MODE_B_SEARCH_SYMMETRIC
                ? nlr_particle_symmetric_radius(neighbor, radius_policy) * jscale : 0.0;
            keep = gx_pair_accept_wrap_and_test((double)neighbor.Pos[0] - span.filter_query.pos[0],
                                                (double)neighbor.Pos[1] - span.filter_query.pos[1],
                                                (double)neighbor.Pos[2] - span.filter_query.pos[2],
                                                span.filter_query.h_search, reach, search_mode) != 0;
        }
        if(span.cache_offset >= 0) {
            retained_ids[span.cache_offset + entry] = particle;
            retained_keep[span.cache_offset + entry] = (unsigned char)keep;
        }
        return keep;
    }
};

struct ModeBNoNativeRows {};

/* Foreign entries are read-only snapshots, never local P[] indices. Missing
 * capability defaults to false. Any Spec opting in must provide a cached loader
 * with provenance-only neighbor_index and no hidden locally indexed reads,
 * under the existing independent one-way NoScatter local-epoch contract. */
template<typename Spec, typename = void>
struct ModeBForeignDensityEligible : std::false_type {};
template<typename Spec>
struct ModeBForeignDensityEligible<Spec, std::void_t<typename Spec::ModeBCacheEntry,
    decltype(Spec::mode_b_foreign_entries_readonly)>>
    : std::bool_constant<Spec::mode_b_foreign_entries_readonly &&
        nlr_spec_modeb_fused_local_epoch_eligible_v<Spec> &&
        Spec::search_mode == MODE_B_SEARCH_ONEWAY &&
        Spec::radius_policy == MODE_B_RADIUS_DEFAULT &&
        Spec::write_pattern == WritePattern::ActiveReduceOnly &&
        !Spec::uses_ghost_writeback && !Spec::uses_ghost_write_detector> {};

struct ModeBForeignDensityRun {
    int entry_offset = 0, entry_count = 0;
    int scalar_index = -1; /* -1: Entry run; >=0: current-iteration Scalar partial */
    int owner_rank = -1, owner_num_local = 0, query_ordinal = -1;
    uint64_t owner_layout_generation = 0; /* wire-validated owner stamp */
};
struct ModeBForeignDensityRow {
    int run_offset = 0, run_count = 0;
    int expected_chunks = 0, complete_chunks = 0, call_slot = -1;
    uint64_t call_token = 0;
    double covered_radius = 0.0, pos[3] = {};
};

template<typename Spec, bool = ModeBForeignDensityEligible<Spec>::value>
struct ModeBForeignDensityHost {};
template<typename Spec>
struct ModeBForeignDensityHost<Spec, true> {
    using Entry = typename Spec::ModeBCacheEntry;
    const std::vector<Entry> *entries = nullptr;
    const std::vector<typename Spec::AccumData> *scalar_accums = nullptr;
    const std::vector<int> *owner_indices = nullptr;
    const std::vector<ModeBForeignDensityRun> *runs = nullptr;
    const std::vector<ModeBForeignDensityRow> *rows = nullptr;
    uint64_t call_token = 0, local_layout_generation = 0;
    integertime ti_current = -1;
};

template<typename Spec, bool = ModeBForeignDensityEligible<Spec>::value>
struct ModeBForeignDensityDevice {};
template<typename Spec>
struct ModeBForeignDensityDevice<Spec, true> {
    using Entry = typename Spec::ModeBCacheEntry;
    const Entry *entries = nullptr;
    const typename Spec::AccumData *scalar_accums = nullptr;
    const int *owner_indices = nullptr;
    const ModeBForeignDensityRun *runs = nullptr;
    const ModeBForeignDensityRow *rows = nullptr;
};

/* Owner emits EVERY conservative raw-row occurrence; cardinality is known
 * from row.length before enqueue. False positives remain for SAME pair body.
 * Packet caps must use sizeof(Packed), not sizeof(Entry). */
/* Reuse the wire codec's actual typed object; no lookalike layout/memcpy cast. */
struct ModeBForeignOwnerPackRow { int output_offset = -1; }; /* -1: Scalar */

template<typename Spec, bool = ModeBForeignDensityEligible<Spec>::value>
struct ModeBForeignOwnerHost {};
template<typename Spec>
struct ModeBForeignOwnerHost<Spec, true> {
    using Packed = NlrModeBForeignEntry<typename Spec::ModeBCacheEntry>;
    const std::vector<ModeBForeignOwnerPackRow> *rows = nullptr;
    Packed *output = nullptr; /* caller-owned, preallocated, survives completion */
    size_t output_capacity = 0; /* Packed objects, not bytes */
};
template<typename Spec, bool = ModeBForeignDensityEligible<Spec>::value>
struct ModeBForeignOwnerDevice {};
template<typename Spec>
struct ModeBForeignOwnerDevice<Spec, true> {
    using Packed = NlrModeBForeignEntry<typename Spec::ModeBCacheEntry>;
    const ModeBForeignOwnerPackRow *rows = nullptr;
    Packed *output = nullptr;
};

template<typename Spec>
KOKKOS_INLINE_FUNCTION
static bool mode_b_owner_packs_row(const ModeBForeignOwnerDevice<Spec> &pack, int row)
{
    if constexpr (ModeBForeignDensityEligible<Spec>::value) {
        return pack.rows && pack.rows[row].output_offset >= 0;
    }
    return false;
}

/* Preserve local partial first, then original owner/query run order. Each run
 * has its own zero/merge identity, just like the original accumulator reply.
 * The cached loader records owner-local j only as diagnostic provenance; it
 * NEVER loads local P[j], local CellP[j], or the native local-ID accept mask.
 * Density's SAME pair body performs true-h/mass/gas/wind/periodic acceptance. */
template<typename Spec, typename DeviceCtx>
KOKKOS_INLINE_FUNCTION
static void mode_b_add_foreign_density_runs(const ModeBForeignDensityDevice<Spec> &foreign,
    int row, const DeviceCtx &ctx, const typename Spec::ActiveData &active,
    typename Spec::AccumData &accum, const typename Spec::CallScalars &cs)
{
    if constexpr (ModeBForeignDensityEligible<Spec>::value) {
        if(!foreign.rows) {return;}
        const auto &span = foreign.rows[row];
        for(int rr = 0; rr < span.run_count; ++rr) {
            const auto &run = foreign.runs[span.run_offset + rr];
            if(run.scalar_index >= 0) {
                Spec::merge_accum(accum, foreign.scalar_accums[run.scalar_index]);
                continue;
            }
            typename Spec::AccumData partial;
            Spec::zero_accum(partial);
            typename Spec::ScatterData scatter{};
            for(int k = 0; k < run.entry_count; ++k) {
                const int entry = run.entry_offset + k;
                auto neighbor = Spec::load_neighbor_cached(ctx, foreign.owner_indices[entry], foreign.entries[entry]);
                Spec::pair_kernel(active, neighbor, partial, scatter, cs);
            }
            Spec::merge_accum(accum, partial);
        }
    }
}

/* After the existing canonical drift, use the SAME pack/accept contracts.
 * accept writes retained IDs/keep for HostRows, but never drops raw outputs.
 * No count reduction/readback/scan and no per-Newton controller. */
template<typename Spec, typename DeviceCtx>
struct ModeBForeignOwnerPackKernel {
    using Policy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
    DeviceCtx ctx{};
    ModeBNativePairRows native{};
    ModeBForeignOwnerDevice<Spec> pack{};

    KOKKOS_INLINE_FUNCTION
    void operator()(const typename Policy::member_type &team) const {
        const int row = team.league_rank();
        if(!mode_b_owner_packs_row<Spec>(pack, row)) {return;}
        const int offset = pack.rows[row].output_offset;
        for(int k = team.team_rank(); k < native.rows[row].length; k += team.team_size()) {
            const int j = native.candidate(row, k);
            (void)native.accept(row, k, j, ctx.P);
            typename ModeBForeignOwnerDevice<Spec>::Packed value{};
            Spec::pack_mode_b_cache_entry(ctx, j, value.value);
            value.owner_index = j;
            pack.output[offset + k] = value;
        }
    }
};

template<typename Spec, typename DeviceCtx>
static void launch_modeb_foreign_owner_pack_kernel(const Kokkos::DefaultExecutionSpace &exec,
    DeviceCtx ctx, const ModeBNativePairRows &native, const ModeBForeignOwnerDevice<Spec> &pack,
    int n, int admitted_width)
{
    if constexpr (ModeBForeignDensityEligible<Spec>::value) {
        /* Width was probed for THIS functor before enqueue; no late query/fallback. */
        using Kernel = ModeBForeignOwnerPackKernel<Spec, DeviceCtx>;
        ctx.host_only = 0;
        const Kernel kernel{ctx, native, pack};
        Kokkos::parallel_for("modeb_pack_foreign_entries",
            typename Kernel::Policy(exec, n, admitted_width, 1), kernel);
    }
}

/* Shared Mode-B flat-scratch device pair-eval kernel dispatcher used by both
 * evaluate_pairs_mode_b_device (CheckHeader=false) and evaluate_pairs_mode_b_device_fused
 * (CheckHeader=true, which aborts cleanly before dereferencing d_off/d_cands if the
 * preceding async filter/drift kernels recorded a sentinel header error). */
template <typename Spec, typename DeviceCtx, bool CheckHeader, bool NativeRows = false>
static void launch_modeb_pair_eval_kernel(const Kokkos::DefaultExecutionSpace& exec,
                                          DeviceCtx dctx,
                                          const typename Spec::ActiveData *d_active_ptr,
                                          const int *d_off_ptr,
                                          const int *d_cands_ptr,
                                          typename Spec::AccumData *d_out_ptr,
                                          typename Spec::AccumData *d_scratch_ptr,
                                          const int *d_hdr_ptr,
                                          size_t n_raw_v,
                                          int N,
                                          const typename Spec::CallScalars& cs,
                                          std::conditional_t<NativeRows, ModeBNativePairRows, ModeBNoNativeRows> native = {},
                                          ModeBForeignOwnerDevice<Spec> owner_pack = {})
{
    using Exec         = Kokkos::DefaultExecutionSpace;
    using ActiveData   = typename Spec::ActiveData;
    using AccumData    = typename Spec::AccumData;
    using NeighborData = typename Spec::NeighborData;
    using ScatterData  = typename Spec::ScatterData;
    constexpr bool use_row_serial =
        (nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::RowSerial) ||
        (!NativeRows && nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly);
    dctx.host_only = 0;
    const struct GxMotionTargetSet targets = gx_motion_target_view();
    if constexpr (use_row_serial) {
#if defined(KOKKOS_ENABLE_HIP)
        using ModeBSerialPol = std::conditional_t<
            (CheckHeader && sizeof(AccumData) > 128u),
            Kokkos::RangePolicy<Exec, Kokkos::IndexType<int>, Kokkos::LaunchBounds<64, 1>>,
            Kokkos::RangePolicy<Exec, Kokkos::IndexType<int>>>;
#else
        using ModeBSerialPol = Kokkos::RangePolicy<Exec, Kokkos::IndexType<int>>;
#endif
        const char *label = NativeRows ? "modeb_pair_native_serial"
            : (CheckHeader ? "modeb_pair_fused_serial" : "modeb_pair_flat_serial");
        Kokkos::parallel_for(label, ModeBSerialPol(exec, 0, N),
            KOKKOS_LAMBDA(const int aa) {
                if constexpr (CheckHeader) {
                    const int n_st  = d_hdr_ptr[0];
                    const int n_out = d_hdr_ptr[1];
                    const int oob   = d_hdr_ptr[3];
                    if(oob != 0 || n_st < 0 || (size_t)n_st > n_raw_v || n_out < 0 || (size_t)n_out > n_raw_v) {
                        return;
                    }
                }
                if(mode_b_owner_packs_row<Spec>(owner_pack, aa)) {return;}
                AccumData local;
                Spec::zero_accum(local);
                ActiveData a = d_active_ptr[aa];
                (void)dctx;
                (void)targets;
                if constexpr (nlr_spec_has_bind_active_to_eval_context_v<Spec>) {
                    Spec::bind_active_to_eval_context(dctx, a);
                }
                ScatterData scatter{};
                int lo, hi;
                if constexpr (NativeRows) {lo = 0; hi = native.rows[aa].length;}
                else {lo = d_off_ptr[aa]; hi = d_off_ptr[aa + 1];}
                for(int k = lo; k < hi; k++) {
                    int j;
                    if constexpr (NativeRows) {
                        j = native.candidate(aa, (int)k);
                        if(!native.accept(aa, (int)k, j, dctx.P)) {continue;}
                    } else {j = d_cands_ptr[k];}
                    if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {
                        gx_motion_target_mark(targets, j);
                    }
                    IdentitySidecar id{};
                    NeighborData nb = Spec::load_neighbor(dctx, j, id, a);
                    Spec::pair_kernel(a, nb, local, scatter, cs);
                }
                d_out_ptr[aa] = local;
            });
    } else {
#if defined(KOKKOS_ENABLE_HIP)
        /* Cap max threads/block to 64 (MinBlocks=1) on HIP so heavy Mode-B team
         * pair kernels (MechFBSpec, SinkSwkSpec) use the full VGPR+AGPR register
         * file instead of spilling >595 B/lane into HSA scratch. */
        using ModeBTeamPolicy = Kokkos::TeamPolicy<Exec, Kokkos::LaunchBounds<64, 1>>;
#else
        using ModeBTeamPolicy = Kokkos::TeamPolicy<Exec>;
#endif
        const char *label = NativeRows ? "modeb_pair_native_team"
            : (CheckHeader ? "modeb_pair_fused_team" : "modeb_pair_flat_team");
        ModeBTeamPolicy policy(exec, N, 32);
        Kokkos::parallel_for(label, policy,
            KOKKOS_LAMBDA(const typename ModeBTeamPolicy::member_type& team) {
                if constexpr (CheckHeader) {
                    const int n_st  = d_hdr_ptr[0];
                    const int n_out = d_hdr_ptr[1];
                    const int oob   = d_hdr_ptr[3];
                    if(oob != 0 || n_st < 0 || (size_t)n_st > n_raw_v || n_out < 0 || (size_t)n_out > n_raw_v) {
                        return;
                    }
                }
                const int aa = team.league_rank();
                const int lane = team.team_rank();
                /* Uniform across this team, before any barrier/scratch use. */
                if(mode_b_owner_packs_row<Spec>(owner_pack, aa)) {return;}
                ActiveData a = d_active_ptr[aa];
                (void)dctx;
                (void)targets;
                if constexpr (nlr_spec_has_bind_active_to_eval_context_v<Spec>) {
                    Spec::bind_active_to_eval_context(dctx, a);
                }
                ScatterData scatter{};
                long long lo, hi;
                if constexpr (NativeRows) {lo = 0; hi = native.rows[aa].length;}
                else {lo = (long long)d_off_ptr[aa]; hi = (long long)d_off_ptr[aa + 1];}
                auto eval_lane = [&](AccumData &local) {
                    Spec::zero_accum(local);
                    for(long long k = lo + (long long)lane; k < hi; k += 32LL) {
                        int j;
                        if constexpr (NativeRows) {
                            j = native.candidate(aa, (int)k);
                            if(!native.accept(aa, (int)k, j, dctx.P)) {continue;}
                        } else {j = d_cands_ptr[k];}
                        if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {
                            gx_motion_target_mark(targets, j);
                        }
                        IdentitySidecar id{};
                        NeighborData nb = Spec::load_neighbor(dctx, j, id, a);
                        Spec::pair_kernel(a, nb, local, scatter, cs);
                    }
                };
                /* Keep small accumulators in per-lane registers (<=32 32-bit VGPRs) to avoid
                 * HBM scratch RMWs per neighbor, while larger accumulators accumulate in HBM
                 * scratch directly so heavy pair kernels do not spill into HSA private scratch. */
                constexpr size_t kModeBTeamRegAccumMaxBytes = 128u;
                if constexpr (sizeof(AccumData) <= kModeBTeamRegAccumMaxBytes) {
                    AccumData local;
                    eval_lane(local);
                    d_scratch_ptr[(size_t)aa * 32u + (size_t)lane] = local;
                } else {
                    eval_lane(d_scratch_ptr[(size_t)aa * 32u + (size_t)lane]);
                }
                team.team_barrier();
                if(lane == 0) {
                    Spec::zero_accum(d_out_ptr[aa]);
                    for(int t = 0; t < 32; t++) {
                        Spec::merge_accum(d_out_ptr[aa], d_scratch_ptr[(size_t)aa * 32u + (size_t)t]);
                    }
                }
            });
    }
}

/* Flat-scratch Mode-B pair evaluator.  Uses persistent device scratch on one
 * execution-space stream with one completion fence.  RowSerial and BitwiseReadonly
 * specs run RangePolicy(0, N) (1 thread per active, exact serial candidate order,
 * zero lane scratch); TeamRowReduce + EpsilonAtomic specs run TeamPolicy(N, 32)
 * with flat global-memory lane scratch (no team-scratch shared-memory spills). */
template <typename Spec, typename DeviceCtx>
static bool evaluate_pairs_mode_b_device(const DeviceCtx& ctx,
                                         const typename Spec::ActiveData *actives,
                                         int N, const std::vector<int>& offsets,
                                         const std::vector<int>& cands,
                                         typename Spec::AccumData *accums,
                                         const typename Spec::CallScalars& cs,
                                         int min_pairs = 256)
{
    using ActiveData = typename Spec::ActiveData;
    using AccumData = typename Spec::AccumData;
    constexpr bool use_row_serial =
        (nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::RowSerial) ||
        (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly);
    if(!gizmo_particle_storage_is_device_resident() || gizmo_gpu_default_space_is_host() ||
       N <= 0 || offsets.size() != (size_t)N + 1 || offsets.back() < min_pairs) return false;

    const size_t active_b  = (size_t)N * sizeof(ActiveData);
    const size_t off_b     = offsets.size() * sizeof(int);
    const size_t cands_b   = std::max<size_t>(1u, cands.size()) * sizeof(int);
    const size_t out_b     = (size_t)N * sizeof(AccumData);
    const size_t scratch_b = use_row_serial ? 0u : ((size_t)N * 32u * sizeof(AccumData));

    size_t total_b = 0;
    const size_t off_active  = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + active_b);
    const size_t off_offsets = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + off_b);
    const size_t off_cands   = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + cands_b);
    const size_t off_out     = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + out_b);
    const size_t off_scratch = total_b; if(scratch_b > 0) { total_b = ModeBDeviceEvalPool::align256(total_b + scratch_b); }

    const bool need_grow = (g_mode_b_eval_pool.in_use || total_b > ModeBDeviceEvalPool::kRetainCapBytes ||
                            total_b > g_mode_b_eval_pool.cap || !g_mode_b_eval_pool.buf);
    if(need_grow && !gizmo_device_has_room(total_b, 0.5)) return false;

    bool from_pool = false;
    void *raw_buf = g_mode_b_eval_pool.acquire(total_b, from_pool);
    if(!raw_buf) return false;
    struct EvalPoolGuard {
        ModeBDeviceEvalPool &pool;
        void *&ptr;
        bool from_pool;
        EvalPoolGuard(ModeBDeviceEvalPool &p, void *&r, bool fp) : pool(p), ptr(r), from_pool(fp) {
            if(from_pool) { pool.in_use = true; }
        }
        ~EvalPoolGuard() {
            if(from_pool) { pool.in_use = false; }
            else if(ptr)  { gizmo_gpu_free_device(ptr); ptr = nullptr; }
        }
    } pool_guard(g_mode_b_eval_pool, raw_buf, from_pool);

    auto *base = static_cast<unsigned char *>(raw_buf);
    auto *d_active_ptr  = reinterpret_cast<ActiveData *>(base + off_active);
    auto *d_off_ptr     = reinterpret_cast<int *>(base + off_offsets);
    auto *d_cands_ptr   = reinterpret_cast<int *>(base + off_cands);
    auto *d_out_ptr     = reinterpret_cast<AccumData *>(base + off_out);
    auto *d_scratch_ptr = scratch_b > 0 ? reinterpret_cast<AccumData *>(base + off_scratch) : nullptr;

    GIZMO_GPU_ENSURE_ALL_FRESH();
    using Exec = Kokkos::DefaultExecutionSpace;
    using Dev  = GIZMO_KOKKOS_DEVICE_SPACE;
    using Mem  = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    const Exec exec;
    bool launched = false;
    try {
        Kokkos::View<ActiveData*, Dev, Mem> d_active(d_active_ptr, (size_t)N);
        Kokkos::View<int*, Dev, Mem> d_off(d_off_ptr, offsets.size());
        Kokkos::View<int*, Dev, Mem> d_cands(d_cands_ptr, cands.size());
        Kokkos::View<AccumData*, Dev, Mem> d_out(d_out_ptr, (size_t)N);
        Kokkos::deep_copy(exec, d_active, Kokkos::View<const ActiveData*, Kokkos::HostSpace, Mem>(actives, (size_t)N));
        Kokkos::deep_copy(exec, d_off, Kokkos::View<const int*, Kokkos::HostSpace, Mem>(offsets.data(), offsets.size()));
        if(!cands.empty()) {
            Kokkos::deep_copy(exec, d_cands, Kokkos::View<const int*, Kokkos::HostSpace, Mem>(cands.data(), cands.size()));
        }
        launched = true;
        launch_modeb_pair_eval_kernel<Spec, DeviceCtx, false>(
            exec, ctx, d_active_ptr, d_off_ptr, d_cands_ptr, d_out_ptr, d_scratch_ptr,
            nullptr, 0u, N, cs);
        Kokkos::deep_copy(exec, Kokkos::View<AccumData*, Kokkos::HostSpace, Mem>(accums, (size_t)N), d_out);
        exec.fence("modeb_pair_flat_done");
        if(gizmo_gpu_check_last_error("modeb_pair_flat", N, 0) != 0) {
            /* Fail fast after a device error on a submitted kernel so callers never consume
             * uninitialized accumulators or replay non-idempotent neighbour kicks on host. */
            gizmo_fatal_hard_exit_reviewed(7791, "evaluate_pairs_mode_b_device: device kernel failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return true;
    } catch(...) {
        try { exec.fence("modeb_pair_flat_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(7791, "evaluate_pairs_mode_b_device: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        if(launched) {
            /* Fail fast after a post-launch failure so callers never consume partial accumulators
             * or replay non-idempotent neighbour writes on host. */
            gizmo_fatal_hard_exit_reviewed(7791, "evaluate_pairs_mode_b_device: post-launch failure",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }
}

/* Wave 77W fused Mode-B pair-eval + interior local-epoch epilogue kernel (RowSerial).
 * Runs inside the exact same single fence as Wave 74W's filter+drift+eval:
 *  - Every query aa evaluates iter_index pairs on HBM-resident d_off/d_cands.
 *  - Boundary queries (d_is_interior[aa] == 0) or Ti_current mismatches write iter_index
 *    accum only and leave d_done[aa] = 0 for normal peer merge + host after_iter.
 *  - Interior queries (d_is_interior[aa] != 0 && dctx.P[i].Ti_current == ti_current)
 *    immediately run Spec::after_iter_device for iter_index and loop iter_index+1..max_iters-1
 *    directly on HBM d_off/d_cands with exact NlrModeBFixedIterCache::is_hit semantics,
 *    eliminating host XNACK reads of P[]/CellP[] across all Newton-Raphson iterations. */
template <typename Spec, typename DeviceCtx, bool NativeRows = false>
static void launch_modeb_pair_eval_local_epoch_kernel(const Kokkos::DefaultExecutionSpace& exec,
                                                      DeviceCtx dctx,
                                                      const typename Spec::ActiveData *d_active_ptr,
                                                      const int *d_off_ptr,
                                                      const int *d_cands_ptr,
                                                      typename Spec::AccumData *d_out_ptr,
                                                      const int *d_hdr_ptr,
                                                      size_t n_raw_v,
                                                      int N,
                                                      const typename Spec::CallScalars& cs,
                                                      const int *d_pidx_ptr,
                                                      const int *d_cslot_ptr,
                                                      const unsigned char *d_interior_ptr,
                                                      const double *d_cached_r_ptr,
                                                      const double *d_cached_pos_ptr,
                                                      double *d_radii_ptr,
                                                      typename Spec::IterScratch *d_scratch_ptr,
                                                      int *d_next_iter_ptr,
                                                      unsigned char *d_done_ptr,
                                                      unsigned long long *d_stop_packed_ptr,
                                                      int iter_index,
                                                      int this_task,
                                                      integertime ti_current,
                                                      bool envelope_mode,
                                                      bool check_pos,
                                                      std::conditional_t<NativeRows, ModeBNativePairRows, ModeBNoNativeRows> native = {},
                                                      ModeBForeignDensityDevice<Spec> foreign = {})
{
    using Exec         = Kokkos::DefaultExecutionSpace;
    using ActiveData   = typename Spec::ActiveData;
    using AccumData    = typename Spec::AccumData;
    using NeighborData = typename Spec::NeighborData;
    using ScatterData  = typename Spec::ScatterData;
    using IterScratch  = typename Spec::IterScratch;
    static_assert(std::is_same_v<ScatterData, NoScatter>,
                  "launch_modeb_pair_eval_local_epoch_kernel requires NoScatter");
    dctx.host_only = 0;
#if defined(KOKKOS_ENABLE_HIP)
    using ModeBLocalEpochPol = Kokkos::RangePolicy<Exec, Kokkos::IndexType<int>, Kokkos::LaunchBounds<64, 1>>;
#else
    using ModeBLocalEpochPol = Kokkos::RangePolicy<Exec, Kokkos::IndexType<int>>;
#endif
    const char *label = NativeRows ? "modeb_pair_native_local_epoch" : "modeb_pair_fused_local_epoch";
    Kokkos::parallel_for(label, ModeBLocalEpochPol(exec, 0, N),
        KOKKOS_LAMBDA(const int aa) {
            if constexpr (!NativeRows) {
                const int n_st  = d_hdr_ptr[0];
                const int n_out = d_hdr_ptr[1];
                const int oob   = d_hdr_ptr[3];
                if(oob != 0 || n_st < 0 || (size_t)n_st > n_raw_v || n_out < 0 || (size_t)n_out > n_raw_v) {
                    return;
                }
            }
            AccumData local;
            Spec::zero_accum(local);
            ActiveData a = d_active_ptr[aa];
            if constexpr (nlr_spec_has_bind_active_to_eval_context_v<Spec>) {
                Spec::bind_active_to_eval_context(dctx, a);
            }
            ScatterData scatter{};
            int lo, hi;
            if constexpr (NativeRows) {lo = 0; hi = native.rows[aa].length;}
            else {lo = d_off_ptr[aa]; hi = d_off_ptr[aa + 1];}
            for(int k = lo; k < hi; k++) {
                int j;
                if constexpr (NativeRows) {
                    j = native.candidate(aa, k);
                    if(!native.accept(aa, k, j, dctx.P)) {continue;}
                } else {j = d_cands_ptr[k];}
                IdentitySidecar id{};
                NeighborData nb = Spec::load_neighbor(dctx, j, id, a);
                Spec::pair_kernel(a, nb, local, scatter, cs);
            }
            mode_b_add_foreign_density_runs<Spec>(foreign, aa, dctx, a, local, cs);
            if(!d_interior_ptr[aa]) {
                d_out_ptr[aa] = local;
                return;
            }
            const int pidx = d_pidx_ptr[aa];
            if(dctx.P[pidx].Ti_current != ti_current) {
                d_out_ptr[aa] = local;
                return;
            }
            const int cslot = d_cslot_ptr[aa];
            double radius = d_radii_ptr[aa];
            IterScratch sc = d_scratch_ptr[aa];
            int stop_code = 0;
            const NlrDeviceIterContext<Spec> c0{
                dctx.P, dctx.CellP, 0, cslot, pidx, iter_index, radius, cs, sc, dctx, this_task, stop_code
            };
            const IterResult r0 = Spec::after_iter_device(c0, local);
            if(stop_code > 0) {
                const unsigned long long packed =
                    (static_cast<unsigned long long>(static_cast<unsigned int>(stop_code)) << 32) |
                    static_cast<unsigned long long>(static_cast<unsigned int>(pidx));
                Kokkos::atomic_max(d_stop_packed_ptr, packed);
                d_out_ptr[aa]       = local;
                d_radii_ptr[aa]     = radius;
                d_scratch_ptr[aa]   = sc;
                d_next_iter_ptr[aa] = -1;
                d_done_ptr[aa]      = (unsigned char)1u;
                return;
            }
            if(r0.status == IterStatus::Converged) {
                d_out_ptr[aa]       = local;
                d_radii_ptr[aa]     = radius;
                d_scratch_ptr[aa]   = sc;
                d_next_iter_ptr[aa] = -1;
                d_done_ptr[aa]      = (unsigned char)1u;
                return;
            }
            if(r0.status == IterStatus::AdjustRadius) {
                radius = r0.new_h_search;
            } else if(r0.status != IterStatus::NeedsMore) {
                const unsigned long long packed =
                    (static_cast<unsigned long long>(81206u) << 32) |
                    static_cast<unsigned long long>(static_cast<unsigned int>(pidx));
                Kokkos::atomic_max(d_stop_packed_ptr, packed);
                d_out_ptr[aa]       = local;
                d_radii_ptr[aa]     = radius;
                d_scratch_ptr[aa]   = sc;
                d_next_iter_ptr[aa] = -1;
                d_done_ptr[aa]      = (unsigned char)1u;
                return;
            }

            const double cached_r = d_cached_r_ptr[aa];
            const double cpos_x = check_pos ? d_cached_pos_ptr[(size_t)aa * 3u + 0u] : 0.0;
            const double cpos_y = check_pos ? d_cached_pos_ptr[(size_t)aa * 3u + 1u] : 0.0;
            const double cpos_z = check_pos ? d_cached_pos_ptr[(size_t)aa * 3u + 2u] : 0.0;

            int next_it = iter_index + 1;
            for(; next_it < Spec::max_iters; ++next_it) {
                const ActiveData a_it = Spec::load_active(dctx, cslot, pidx, radius, cs);
                const double h_it = (double)a_it.h_search;
                if(!(h_it > 0.0) || !Kokkos::isfinite(h_it)) {break;}
                if(envelope_mode) {
                    if(h_it > cached_r) {break;}
                } else {
                    if(cached_r != h_it) {break;}
                }
                if(check_pos) {
                    if(cpos_x != (double)a_it.pos[0] ||
                       cpos_y != (double)a_it.pos[1] ||
                       cpos_z != (double)a_it.pos[2]) {
                        break;
                    }
                }
                Spec::zero_accum(local);
                ScatterData scatter_it{};
                if constexpr (nlr_spec_has_bind_active_to_eval_context_v<Spec>) {
                    Spec::bind_active_to_eval_context(dctx, a_it);
                }
                for(int k = lo; k < hi; k++) {
                    int j;
                    if constexpr (NativeRows) {
                        j = native.candidate(aa, k);
                        // The descriptor's ORIGINAL envelope stays immutable: never
                        // narrow a retained keep mask to this Newton iteration's h.
                        if(!native.accept(aa, k, j, dctx.P)) {continue;}
                    } else {j = d_cands_ptr[k];}
                    IdentitySidecar id{};
                    NeighborData nb = Spec::load_neighbor(dctx, j, id, a_it);
                    Spec::pair_kernel(a_it, nb, local, scatter_it, cs);
                }
                mode_b_add_foreign_density_runs<Spec>(foreign, aa, dctx, a_it, local, cs);
                stop_code = 0;
                const NlrDeviceIterContext<Spec> ci{
                    dctx.P, dctx.CellP, 0, cslot, pidx, next_it, radius, cs, sc, dctx, this_task, stop_code
                };
                const IterResult ri = Spec::after_iter_device(ci, local);
                if(stop_code > 0) {
                    const unsigned long long packed =
                        (static_cast<unsigned long long>(static_cast<unsigned int>(stop_code)) << 32) |
                        static_cast<unsigned long long>(static_cast<unsigned int>(pidx));
                    Kokkos::atomic_max(d_stop_packed_ptr, packed);
                    next_it = -1;
                    break;
                }
                if(ri.status == IterStatus::Converged) {
                    next_it = -1;
                    break;
                }
                if(ri.status == IterStatus::AdjustRadius) {
                    radius = ri.new_h_search;
                } else if(ri.status != IterStatus::NeedsMore) {
                    const unsigned long long packed =
                        (static_cast<unsigned long long>(81206u) << 32) |
                        static_cast<unsigned long long>(static_cast<unsigned int>(pidx));
                    Kokkos::atomic_max(d_stop_packed_ptr, packed);
                    next_it = -1;
                    break;
                }
            }
            d_out_ptr[aa]       = local;
            d_radii_ptr[aa]     = radius;
            d_scratch_ptr[aa]   = sc;
            d_next_iter_ptr[aa] = next_it;
            d_done_ptr[aa]      = (unsigned char)1u;
        });
}

/* Fused 1-fence discrete-HBM Mode-B filter+drift+eval (Wave 74W) + optional interior
 * local-epoch epilogue (Wave 77W):
 * Reserves ModeBDeviceEvalPool BEFORE calling mode_b_gpu_filter_drift_enqueue_device so every
 * OOM/setup refusal happens strictly pre-drift. Then runs pair eval (and for eligible Specs
 * with local_epoch_io, the interior after_iter_device + iter_index+1..K local epoch) directly
 * on the HBM-resident lease views on the exact same DefaultExecutionSpace stream behind ONE
 * terminal fence. When cache_off_out/cache_cands_out are supplied and n_raw <= kMaxCacheCopyRaw,
 * enqueues async D2H of the exact post-drift filtered offsets/candidates before that same single
 * fence so SymStepCacheProducer (SinkEnv1->SinkSwk) and envelope iter_cache stay populated with
 * zero extra fences. */
template <typename Spec>
static bool evaluate_pairs_mode_b_device_fused(const typename Spec::DeviceContext& ctx,
                                               const typename Spec::ActiveData *actives,
                                               int N,
                                               const ModeBDeviceQuery *queries_host,
                                               const int *raw_row_off_host,
                                               const int *raw_leaves_host,
                                               size_t n_raw,
                                               unsigned int neighbor_type_mask,
                                               mode_b_radius_policy_t radius_policy,
                                               double j_reach_scale,
                                               typename Spec::AccumData *accums,
                                               const typename Spec::CallScalars& cs,
                                               size_t min_raw,
                                               std::vector<int> *cache_off_out = nullptr,
                                               std::vector<int> *cache_cands_out = nullptr,
                                               ModeBFusedLocalEpochKernelIO<Spec> *local_epoch_io = nullptr)
{
    if(cache_off_out) { cache_off_out->clear(); }
    if(cache_cands_out) { cache_cands_out->clear(); }
    if constexpr (!nlr_spec_modeb_fused_filter_eval_eligible_v<Spec>) {
        (void)ctx; (void)actives; (void)N; (void)queries_host; (void)raw_row_off_host;
        (void)raw_leaves_host; (void)n_raw; (void)neighbor_type_mask; (void)radius_policy;
        (void)j_reach_scale; (void)accums; (void)cs; (void)min_raw; (void)local_epoch_io;
        return false;
    } else {
#if defined(GHOST_WRITE_DETECTOR) || !(defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    (void)ctx; (void)actives; (void)N; (void)queries_host; (void)raw_row_off_host;
    (void)raw_leaves_host; (void)n_raw; (void)neighbor_type_mask; (void)radius_policy;
    (void)j_reach_scale; (void)accums; (void)cs; (void)min_raw; (void)local_epoch_io;
    return false;
#else
    using DeviceCtx   = typename Spec::DeviceContext;
    using ActiveData  = typename Spec::ActiveData;
    using AccumData   = typename Spec::AccumData;
    using IterScratch = typename nlr_spec_iter_scratch_or_dummy<Spec>::type;
    constexpr bool use_row_serial =
        (nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::RowSerial) ||
        (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly);
    constexpr size_t kMaxRaw = (256ULL * 1024ULL * 1024ULL / 16ULL);
    constexpr size_t kMaxCacheCopyRaw = 4194304u; /* <= 16 MiB async D2H (~0.3 ms over xGMI, 0 extra fences; keeps >16k iter_cache warm) */
    if(gizmo_gpu_memory_is_host_coherent() || gizmo_gpu_default_space_is_host() ||
       !gizmo_particle_storage_is_device_resident() || ctx.P != P ||
       N < nlr_spec_modeb_fused_min_n<Spec>() || n_raw < min_raw || n_raw > kMaxRaw ||
       !actives || !accums || !queries_host || !raw_row_off_host || !raw_leaves_host ||
       !nlr_spec_mode_b_device_eval_allowed<Spec>(ctx)) {
        return false;
    }
#ifdef _OPENMP
    if(omp_in_parallel() || omp_get_level() != 0) {return false;}
#endif

    const bool run_local_epoch =
        nlr_spec_modeb_fused_local_epoch_eligible_v<Spec> &&
        local_epoch_io != nullptr &&
        ctx.CellP == CellP &&
        local_epoch_io->particle_idx != nullptr &&
        local_epoch_io->call_slot != nullptr &&
        local_epoch_io->is_interior != nullptr &&
        local_epoch_io->cached_radius != nullptr &&
        (!local_epoch_io->check_pos || local_epoch_io->cached_pos != nullptr) &&
        local_epoch_io->radii != nullptr &&
        local_epoch_io->scratch != nullptr &&
        local_epoch_io->next_iter != nullptr &&
        local_epoch_io->done != nullptr;

    const size_t active_b  = (size_t)N * sizeof(ActiveData);
    const size_t out_b     = (size_t)N * sizeof(AccumData);
    const size_t scratch_b = use_row_serial ? 0u : ((size_t)N * 32u * sizeof(AccumData));
    size_t total_b = 0;
    const size_t off_active  = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + active_b);
    const size_t off_out     = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + out_b);
    const size_t off_scratch = total_b; if(scratch_b > 0) { total_b = ModeBDeviceEvalPool::align256(total_b + scratch_b); }
    size_t off_le_pidx = 0, off_le_cslot = 0, off_le_interior = 0, off_le_cached_r = 0;
    size_t off_le_cached_pos = 0, off_le_radii = 0, off_le_scratch = 0, off_le_next_iter = 0;
    size_t off_le_done = 0, off_le_stop = 0;
    size_t le_total_b = 0, le_out_b = 0;
    if(run_local_epoch) {
        off_le_pidx      = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + (size_t)N * sizeof(int));
        off_le_cslot     = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + (size_t)N * sizeof(int));
        off_le_interior  = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + (size_t)N * sizeof(unsigned char));
        off_le_cached_r  = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + (size_t)N * sizeof(double));
        if(local_epoch_io->check_pos) {
            off_le_cached_pos = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + (size_t)N * 3u * sizeof(double));
        }
        /* Contiguous In/Out + Out tail enables ONE async pinned H2D and ONE async pinned D2H DMA
         * behind the same terminal fence (zero per-field pageable stream-sync stalls). */
        off_le_radii     = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + (size_t)N * sizeof(double));
        off_le_scratch   = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + (size_t)N * sizeof(IterScratch));
        off_le_next_iter = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + (size_t)N * sizeof(int));
        off_le_done      = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + (size_t)N * sizeof(unsigned char));
        off_le_stop      = total_b; total_b = ModeBDeviceEvalPool::align256(total_b + sizeof(unsigned long long));
        le_total_b       = total_b - off_le_pidx;
        le_out_b         = total_b - off_le_radii;
    }

    /* Budget eval + filter pools jointly when growing so acquiring eval_pool never evicts
     * an already-warm filter pool under HBM pressure (P1-6). */
    const bool need_grow = (g_mode_b_eval_pool.in_use || total_b > ModeBDeviceEvalPool::kRetainCapBytes ||
                            total_b > g_mode_b_eval_pool.cap || !g_mode_b_eval_pool.buf);
    const size_t est_filter_b = n_raw * 10u + (size_t)N * 48u;
    if(need_grow && !gizmo_device_has_room(total_b + est_filter_b, 0.5)) {return false;}

    bool from_pool = false;
    void *raw_buf = g_mode_b_eval_pool.acquire(total_b, from_pool);
    if(!raw_buf) {return false;}
    struct EvalPoolGuard {
        ModeBDeviceEvalPool &pool;
        void *&ptr;
        bool from_pool;
        EvalPoolGuard(ModeBDeviceEvalPool &p, void *&r, bool fp) : pool(p), ptr(r), from_pool(fp) {
            if(from_pool) { pool.in_use = true; }
        }
        ~EvalPoolGuard() {
            if(from_pool) { pool.in_use = false; }
            else if(ptr)  { gizmo_gpu_free_device(ptr); ptr = nullptr; }
        }
    } pool_guard(g_mode_b_eval_pool, raw_buf, from_pool);

    /* Pre-size optional host cache copyback buffers BEFORE enqueueing drift so any host
     * bad_alloc declines cleanly pre-drift without mutating particle state. */
    const bool copy_cache_back = (cache_off_out != nullptr && cache_cands_out != nullptr &&
                                  n_raw <= kMaxCacheCopyRaw);
    if(copy_cache_back) {
        try {
            cache_off_out->resize((size_t)N + 1u);
            cache_cands_out->resize(n_raw);
        } catch(...) {
            cache_off_out->clear();
            cache_cands_out->clear();
            return false;
        }
    }

    ModeBDeviceFilteredLease lease;
    if(!mode_b_gpu_filter_drift_enqueue_device(queries_host, N, raw_row_off_host, raw_leaves_host,
                                               n_raw, neighbor_type_mask, Spec::search_mode,
                                               radius_policy, j_reach_scale, min_raw, lease)) {
        if(cache_off_out) { cache_off_out->clear(); }
        if(cache_cands_out) { cache_cands_out->clear(); }
        return false;
    }
    lease.fused_eval = true;

    auto *base = static_cast<unsigned char *>(raw_buf);
    auto *d_active_ptr  = reinterpret_cast<ActiveData *>(base + off_active);
    auto *d_out_ptr     = reinterpret_cast<AccumData *>(base + off_out);
    auto *d_scratch_ptr = scratch_b > 0 ? reinterpret_cast<AccumData *>(base + off_scratch) : nullptr;
    const int *const d_off_ptr   = lease.d_off;
    const int *const d_cands_ptr = lease.d_cands;
    const int *const d_hdr_ptr   = lease.d_hdr;
    const size_t n_raw_v = lease.n_raw;

    using Exec = Kokkos::DefaultExecutionSpace;
    using Dev  = GIZMO_KOKKOS_DEVICE_SPACE;
    using Mem  = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    const Exec exec;
    unsigned long long h_le_stop_packed = 0ULL;
    bool pin_from_pool = false;
    void *le_pin_raw = run_local_epoch ? g_mode_b_eval_pool.acquire_pinned(le_total_b, pin_from_pool) : nullptr;
    struct PinPoolGuard {
        ModeBDeviceEvalPool &pool;
        void *&ptr;
        bool from_pool;
        PinPoolGuard(ModeBDeviceEvalPool &p, void *&r, bool fp) : pool(p), ptr(r), from_pool(fp) {
            if(from_pool) { pool.h_pin_in_use = true; }
        }
        ~PinPoolGuard() {
            if(from_pool) { pool.h_pin_in_use = false; }
            else if(ptr)  { gizmo_gpu_free_pinned_host(ptr); ptr = nullptr; }
        }
    } pin_guard(g_mode_b_eval_pool, le_pin_raw, pin_from_pool);
    bool eval_ok = false;
    try {
        Kokkos::View<ActiveData*, Dev, Mem> d_active(d_active_ptr, (size_t)N);
        Kokkos::View<AccumData*, Dev, Mem>  d_out(d_out_ptr, (size_t)N);
        Kokkos::deep_copy(exec, d_active, Kokkos::View<const ActiveData*, Kokkos::HostSpace, Mem>(actives, (size_t)N));
        if constexpr (nlr_spec_modeb_fused_local_epoch_eligible_v<Spec>) {
            static_assert(std::is_trivially_copyable<IterScratch>::value,
                          "Fused Mode-B local-epoch IterScratch must be trivially copyable");
            if(run_local_epoch) {
                auto *d_le_pidx       = reinterpret_cast<int *>(base + off_le_pidx);
                auto *d_le_cslot      = reinterpret_cast<int *>(base + off_le_cslot);
                auto *d_le_interior   = reinterpret_cast<unsigned char *>(base + off_le_interior);
                auto *d_le_cached_r   = reinterpret_cast<double *>(base + off_le_cached_r);
                auto *d_le_cached_pos = local_epoch_io->check_pos
                    ? reinterpret_cast<double *>(base + off_le_cached_pos) : nullptr;
                auto *d_le_radii      = reinterpret_cast<double *>(base + off_le_radii);
                auto *d_le_scratch    = reinterpret_cast<IterScratch *>(base + off_le_scratch);
                auto *d_le_next_iter  = reinterpret_cast<int *>(base + off_le_next_iter);
                auto *d_le_done       = reinterpret_cast<unsigned char *>(base + off_le_done);
                auto *d_le_stop       = reinterpret_cast<unsigned long long *>(base + off_le_stop);

                if(le_pin_raw) {
                    auto *hp = static_cast<unsigned char *>(le_pin_raw);
                    memcpy(hp + (off_le_pidx - off_le_pidx),     local_epoch_io->particle_idx,  (size_t)N * sizeof(int));
                    memcpy(hp + (off_le_cslot - off_le_pidx),    local_epoch_io->call_slot,     (size_t)N * sizeof(int));
                    memcpy(hp + (off_le_interior - off_le_pidx), local_epoch_io->is_interior,   (size_t)N * sizeof(unsigned char));
                    memcpy(hp + (off_le_cached_r - off_le_pidx), local_epoch_io->cached_radius, (size_t)N * sizeof(double));
                    if(local_epoch_io->check_pos) {
                        memcpy(hp + (off_le_cached_pos - off_le_pidx), local_epoch_io->cached_pos, (size_t)N * 3u * sizeof(double));
                    }
                    memcpy(hp + (off_le_radii - off_le_pidx),   local_epoch_io->radii,   (size_t)N * sizeof(double));
                    memcpy(hp + (off_le_scratch - off_le_pidx), local_epoch_io->scratch, (size_t)N * sizeof(IterScratch));
                    memset(hp + (off_le_done - off_le_pidx), 0, (size_t)N * sizeof(unsigned char));
                    memcpy(hp + (off_le_stop - off_le_pidx), &h_le_stop_packed, sizeof(unsigned long long));
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<unsigned char*, Dev, Mem>(base + off_le_pidx, le_total_b),
                                      Kokkos::View<const unsigned char*, Kokkos::HostSpace, Mem>(hp, le_total_b));
                } else {
                    Kokkos::deep_copy(exec, Kokkos::View<int*, Dev, Mem>(d_le_pidx, (size_t)N),
                                      Kokkos::View<const int*, Kokkos::HostSpace, Mem>(local_epoch_io->particle_idx, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<int*, Dev, Mem>(d_le_cslot, (size_t)N),
                                      Kokkos::View<const int*, Kokkos::HostSpace, Mem>(local_epoch_io->call_slot, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<unsigned char*, Dev, Mem>(d_le_interior, (size_t)N),
                                      Kokkos::View<const unsigned char*, Kokkos::HostSpace, Mem>(local_epoch_io->is_interior, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<double*, Dev, Mem>(d_le_cached_r, (size_t)N),
                                      Kokkos::View<const double*, Kokkos::HostSpace, Mem>(local_epoch_io->cached_radius, (size_t)N));
                    if(local_epoch_io->check_pos) {
                        Kokkos::deep_copy(exec, Kokkos::View<double*, Dev, Mem>(d_le_cached_pos, (size_t)N * 3u),
                                          Kokkos::View<const double*, Kokkos::HostSpace, Mem>(local_epoch_io->cached_pos, (size_t)N * 3u));
                    }
                    Kokkos::deep_copy(exec, Kokkos::View<double*, Dev, Mem>(d_le_radii, (size_t)N),
                                      Kokkos::View<const double*, Kokkos::HostSpace, Mem>(local_epoch_io->radii, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<IterScratch*, Dev, Mem>(d_le_scratch, (size_t)N),
                                      Kokkos::View<const IterScratch*, Kokkos::HostSpace, Mem>(local_epoch_io->scratch, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<unsigned char*, Dev, Mem>(d_le_done, (size_t)N),
                                      Kokkos::View<const unsigned char*, Kokkos::HostSpace, Mem>(local_epoch_io->done, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<unsigned long long*, Dev, Mem>(d_le_stop, 1u),
                                      Kokkos::View<const unsigned long long*, Kokkos::HostSpace, Mem>(&h_le_stop_packed, 1u));
                }

                launch_modeb_pair_eval_local_epoch_kernel<Spec, DeviceCtx>(
                    exec, ctx, d_active_ptr, d_off_ptr, d_cands_ptr, d_out_ptr,
                    d_hdr_ptr, n_raw_v, N, cs,
                    d_le_pidx, d_le_cslot, d_le_interior, d_le_cached_r, d_le_cached_pos,
                    d_le_radii, d_le_scratch, d_le_next_iter, d_le_done, d_le_stop,
                    local_epoch_io->iter_index, local_epoch_io->this_task, local_epoch_io->ti_current,
                    local_epoch_io->envelope_mode, local_epoch_io->check_pos);

                if(le_pin_raw) {
                    auto *hp = static_cast<unsigned char *>(le_pin_raw);
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<unsigned char*, Kokkos::HostSpace, Mem>(hp + (off_le_radii - off_le_pidx), le_out_b),
                                      Kokkos::View<const unsigned char*, Dev, Mem>(base + off_le_radii, le_out_b));
                } else {
                    Kokkos::deep_copy(exec, Kokkos::View<double*, Kokkos::HostSpace, Mem>(local_epoch_io->radii, (size_t)N),
                                      Kokkos::View<const double*, Dev, Mem>(d_le_radii, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<IterScratch*, Kokkos::HostSpace, Mem>(local_epoch_io->scratch, (size_t)N),
                                      Kokkos::View<const IterScratch*, Dev, Mem>(d_le_scratch, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<int*, Kokkos::HostSpace, Mem>(local_epoch_io->next_iter, (size_t)N),
                                      Kokkos::View<const int*, Dev, Mem>(d_le_next_iter, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<unsigned char*, Kokkos::HostSpace, Mem>(local_epoch_io->done, (size_t)N),
                                      Kokkos::View<const unsigned char*, Dev, Mem>(d_le_done, (size_t)N));
                    Kokkos::deep_copy(exec, Kokkos::View<unsigned long long*, Kokkos::HostSpace, Mem>(&h_le_stop_packed, 1u),
                                      Kokkos::View<const unsigned long long*, Dev, Mem>(d_le_stop, 1u));
                }
            } else {
                launch_modeb_pair_eval_kernel<Spec, DeviceCtx, true>(
                    exec, ctx, d_active_ptr, d_off_ptr, d_cands_ptr, d_out_ptr, d_scratch_ptr,
                    d_hdr_ptr, n_raw_v, N, cs);
            }
        } else {
            launch_modeb_pair_eval_kernel<Spec, DeviceCtx, true>(
                exec, ctx, d_active_ptr, d_off_ptr, d_cands_ptr, d_out_ptr, d_scratch_ptr,
                d_hdr_ptr, n_raw_v, N, cs);
        }
        Kokkos::deep_copy(exec, Kokkos::View<AccumData*, Kokkos::HostSpace, Mem>(accums, (size_t)N), d_out);
        if(copy_cache_back) {
            Kokkos::deep_copy(exec, Kokkos::View<int*, Kokkos::HostSpace, Mem>(cache_off_out->data(), (size_t)N + 1u),
                              Kokkos::View<const int*, Dev, Mem>(d_off_ptr, (size_t)N + 1u));
            Kokkos::deep_copy(exec, Kokkos::View<int*, Kokkos::HostSpace, Mem>(cache_cands_out->data(), n_raw_v),
                              Kokkos::View<const int*, Dev, Mem>(d_cands_ptr, n_raw_v));
        }
        Kokkos::deep_copy(exec, Kokkos::View<int*, Kokkos::HostSpace, Mem>(lease.h_hdr, 4u),
                          Kokkos::View<const int*, Dev, Mem>(d_hdr_ptr, 4u));
        exec.fence("modeb_fused_filter_eval_done");
        eval_ok = (gizmo_gpu_check_last_error("modeb_fused_filter_eval", N, 0) == 0);
    } catch(...) {
        try { exec.fence("modeb_fused_filter_eval_unwind"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(7791, "evaluate_pairs_mode_b_device_fused: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        eval_ok = false;
    }
    /* Note: lease.fused_eval == true, so any post-drift/post-launch eval_ok == false hard-aborts
     * inside mode_b_gpu_filter_drift_finish_device rather than replaying host fallback. */
    const bool ok = mode_b_gpu_filter_drift_finish_device(lease, eval_ok);
    if(run_local_epoch && ok) {
        if(le_pin_raw) {
            const auto *hp = static_cast<const unsigned char *>(le_pin_raw);
            memcpy(local_epoch_io->radii,     hp + (off_le_radii - off_le_pidx),     (size_t)N * sizeof(double));
            memcpy(local_epoch_io->scratch,   hp + (off_le_scratch - off_le_pidx),   (size_t)N * sizeof(IterScratch));
            memcpy(local_epoch_io->next_iter, hp + (off_le_next_iter - off_le_pidx), (size_t)N * sizeof(int));
            memcpy(local_epoch_io->done,      hp + (off_le_done - off_le_pidx),      (size_t)N * sizeof(unsigned char));
            memcpy(&h_le_stop_packed,         hp + (off_le_stop - off_le_pidx),      sizeof(unsigned long long));
        }
        const int scode = static_cast<int>(h_le_stop_packed >> 32);
        local_epoch_io->stop_code     = scode;
        local_epoch_io->stop_particle = (scode > 0) ? static_cast<int>(static_cast<unsigned int>(h_le_stop_packed & 0xffffffffULL)) : -1;
    }
    if(copy_cache_back) {
        if(ok) {
            const int n_out_v = (*cache_off_out)[(size_t)N];
            if(n_out_v >= 0 && (size_t)n_out_v <= n_raw_v) {
                cache_cands_out->resize((size_t)n_out_v);
            } else {
                cache_off_out->clear();
                cache_cands_out->clear();
            }
        } else {
            cache_off_out->clear();
            cache_cands_out->clear();
        }
    }
    return ok;
#endif
    }
}

struct ModeBNeighborCacheSnapshot {
    const void *packed = nullptr;
    uint32_t epoch = 0;
};

struct ModeBNativeRowBuffer {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE> ids;
    Kokkos::View<unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE> keep;
#endif
    size_t used = 0;

    size_t capacity_bytes() const {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        return ids.extent(0) * sizeof(int) + keep.extent(0) * sizeof(unsigned char);
#else
        return 0;
#endif
    }
};

struct ModeBNativeRows {
    std::vector<ModeBNativeRowBuffer> buffers;
    size_t regions = 0;
    integertime ti_current = -1;
    particle_arena::LayoutStamp layout{};
    bool in_use = false;
    bool queued = false;

    bool prepare_regions() {
        if(!in_use || queued || regions == 0) {return false;}
        if(buffers.size() == regions) {return true;}
        try {buffers.resize(regions);}
        catch(const std::bad_alloc&) {return false;}
        return true;
    }

    size_t capacity_bytes() const {
        size_t bytes = 0;
        for(const auto &buffer : buffers) {bytes += buffer.capacity_bytes();}
        return bytes;
    }
};

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
namespace {
static bool mode_b_native_rows_reserve(ModeBNativeRows &owner, ModeBNativeRowBuffer &buffer,
                                       size_t needed, size_t max_bytes)
{
    if(!owner.in_use || owner.queued) {return false;}
    const size_t max_ids = max_bytes / (sizeof(int) + sizeof(unsigned char));
    if(needed > max_ids) {return false;}
    const size_t old_capacity = std::min(buffer.ids.extent(0), buffer.keep.extent(0));
    if(old_capacity >= needed) {return buffer.capacity_bytes() <= max_bytes;}
    size_t capacity = std::max(needed, old_capacity + old_capacity / 2u);
    if(capacity > max_ids) {capacity = max_ids;}
    const size_t bytes = capacity * (sizeof(int) + sizeof(unsigned char));
    if(!gizmo_device_has_room(bytes, 0.5)) {return false;}
    const Kokkos::DefaultExecutionSpace exec;
    decltype(buffer.ids) ids;
    decltype(buffer.keep) keep;
    try {
        ids = decltype(buffer.ids)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "modeb_native_ids"), capacity);
        keep = decltype(buffer.keep)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "modeb_native_keep"), capacity);
        if(buffer.used > 0) {
            using Traits = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            using Ids = Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Traits>;
            using Keep = Kokkos::View<unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE, Traits>;
            Kokkos::deep_copy(exec, Ids(ids.data(), buffer.used), Ids(buffer.ids.data(), buffer.used));
            Kokkos::deep_copy(exec, Keep(keep.data(), buffer.used), Keep(buffer.keep.data(), buffer.used));
            exec.fence("modeb_native_rows_grow");
            if(gizmo_gpu_check_last_error("modeb_native_rows_grow", 0, 0) != 0) {
                gizmo_fatal_hard_exit_reviewed(7791, "native Mode B row growth failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
        }
        buffer.ids = std::move(ids);
        buffer.keep = std::move(keep);
        return true;
    } catch(...) {
        try {exec.fence("modeb_native_rows_grow_recover");}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(7791, "native Mode B row growth drain failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        if(gizmo_gpu_check_last_error("modeb_native_rows_grow_recover", 0, 0) != 0) {
            gizmo_fatal_hard_exit_reviewed(7791, "native Mode B row growth left a device error",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }
}

/* Shared retained staging for one original peer group and deferred self work. */
struct ModeBNativeBatchArena {
    ModeBNativeRows &owner;
    void *device = nullptr;
    void *pinned = nullptr;
    size_t device_bytes = 0;
    size_t pinned_bytes = 0;
    bool device_from_pool = false;
    bool pinned_from_pool = false;
    bool queued = false;

    explicit ModeBNativeBatchArena(ModeBNativeRows &rows) : owner(rows) {}
    ModeBNativeBatchArena(const ModeBNativeBatchArena&) = delete;
    ModeBNativeBatchArena& operator=(const ModeBNativeBatchArena&) = delete;

    void release() {
        if(queued) {
            gizmo_fatal_hard_exit_reviewed(7791, "native Mode B batch released before its reply was ready",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        if(device) {
            if(device_from_pool) {g_mode_b_eval_pool.in_use = false;}
            else {gizmo_gpu_free_device(device);}
        }
        if(pinned) {
            if(pinned_from_pool) {g_mode_b_eval_pool.h_pin_in_use = false;}
            else {gizmo_gpu_free_pinned_host(pinned);}
        }
        device = pinned = nullptr;
        device_bytes = pinned_bytes = 0;
        device_from_pool = pinned_from_pool = false;
    }

    ~ModeBNativeBatchArena() {release();}

    bool reserve(size_t needed_device, size_t needed_pinned) {
        release();
        if(!owner.in_use || owner.queued || needed_device == 0 || needed_pinned == 0 ||
           needed_pinned > needed_device || needed_device > ModeBDeviceEvalPool::kRetainCapBytes ||
           needed_pinned > ModeBDeviceEvalPool::kRetainPinCapBytes ||
           g_mode_b_eval_pool.in_use || g_mode_b_eval_pool.h_pin_in_use) {return false;}
        const bool grow = !g_mode_b_eval_pool.buf || needed_device > g_mode_b_eval_pool.cap;
        if(grow && !gizmo_device_has_room(needed_device, 0.5)) {return false;}
        device = g_mode_b_eval_pool.acquire(needed_device, device_from_pool);
        if(!device || !device_from_pool) {release(); return false;}
        g_mode_b_eval_pool.in_use = true;
        pinned = g_mode_b_eval_pool.acquire_pinned(needed_pinned, pinned_from_pool);
        if(!pinned || !pinned_from_pool) {release(); return false;}
        g_mode_b_eval_pool.h_pin_in_use = true;
        device_bytes = needed_device;
        pinned_bytes = needed_pinned;
        return true;
    }

    void enqueue_inputs(size_t bytes) {
        if(!device || !pinned || queued || !owner.in_use || owner.queued || bytes > pinned_bytes ||
           owner.ti_current != All.Ti_Current ||
           owner.layout.generation != particle_arena::layout_stamp().generation) {
            gizmo_fatal_hard_exit_reviewed(7791, "invalid native Mode B batch input span",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        queued = owner.queued = true;
        using Traits = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        using DeviceBytes = Kokkos::View<unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE, Traits>;
        using PinnedBytes = Kokkos::View<const unsigned char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Traits>;
        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                              DeviceBytes(static_cast<unsigned char*>(device), bytes),
                              PinnedBytes(static_cast<const unsigned char*>(pinned), bytes));
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(7791, "native Mode B batch input submission failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
    }

    void enqueue_outputs(size_t offset, size_t bytes) {
        if(!queued || offset > pinned_bytes || bytes > pinned_bytes - offset) {
            gizmo_fatal_hard_exit_reviewed(7791, "invalid native Mode B batch output span",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        using Traits = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        using DeviceBytes = Kokkos::View<const unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE, Traits>;
        using PinnedBytes = Kokkos::View<unsigned char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Traits>;
        try {
            Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                              PinnedBytes(static_cast<unsigned char*>(pinned) + offset, bytes),
                              DeviceBytes(static_cast<const unsigned char*>(device) + offset, bytes));
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(7791, "native Mode B batch output submission failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
    }

    void complete(int queries) {
        if(!queued) {return;}
        try {Kokkos::DefaultExecutionSpace().fence("modeb_native_batch_done");}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(7791, "native Mode B batch completion failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        if(gizmo_gpu_check_last_error("modeb_native_batch", queries, 0) != 0 ||
           gpu_drift_check_device_error("modeb_native_batch_drift", queries) != 0) {
            gizmo_fatal_hard_exit_reviewed(7791, "native Mode B batch kernel failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        queued = owner.queued = false;
    }
};

struct ModeBNativeBatchStatus { int outside; int advanced; };

template<typename Spec>
struct ModeBNativeBatchRole {
    using ActiveData = typename Spec::ActiveData;
    using AccumData = typename Spec::AccumData;
    using IterScratch = typename nlr_spec_iter_scratch_or_dummy<Spec>::type;
    static constexpr bool row_serial =
        nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::RowSerial;

    const ActiveData *actives = nullptr;
    const std::vector<ModeBNativePairRow> *rows = nullptr;
    const std::vector<int> *staged_ids = nullptr;
    const std::vector<int> *drift_ids = nullptr;
    ModeBNativeRowBuffer *retained = nullptr;
    ModeBForeignDensityHost<Spec> foreign;
    ModeBForeignOwnerHost<Spec> owner_pack;
    size_t owner_plan_offset = 0, owner_output_offset = 0, owner_entry_count = 0;
    int owner_entry_rows = 0, owner_pack_width = 0;
    size_t foreign_entries_offset = 0, foreign_indices_offset = 0, foreign_scalars_offset = 0;
    size_t foreign_scalar_count = 0;
    size_t foreign_runs_offset = 0, foreign_rows_offset = 0;
    size_t active_offset = 0, row_offset = 0, ids_offset = 0, drift_offset = 0;
    size_t accum_offset = 0, status_offset = 0, scratch_offset = 0;
    size_t edge_count = 0;
    ModeBFusedLocalEpochKernelIO<Spec> *epoch_io = nullptr;
    bool run_epoch = false;
    size_t epoch_pidx = 0, epoch_cslot = 0, epoch_interior = 0;
    size_t epoch_cached_r = 0, epoch_cached_pos = 0;
    size_t epoch_radii = 0, epoch_scratch = 0, epoch_next = 0, epoch_done = 0, epoch_stop = 0;

    int count() const {return rows ? (int)rows->size() : 0;}
    bool has_numerical_work() const {return count() > 0 && (edge_count > 0 || foreign_scalar_count > 0);}
    /* Plan mask, valid as a completed-current result ONLY after evaluate_roles
     * succeeds. It is NOT epoch_io.done (which means after_iter consumed).
     * The wire wrapper skips ALL host reply merges for these handled rows. */
    bool handles_foreign_row(size_t row) const {
        if constexpr (ModeBForeignDensityEligible<Spec>::value) {
            return foreign.rows && row < foreign.rows->size() && (*foreign.rows)[row].expected_chunks > 0;
        }
        return false;
    }

    static bool append(size_t &cursor, size_t &offset, size_t count, size_t stride, size_t cap) {
        if(stride == 0 || count > cap / stride) {return false;}
        const size_t bytes = count * stride;
        if(cursor > cap || bytes > cap - cursor) {return false;}
        offset = cursor;
        cursor = ModeBDeviceEvalPool::align256(cursor + bytes);
        return cursor <= cap;
    }

    /* Caller has validated wire identity/owner stamps and ALL expected chunks.
     * Here validate typed spans/readiness again BEFORE any canonical enqueue.
     * Flatten occurrences (no dedup/reorder): rows/runs/entries are dense ordered
     * prefixes; foreign owner indices remain distinct from local staged IDs. */
    bool layout_foreign(size_t &cursor) {
        foreign_scalar_count = 0;
        if constexpr (ModeBForeignDensityEligible<Spec>::value) {
            if(!foreign.rows) {return true;}
            using Entry = typename Spec::ModeBCacheEntry;
            static_assert(std::is_trivially_copyable_v<Entry>, "foreign density entry must transfer as bytes");
            if(!epoch_io || !run_epoch || !epoch_io->envelope_mode || !epoch_io->check_pos ||
               !foreign.entries || !foreign.scalar_accums || !foreign.owner_indices || !foreign.runs ||
               foreign.rows->size() != rows->size() ||
               foreign.entries->size() != foreign.owner_indices->size() ||
               foreign.entries->size() > (size_t)INT_MAX - edge_count ||
               foreign.runs->size() > (size_t)INT_MAX || foreign.scalar_accums->size() > (size_t)INT_MAX ||
               foreign.call_token == 0 ||
               foreign.ti_current != All.Ti_Current || epoch_io->ti_current != foreign.ti_current ||
               foreign.local_layout_generation != particle_arena::layout_stamp().generation) {return false;}
            size_t run_cursor = 0, entry_cursor = 0, scalar_cursor = 0;
            for(size_t row = 0; row < rows->size(); ++row) {
                const auto &span = (*foreign.rows)[row];
                if(span.run_offset < 0 || (size_t)span.run_offset != run_cursor || span.run_count < 0 ||
                   span.expected_chunks != span.run_count || span.complete_chunks != span.expected_chunks ||
                   run_cursor > foreign.runs->size() ||
                   (size_t)span.run_count > foreign.runs->size() - run_cursor) {return false;}
                if(span.run_count) {
                    const double h = (double)actives[row].h_search, cached = epoch_io->cached_radius[row];
                    if(span.call_token != foreign.call_token ||
                       span.call_slot != epoch_io->call_slot[row] ||
                       !(h > 0.0) || !std::isfinite(h) || epoch_io->radii[row] != h ||
                       !std::isfinite(span.covered_radius) || h > span.covered_radius ||
                       (epoch_io->is_interior[row] &&
                        (!(cached > 0.0) || !std::isfinite(cached) || h > cached ||
                         cached > span.covered_radius))) {return false;}
                    for(int d = 0; d < 3; ++d) {
                        if(!std::isfinite(span.pos[d]) || span.pos[d] != (double)actives[row].pos[d] ||
                           span.pos[d] != epoch_io->cached_pos[row * 3u + (size_t)d]) {return false;}
                    }
                }
                int previous_owner = -1, previous_query = -1;
                for(int r = 0; r < span.run_count; ++r) {
                    const auto &run = (*foreign.runs)[run_cursor++];
                    if(run.entry_offset < 0 || (size_t)run.entry_offset != entry_cursor || run.entry_count < 0 ||
                       entry_cursor > foreign.entries->size() ||
                       (size_t)run.entry_count > foreign.entries->size() - entry_cursor ||
                       run.owner_rank < 0 || run.owner_rank >= NTask || run.owner_rank == ThisTask ||
                       run.owner_num_local < 0 || run.query_ordinal < 0 || run.owner_rank < previous_owner ||
                       (run.owner_rank == previous_owner && run.query_ordinal <= previous_query)) {return false;}
                    previous_owner = run.owner_rank; previous_query = run.query_ordinal;
                    if(run.scalar_index >= 0) {
                        if(run.entry_count != 0 || (size_t)run.scalar_index != scalar_cursor ||
                           scalar_cursor >= foreign.scalar_accums->size() || epoch_io->is_interior[row]) {return false;}
                        ++scalar_cursor;
                    } else if(run.scalar_index != -1) {return false;}
                    for(int k = 0; k < run.entry_count; ++k) {
                        const int index = (*foreign.owner_indices)[entry_cursor + (size_t)k];
                        if(index < 0 || index >= run.owner_num_local) {return false;}
                    }
                    entry_cursor += (size_t)run.entry_count;
                }
            }
            if(run_cursor != foreign.runs->size() || entry_cursor != foreign.entries->size() ||
               scalar_cursor != foreign.scalar_accums->size()) {return false;}
            constexpr size_t cap = ModeBDeviceEvalPool::kRetainPinCapBytes;
            if(!(append(cursor, foreign_entries_offset, foreign.entries->size(), sizeof(Entry), cap) &&
                 append(cursor, foreign_indices_offset, foreign.owner_indices->size(), sizeof(int), cap) &&
                 append(cursor, foreign_scalars_offset, foreign.scalar_accums->size(), sizeof(AccumData), cap) &&
                 append(cursor, foreign_runs_offset, foreign.runs->size(), sizeof(ModeBForeignDensityRun), cap) &&
                 append(cursor, foreign_rows_offset, foreign.rows->size(), sizeof(ModeBForeignDensityRow), cap))) {return false;}
            edge_count += entry_cursor;
            foreign_scalar_count = scalar_cursor;
        }
        return true;
    }

    bool layout_owner_pack(size_t &cursor) {
        owner_entry_count = 0; owner_entry_rows = 0; owner_pack_width = 0;
        if constexpr (ModeBForeignDensityEligible<Spec>::value) {
            if(!owner_pack.rows) {return true;}
            using Packed = typename ModeBForeignOwnerHost<Spec>::Packed;
            static_assert(std::is_trivially_copyable_v<Packed>, "packed entry must transfer as bytes");
            /* Owner answers and origin epoch consumption are different roles. */
            if(epoch_io || foreign.rows || owner_pack.rows->size() != rows->size()) {return false;}
            for(size_t k = 0; k < rows->size(); ++k) {
                const int offset = (*owner_pack.rows)[k].output_offset;
                if(offset == -1) {continue;}
                const size_t length = (size_t)(*rows)[k].length;
                if(offset < 0 || (size_t)offset != owner_entry_count ||
                   length > (size_t)INT_MAX - owner_entry_count) {return false;}
                ++owner_entry_rows;
                owner_entry_count += length;
            }
            if(owner_entry_count > owner_pack.output_capacity || (owner_entry_count && !owner_pack.output)) {return false;}
            if(owner_entry_count) {
                /* Query the actual pack functor, with the SAME policy/vector shape.
                 * Dummy pointer values are never dereferenced by this host query.
                 * Refusal is still before canonical drift or any batch enqueue. */
                using Kernel = ModeBForeignOwnerPackKernel<Spec, typename Spec::DeviceContext>;
                try {
                    static const int legal_max = []() {
                        const Kernel probe{};
                        typename Kernel::Policy policy(Kokkos::DefaultExecutionSpace(), 1, Kokkos::AUTO, 1);
                        return policy.team_size_max(probe, Kokkos::ParallelForTag());
                    }();
                    if(legal_max <= 0) {return false;}
                    const int preferred = gizmo_gpu_default_space_is_host() ? 1 : NLR_TEAM_WIDTH_ONEWAY;
                    owner_pack_width = std::min(preferred, legal_max);
                    if(owner_pack_width <= 0) {return false;}
                } catch(...) {return false;}
            }
            return append(cursor, owner_plan_offset, owner_pack.rows->size(), sizeof(ModeBForeignOwnerPackRow),
                          ModeBDeviceEvalPool::kRetainPinCapBytes);
        }
        return true;
    }

    bool layout_inputs(size_t &cursor) {
        if(!rows || rows->empty()) {return true;}
        if(rows->size() > (size_t)INT_MAX || !actives || !staged_ids || !drift_ids ||
           staged_ids->size() > (size_t)INT_MAX || drift_ids->size() > (size_t)INT_MAX) {return false;}
        const int local_count = ghost_get_num_local();
        int previous = -1;
        for(const int index : *drift_ids) {
            if(index < 0 || index >= local_count || index <= previous) {return false;}
            previous = index;
        }
        for(const int index : *staged_ids) {
            if(index < 0 || index >= local_count) {return false;}
        }
        edge_count = 0;
        for(const auto &row : *rows) {
            if(row.offset < 0 || row.length < 0 ||
               (size_t)row.length > (size_t)INT_MAX - edge_count) {return false;}
            const size_t offset = (size_t)row.offset, length = (size_t)row.length;
            if(row.storage == ModeBRowStorage::DeviceRows) {
                if(!retained || offset > retained->used || length > retained->used - offset ||
                   retained->used > retained->ids.extent(0) || retained->used > retained->keep.extent(0)) {return false;}
            } else if(row.storage == ModeBRowStorage::HostRows) {
                if(offset > staged_ids->size() || length > staged_ids->size() - offset) {return false;}
            } else {return false;}
            if(row.cache_offset >= 0) {
                const size_t destination = (size_t)row.cache_offset;
                if(!retained || destination > retained->ids.extent(0) ||
                   length > retained->ids.extent(0) - destination ||
                   destination > retained->keep.extent(0) ||
                   length > retained->keep.extent(0) - destination) {return false;}
            }
            edge_count += length;
        }
        if(edge_count == 0 && !drift_ids->empty()) {return false;}
        run_epoch = false;
        if(epoch_io) {
            if constexpr (!nlr_spec_modeb_fused_local_epoch_eligible_v<Spec>) {return false;}
            if constexpr (nlr_spec_modeb_fused_local_epoch_eligible_v<Spec>) {
                static_assert(std::is_trivially_copyable_v<IterScratch>, "native local epoch requires transferable scratch");
            }
            if(!epoch_io->particle_idx || !epoch_io->call_slot || !epoch_io->is_interior ||
               !epoch_io->cached_radius || (epoch_io->check_pos && !epoch_io->cached_pos) ||
               !epoch_io->radii || !epoch_io->scratch || !epoch_io->next_iter || !epoch_io->done) {return false;}
            for(size_t k = 0; k < rows->size(); ++k) {
                if(epoch_io->particle_idx[k] < 0 || epoch_io->particle_idx[k] >= local_count ||
                   epoch_io->call_slot[k] < 0) {return false;}
                run_epoch = run_epoch || epoch_io->is_interior[k] != 0;
            }
        }
        if constexpr (ModeBForeignDensityEligible<Spec>::value) {
            /* The existing row kernel also handles a mixed current-only sum;
             * Scalar rows MUST have is_interior==0 and do not run after_iter. */
            if(foreign.rows) {run_epoch = true;}
        }
        constexpr size_t cap = ModeBDeviceEvalPool::kRetainPinCapBytes;
        if(!(append(cursor, active_offset, rows->size(), sizeof(ActiveData), cap)
            && append(cursor, row_offset, rows->size(), sizeof(ModeBNativePairRow), cap)
            && append(cursor, ids_offset, staged_ids->size(), sizeof(int), cap)
            && append(cursor, drift_offset, drift_ids->size(), sizeof(int), cap))) {return false;}
        if(!layout_foreign(cursor) || !layout_owner_pack(cursor)) {return false;}
        if(!run_epoch) {return true;}
        return append(cursor, epoch_pidx, rows->size(), sizeof(int), cap)
            && append(cursor, epoch_cslot, rows->size(), sizeof(int), cap)
            && append(cursor, epoch_interior, rows->size(), sizeof(unsigned char), cap)
            && append(cursor, epoch_cached_r, rows->size(), sizeof(double), cap)
            && (!epoch_io->check_pos || append(cursor, epoch_cached_pos, rows->size(), 3u * sizeof(double), cap));
    }

    bool layout_outputs(size_t &cursor) {
        if(count() == 0) {return true;}
        constexpr size_t cap = ModeBDeviceEvalPool::kRetainPinCapBytes;
        if(!append(cursor, accum_offset, rows->size(), sizeof(AccumData), cap) ||
           !append(cursor, status_offset, 1u, sizeof(ModeBNativeBatchStatus), cap)) {return false;}
        if constexpr (ModeBForeignDensityEligible<Spec>::value) {
            if(owner_pack.rows && !append(cursor, owner_output_offset, owner_entry_count,
                    sizeof(typename ModeBForeignOwnerHost<Spec>::Packed), cap)) {return false;}
        }
        if(!run_epoch) {return true;}
        return append(cursor, epoch_radii, rows->size(), sizeof(double), cap)
            && append(cursor, epoch_scratch, rows->size(), sizeof(IterScratch), cap)
            && append(cursor, epoch_next, rows->size(), sizeof(int), cap)
            && append(cursor, epoch_done, rows->size(), sizeof(unsigned char), cap)
            && append(cursor, epoch_stop, 1u, sizeof(unsigned long long), cap);
    }

    bool layout_scratch(size_t &cursor) {
        if(count() == 0 || row_serial || run_epoch || owner_entry_rows == count()) {return true;}
        return append(cursor, scratch_offset, rows->size(), 32u * sizeof(AccumData),
                      ModeBDeviceEvalPool::kRetainCapBytes);
    }

    void pack(ModeBNativeBatchArena &arena) const {
        if(count() == 0) {return;}
        auto *base = static_cast<unsigned char*>(arena.pinned);
        memcpy(base + active_offset, actives, rows->size() * sizeof(ActiveData));
        memcpy(base + row_offset, rows->data(), rows->size() * sizeof(ModeBNativePairRow));
        if(!staged_ids->empty()) {memcpy(base + ids_offset, staged_ids->data(), staged_ids->size() * sizeof(int));}
        if(!drift_ids->empty()) {memcpy(base + drift_offset, drift_ids->data(), drift_ids->size() * sizeof(int));}
        if constexpr (ModeBForeignDensityEligible<Spec>::value) {
            if(foreign.rows) {
                if(!foreign.entries->empty()) {
                    memcpy(base + foreign_entries_offset, foreign.entries->data(),
                           foreign.entries->size() * sizeof(typename Spec::ModeBCacheEntry));
                    memcpy(base + foreign_indices_offset, foreign.owner_indices->data(),
                           foreign.owner_indices->size() * sizeof(int));
                }
                if(!foreign.scalar_accums->empty()) {memcpy(base + foreign_scalars_offset, foreign.scalar_accums->data(),
                                                         foreign.scalar_accums->size() * sizeof(AccumData));}
                if(!foreign.runs->empty()) {memcpy(base + foreign_runs_offset, foreign.runs->data(),
                                                foreign.runs->size() * sizeof(ModeBForeignDensityRun));}
                memcpy(base + foreign_rows_offset, foreign.rows->data(),
                       foreign.rows->size() * sizeof(ModeBForeignDensityRow));
            }
        }
        if constexpr (ModeBForeignDensityEligible<Spec>::value) {
            if(owner_pack.rows) {
                memcpy(base + owner_plan_offset, owner_pack.rows->data(),
                       owner_pack.rows->size() * sizeof(ModeBForeignOwnerPackRow));
                AccumData zero;
                Spec::zero_accum(zero);
                for(size_t k = 0; k < rows->size(); ++k) {
                    if((*owner_pack.rows)[k].output_offset >= 0) {
                        memcpy(base + accum_offset + k * sizeof(AccumData), &zero, sizeof(zero));
                    }
                }
            }
        }
        if(!has_numerical_work()) {
            AccumData zero;
            Spec::zero_accum(zero);
            for(size_t row = 0; row < rows->size(); ++row) {
                memcpy(base + accum_offset + row * sizeof(AccumData), &zero, sizeof(zero));
            }
        }
        if(run_epoch) {
            memcpy(base + epoch_pidx, epoch_io->particle_idx, rows->size() * sizeof(int));
            memcpy(base + epoch_cslot, epoch_io->call_slot, rows->size() * sizeof(int));
            memcpy(base + epoch_interior, epoch_io->is_interior, rows->size() * sizeof(unsigned char));
            memcpy(base + epoch_cached_r, epoch_io->cached_radius, rows->size() * sizeof(double));
            if(epoch_io->check_pos) {
                memcpy(base + epoch_cached_pos, epoch_io->cached_pos, rows->size() * 3u * sizeof(double));
            }
            memcpy(base + epoch_radii, epoch_io->radii, rows->size() * sizeof(double));
            memcpy(base + epoch_scratch, epoch_io->scratch, rows->size() * sizeof(IterScratch));
            /* Both numerical inputs and initial output identities travel in the
             * existing ONE H2D prefix. No memset/after_iter kernel is added. */
            memcpy(base + epoch_next, epoch_io->next_iter, rows->size() * sizeof(int));
            memset(base + epoch_done, 0, rows->size() * sizeof(unsigned char));
            const unsigned long long stop = 0;
            memcpy(base + epoch_stop, &stop, sizeof(stop));
        }
        const ModeBNativeBatchStatus zero{0, 0};
        memcpy(base + status_offset, &zero, sizeof(zero));
    }

    void enqueue(const typename Spec::DeviceContext &ctx, const typename Spec::CallScalars &cs,
                  unsigned int type_mask, mode_b_radius_policy_t radius_policy, double jscale,
                  ModeBNativeBatchArena &arena) const {
        if(!has_numerical_work()) {return;}
        if(!arena.queued) {
            gizmo_fatal_hard_exit_reviewed(7791, "native Mode B evaluation preceded input submission",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        auto *base = static_cast<unsigned char*>(arena.device);
        auto *status = reinterpret_cast<ModeBNativeBatchStatus*>(base + status_offset);
        try {
            if(!drift_ids->empty()) {
                const int result = drift_particles_device_unique_async(
                    reinterpret_cast<const int*>(base + drift_offset), (int)drift_ids->size(),
                    arena.owner.ti_current, &status->outside, true, nullptr, true, 0, &status->advanced);
                if(result != 0) {
                    gizmo_fatal_hard_exit_reviewed(7791, "native Mode B canonical drift was refused after submission",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
            }
            ModeBNativePairRows native;
            native.rows = reinterpret_cast<const ModeBNativePairRow*>(base + row_offset);
            native.staged_ids = reinterpret_cast<const int*>(base + ids_offset);
            native.retained_ids = retained ? retained->ids.data() : nullptr;
            native.retained_keep = retained ? retained->keep.data() : nullptr;
            native.type_mask = type_mask;
            native.search_mode = Spec::search_mode;
            native.radius_policy = radius_policy;
            native.jscale = jscale;
            ModeBForeignOwnerDevice<Spec> owner_view;
            if constexpr (ModeBForeignDensityEligible<Spec>::value) {
                if(owner_pack.rows) {
                    owner_view.rows = reinterpret_cast<const ModeBForeignOwnerPackRow*>(base + owner_plan_offset);
                    owner_view.output = reinterpret_cast<typename ModeBForeignOwnerHost<Spec>::Packed*>(base + owner_output_offset);
                    if(owner_entry_count) {
                        launch_modeb_foreign_owner_pack_kernel<Spec>(Kokkos::DefaultExecutionSpace(), ctx,
                                                                    native, owner_view, count(), owner_pack_width);
                    }
                    if(owner_entry_rows == count()) {return;} /* pack INSTEAD of pair */
                }
            }
            ModeBForeignDensityDevice<Spec> foreign_view;
            if constexpr (ModeBForeignDensityEligible<Spec>::value) {
                if(foreign.rows) {
                    foreign_view.entries = reinterpret_cast<const typename Spec::ModeBCacheEntry*>(base + foreign_entries_offset);
                    foreign_view.scalar_accums = reinterpret_cast<const AccumData*>(base + foreign_scalars_offset);
                    foreign_view.owner_indices = reinterpret_cast<const int*>(base + foreign_indices_offset);
                    foreign_view.runs = reinterpret_cast<const ModeBForeignDensityRun*>(base + foreign_runs_offset);
                    foreign_view.rows = reinterpret_cast<const ModeBForeignDensityRow*>(base + foreign_rows_offset);
                }
            }
            if constexpr (nlr_spec_modeb_fused_local_epoch_eligible_v<Spec>) {
                if(run_epoch) {
                    launch_modeb_pair_eval_local_epoch_kernel<Spec, typename Spec::DeviceContext, true>(
                        Kokkos::DefaultExecutionSpace(), ctx,
                        reinterpret_cast<const ActiveData*>(base + active_offset), nullptr, nullptr,
                        reinterpret_cast<AccumData*>(base + accum_offset), nullptr, 0u, count(), cs,
                        reinterpret_cast<const int*>(base + epoch_pidx),
                        reinterpret_cast<const int*>(base + epoch_cslot),
                        reinterpret_cast<const unsigned char*>(base + epoch_interior),
                        reinterpret_cast<const double*>(base + epoch_cached_r),
                        epoch_io->check_pos ? reinterpret_cast<const double*>(base + epoch_cached_pos) : nullptr,
                        reinterpret_cast<double*>(base + epoch_radii),
                        reinterpret_cast<IterScratch*>(base + epoch_scratch),
                        reinterpret_cast<int*>(base + epoch_next),
                        reinterpret_cast<unsigned char*>(base + epoch_done),
                        reinterpret_cast<unsigned long long*>(base + epoch_stop),
                        epoch_io->iter_index, epoch_io->this_task, epoch_io->ti_current,
                        epoch_io->envelope_mode, epoch_io->check_pos, native, foreign_view);
                    return;
                }
            }
            AccumData *scratch = row_serial ? nullptr : reinterpret_cast<AccumData*>(base + scratch_offset);
            launch_modeb_pair_eval_kernel<Spec, typename Spec::DeviceContext, false, true>(
                Kokkos::DefaultExecutionSpace(), ctx, reinterpret_cast<const ActiveData*>(base + active_offset),
                nullptr, nullptr, reinterpret_cast<AccumData*>(base + accum_offset), scratch,
                nullptr, 0u, count(), cs, native, owner_view);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(7791, "native Mode B evaluation failed after submission",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
    }

    void results(const ModeBNativeBatchArena &arena, AccumData *out) const {
        if(count() == 0) {return;}
        const auto *base = static_cast<const unsigned char*>(arena.pinned);
        ModeBNativeBatchStatus status;
        memcpy(&status, base + status_offset, sizeof(status));
        if((status.outside != 0 && status.outside != 1) ||
           (status.advanced != 0 && status.advanced != 1) || arena.queued || !out) {
            gizmo_fatal_hard_exit_reviewed(7791, "invalid native Mode B completion status",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        if(status.outside) {DomainExtentOutgrownLocal = 1;}
        if(status.advanced) {
            gpu_particles_arena_invalidate();
#if BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
            gizmo_note_device_geometry_write();
#endif
            host_walk_shadow_mark_dirty_epoch();
        }
        memcpy(out, base + accum_offset, rows->size() * sizeof(AccumData));
        if constexpr (ModeBForeignDensityEligible<Spec>::value) {
            if(owner_pack.rows && owner_entry_count) {
                memcpy(owner_pack.output, base + owner_output_offset,
                       owner_entry_count * sizeof(typename ModeBForeignOwnerHost<Spec>::Packed));
            }
        }
        if(run_epoch) {
            memcpy(epoch_io->radii, base + epoch_radii, rows->size() * sizeof(double));
            memcpy(epoch_io->scratch, base + epoch_scratch, rows->size() * sizeof(IterScratch));
            memcpy(epoch_io->next_iter, base + epoch_next, rows->size() * sizeof(int));
            memcpy(epoch_io->done, base + epoch_done, rows->size() * sizeof(unsigned char));
            unsigned long long packed;
            memcpy(&packed, base + epoch_stop, sizeof(packed));
            epoch_io->stop_code = static_cast<int>(packed >> 32);
            epoch_io->stop_particle = epoch_io->stop_code > 0
                ? static_cast<int>(static_cast<unsigned int>(packed & 0xffffffffULL)) : -1;
        }
    }
};

/* All refusals precede the first submission. Both roles borrow only this
 * arena's pinned snapshots while GPU work is live, and retire together before
 * the original final peer reply is sent. */
template<typename Spec, typename Progress>
static bool mode_b_native_evaluate_roles(
    ModeBNativeRows &owner, ModeBNativeBatchRole<Spec> &peer,
    ModeBNativeBatchRole<Spec> &self,
    const typename Spec::DeviceContext &ctx, const typename Spec::CallScalars &cs,
    unsigned int type_mask, mode_b_radius_policy_t policy, double jscale,
    typename Spec::AccumData *peer_out, typename Spec::AccumData *self_out,
    Progress &&progress)
{
    if(!owner.in_use || owner.queued || owner.ti_current != All.Ti_Current ||
       owner.layout.generation != particle_arena::layout_stamp().generation ||
       ctx.P != P || !nlr_spec_mode_b_device_eval_allowed<Spec>(ctx) ||
       (peer.count() && !peer_out) || (self.count() && !self_out) ||
       peer.count() > INT_MAX - self.count()) {return false;}
    size_t cursor = 0;
    if(!peer.layout_inputs(cursor) || !self.layout_inputs(cursor)) {return false;}
    if(!peer.has_numerical_work() && !self.has_numerical_work()) {
        for(int row = 0; row < peer.count(); ++row) {Spec::zero_accum(peer_out[row]);}
        for(int row = 0; row < self.count(); ++row) {Spec::zero_accum(self_out[row]);}
        for(auto *role : {&peer, &self}) {
            if(role->epoch_io && role->count() > 0) {
                memset(role->epoch_io->done, 0, (size_t)role->count() * sizeof(unsigned char));
                role->epoch_io->stop_code = 0; role->epoch_io->stop_particle = -1;
            }
        }
        progress();
        return true;
    }
    const size_t output_offset = cursor;
    if(!peer.layout_outputs(cursor) || !self.layout_outputs(cursor)) {return false;}
    const size_t pinned_bytes = cursor;
    if(!peer.layout_scratch(cursor) || !self.layout_scratch(cursor)) {return false;}
    if(((peer.drift_ids && !peer.drift_ids->empty()) ||
        (self.drift_ids && !self.drift_ids->empty())) && gpu_drift_prepare_unique_async() != 0) {return false;}
    ModeBNativeBatchArena arena(owner);
    if(!arena.reserve(cursor, pinned_bytes)) {return false;}
    /* Initialize alignment gaps too: one H2D also carries empty-role identities
     * and both status words, rather than adding separate memset kernels. */
    memset(arena.pinned, 0, pinned_bytes);
    peer.pack(arena);
    self.pack(arena);
    arena.enqueue_inputs(pinned_bytes);
    peer.enqueue(ctx, cs, type_mask, policy, jscale, arena);
    self.enqueue(ctx, cs, type_mask, policy, jscale, arena);
    arena.enqueue_outputs(output_offset, pinned_bytes - output_offset);
    progress();
    arena.complete(peer.count() + self.count());
    peer.results(arena, peer_out);
    self.results(arena, self_out);
    return true;
}

struct ModeBNeighborIndexCache {
    struct HashSlot {
        uint32_t epoch;
        int key;
        int slot;
    };
    uint32_t current_epoch = 0;
    std::vector<HashSlot> table;
    std::vector<size_t> row_offsets;
    std::vector<int> pair_slots;
    std::vector<int> unique_indices;
    size_t last_local_pairs = 0;

    int find_slot(int j) const
    {
        const size_t mask = table.size() - 1;
        size_t h = ((uint32_t)j * 2654435761u) & mask;
        while(table[h].epoch == current_epoch) {
            if(table[h].key == j) {return table[h].slot;}
            h = (h + 1) & mask;
        }
        return -1;
    }

    template<typename GetCandSpan>
    bool build(int n, int local_count, const GetCandSpan& get_cands, bool allow_gpu_pack = false)
    {
        last_local_pairs = 0;
        if(n < (allow_gpu_pack ? 1 : 16) || local_count <= 0) {return false;}
        size_t total_pairs = 0;
        for(int aa = 0; aa < n; ++aa) {total_pairs += (size_t)std::max(0, get_cands(aa).second);}
        if(total_pairs < 4096u) {return false;}
        const size_t max_unique = std::min(total_pairs, (size_t)local_count);
        if(max_unique > ((size_t)1 << 20) || total_pairs > ((size_t)1 << 22)) {return false;}
        size_t need_cap = 16;
        while(need_cap < max_unique * 2) {need_cap <<= 1;}
        const bool resized = need_cap > table.size();
        if(resized) {
            table.assign(need_cap, HashSlot{0, -1, -1});
        }
        if(++current_epoch == 0) {
            for(auto& e : table) {e.epoch = 0;}
            current_epoch = 1;
        }
        const size_t mask = table.size() - 1;
        row_offsets.resize((size_t)n + 1);
        pair_slots.clear();
        pair_slots.reserve(total_pairs);
        unique_indices.clear();
        size_t local_pairs = 0;
        for(int aa = 0; aa < n; ++aa) {
            row_offsets[aa] = pair_slots.size();
            const auto span = get_cands(aa);
            for(int k = 0; k < span.second; ++k) {
                const int j = span.first[k];
                if(j < 0 || j >= local_count) {
                    pair_slots.push_back(-1);
                    continue;
                }
                ++local_pairs;
                size_t h = ((uint32_t)j * 2654435761u) & mask;
                while(table[h].epoch == current_epoch && table[h].key != j) {
                    h = (h + 1) & mask;
                }
                if(table[h].epoch != current_epoch) {
                    table[h].epoch = current_epoch;
                    table[h].key = j;
                    table[h].slot = (int)unique_indices.size();
                    unique_indices.push_back(j);
                }
                pair_slots.push_back(table[h].slot);
            }
        }
        row_offsets[n] = pair_slots.size();
        last_local_pairs = local_pairs;
        const bool host_reuse_ok = (n >= 16) && !unique_indices.empty() && local_pairs >= 2 * unique_indices.size();
        const bool gpu_gather_ok = allow_gpu_pack && unique_indices.size() >= 1024u;
        const bool reuse_ok = host_reuse_ok || gpu_gather_ok;
        if(!reuse_ok && table.capacity() > ((size_t)1 << 16)) {
            std::vector<HashSlot>().swap(table);
            std::vector<int>().swap(pair_slots);
            std::vector<int>().swap(unique_indices);
        }
        return reuse_ok;
    }
};

ModeBNeighborIndexCache mode_b_neighbor_indices;

template<typename Spec, typename = void>
struct NlrHasModeBCacheEntry : std::false_type {};

template<typename Spec>
struct NlrHasModeBCacheEntry<Spec, std::void_t<typename Spec::ModeBCacheEntry>> : std::true_type {};

template<typename Spec>
constexpr bool nlr_mode_b_cache_eligible = NlrHasModeBCacheEntry<Spec>::value &&
    Spec::write_pattern == WritePattern::ActiveReduceOnly &&
    !nlr_spec_writes_neighbour_motion_v<Spec> &&
    !nlr_spec_has_bind_active_to_eval_context_v<Spec>;

template<typename Entry>
struct ModeBNeighborEntries {
    std::vector<Entry> host;
    Kokkos::View<Entry*, GIZMO_KOKKOS_PINNED_HOST_SPACE> pinned;
    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE> indices;
    Kokkos::View<Entry*, GIZMO_KOKKOS_DEVICE_SPACE> dev_entries;
    ModeBNativeRows native;
    bool device_in_use = false;

    template<typename Spec, typename DeviceCtx>
    const Entry* pack_device(const DeviceCtx& ctx, const std::vector<int>& unique)
    {
        using Exec = Kokkos::DefaultExecutionSpace;
        constexpr bool device_accessible = Kokkos::SpaceAccessibility<Exec, GIZMO_KOKKOS_DEVICE_SPACE>::accessible;
        constexpr bool pinned_host_accessible = Kokkos::SpaceAccessibility<Kokkos::DefaultHostExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
        if constexpr (device_accessible && pinned_host_accessible) {
            const int count = (int)unique.size();
            if(count < 1024 || gizmo_gpu_default_space_is_host()) {return nullptr;}
            struct BusyGuard {
                bool& f;
                explicit BusyGuard(bool& flag) : f(flag) {f = true;}
                ~BusyGuard() {f = false;}
            } guard(device_in_use);
            const bool grow_indices = indices.extent(0) < unique.size();
            const bool grow_entries = dev_entries.extent(0) < unique.size();
            const size_t bytes = unique.size() * ((grow_indices ? sizeof(int) : 0) + (grow_entries ? sizeof(Entry) : 0));
            if(bytes && !gizmo_device_has_room(bytes, 0.5)) {return nullptr;}
            const Exec exec;
            try {
                GIZMO_GPU_ENSURE_ALL_FRESH();
                if(pinned.extent(0) < unique.size()) {
                    pinned = decltype(pinned)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "modeb_cache_entries"), count);
                }
                if(grow_indices) {
                    indices = decltype(indices)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "modeb_cache_indices"), count);
                }
                if(grow_entries) {
                    dev_entries = decltype(dev_entries)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "modeb_cache_device_entries"), count);
                }
                int *d_indices = indices.data();
                Entry *dst = dev_entries.data();
                using Mem = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                Kokkos::deep_copy(exec, Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Mem>(d_indices, count),
                                  Kokkos::View<const int*, Kokkos::HostSpace, Mem>(unique.data(), count));
                Kokkos::parallel_for("modeb_cache_pack", Kokkos::RangePolicy<Exec, Kokkos::IndexType<int>>(exec, 0, count),
                    KOKKOS_LAMBDA(int k) {Spec::pack_mode_b_cache_entry(ctx, d_indices[k], dst[k]);});
                using HostEntries = Kokkos::View<Entry*, Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE, Mem>;
                using DeviceEntries = Kokkos::View<const Entry*, Kokkos::LayoutRight, GIZMO_KOKKOS_DEVICE_SPACE, Mem>;
                const HostEntries pinned_sub(pinned.data(), count);
                const DeviceEntries dev_sub(dst, count);
                Kokkos::deep_copy(exec, pinned_sub, dev_sub);
                exec.fence("modeb_cache_pack");
                if(gizmo_gpu_check_last_error("modeb_cache_pack", count, 0) == 0) {return pinned.data();}
            } catch(...) {
                try { exec.fence("modeb_cache_pack_recover"); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(7791, "modeb_cache_pack: recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
            }
        }
        return nullptr;
    }
};

template<typename Entry>
ModeBNeighborEntries<Entry> mode_b_neighbor_entries;

template<typename Spec, bool Eligible = nlr_mode_b_cache_eligible<Spec> &&
                                       nlr_spec_modeb_fused_filter_eval_eligible_v<Spec> &&
                                       nlr_local_epochs<Spec>::value &&
                                       std::is_same_v<typename Spec::ScatterData, NoScatter>>
struct ModeBNativeRowsLease {
    ModeBNativeRows *owner = nullptr;
    explicit ModeBNativeRowsLease(bool, size_t) {}
};

template<typename Spec>
struct ModeBNativeRowsLease<Spec, true> {
    using Entry = typename Spec::ModeBCacheEntry;
    ModeBNativeRows *owner = nullptr;

    explicit ModeBNativeRowsLease(bool enabled, size_t regions) {
        if(!enabled || !gizmo_particle_storage_device_reads_in_place() ||
           gizmo_gpu_memory_is_host_coherent() || gizmo_gpu_default_space_is_host() ||
           All.GPUDriftOffloadMinCount == INT_MAX) {return;}
#ifdef _OPENMP
        if(omp_in_parallel() || omp_get_level() != 0) {return;}
#endif
        auto &entries = mode_b_neighbor_entries<Entry>;
        if(entries.native.in_use) {return;}
        owner = &entries.native;
        owner->regions = regions;
        owner->ti_current = All.Ti_Current;
        owner->layout = particle_arena::layout_stamp();
        owner->in_use = true;
    }

    ModeBNativeRowsLease(const ModeBNativeRowsLease&) = delete;
    ModeBNativeRowsLease& operator=(const ModeBNativeRowsLease&) = delete;

    ~ModeBNativeRowsLease() {
        if(!owner) {return;}
        if(owner->queued) {
            try {Kokkos::DefaultExecutionSpace().fence("modeb_native_rows_drain");}
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(7791, "native Mode B row drain failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            if(gizmo_gpu_check_last_error("modeb_native_rows_drain", 0, 0) != 0) {
                gizmo_fatal_hard_exit_reviewed(7791, "native Mode B row producer failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            owner->queued = false;
        }
        for(auto &buffer : owner->buffers) {buffer.used = 0;}
        owner->regions = 0;
        owner->in_use = false;
    }
};

template<typename Spec>
void release_mode_b_neighbor_entries()
{
    if constexpr (NlrHasModeBCacheEntry<Spec>::value) {
        auto &entries = mode_b_neighbor_entries<typename Spec::ModeBCacheEntry>;
        if(!entries.native.in_use) {entries = {};}
    }
}

template<typename Spec>
int nlr_trim_mode_b_cache_for()
{
    if constexpr (NlrHasModeBCacheEntry<Spec>::value) {
        auto& entries = mode_b_neighbor_entries<typename Spec::ModeBCacheEntry>;
        if(!entries.device_in_use && !entries.native.in_use &&
           (entries.indices.extent(0) > 0 || entries.dev_entries.extent(0) > 0 ||
            entries.native.capacity_bytes() > 0)) {
            Kokkos::fence("nlr_mode_b_neighbor_cache_trim");
            entries.indices = {};
            entries.dev_entries = {};
            std::vector<ModeBNativeRowBuffer>().swap(entries.native.buffers);
            return 1;
        }
    }
    return 0;
}
}  // namespace
#endif

void nlr_mode_b_neighbor_cache_release(void)
{
    g_mode_b_eval_pool.release();
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    mode_b_neighbor_indices = {};
    release_mode_b_neighbor_entries<DensitySpec>();
#ifdef SINK_PARTICLES
    release_mode_b_neighbor_entries<SinkEnv1Spec>();
#if defined(SINK_GRAVACCRETION) && (SINK_GRAVACCRETION == 0)
    release_mode_b_neighbor_entries<SinkEnv2Spec>();
#endif
#endif
#endif
}

/* Evaluates pair_kernel POST-DRIFT for a precomputed ActiveData[] paired with
 * candidate lists. Caller is responsible for having frozen actives[] before
 * any drift, and for having drifted the candidate union before calling.
 *
 * Decoupled from args.active_list: works for self-rank (actives built from
 * args.active_list) and peer-rank (actives built from received envelopes).
 * Same KOKKOS_INLINE_FUNCTION Spec::load_neighbor + Spec::pair_kernel either
 * way.
 */
template <typename Spec, typename DeviceCtx, typename GetCandSpan>
static void evaluate_pairs_post_drift_with_getter(const DeviceCtx& ctx,
                                                  const typename Spec::ActiveData *actives,
                                                  int N,
                                                  GetCandSpan&& get_cands,
                                                  typename Spec::AccumData *accums,
                                                  const typename Spec::CallScalars& cs,
                                                  EvalOMPPolicy eval_policy,
                                                  ModeBNeighborCacheSnapshot *retain = nullptr,
                                                  const void *local_epoch_entries = nullptr)
{
    using NeighborData = typename Spec::NeighborData;
    using ScatterData  = typename Spec::ScatterData;
    const struct GxMotionTargetSet motion_targets = gx_motion_target_view();

    constexpr bool mode_b_dev_eligible =
        Spec::write_pattern == WritePattern::ActiveReduceOnly &&
        nlr_spec_modeb_eval_omp<Spec>() != ModeBEvalOMP::SerialOnly &&
        sizeof(typename Spec::AccumData) <= 512u &&
        (nlr_spec_mode_b_device_eval_supported_v<Spec> ||
         (!nlr_spec_writes_neighbour_motion_v<Spec> &&
          nlr_mode_a_pair_policy<Spec>() != ModeAPairAssignment::RowSerial &&
          !nlr_spec_has_bind_active_to_eval_context_v<Spec> &&
          nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 &&
          Spec::search_mode == MODE_B_SEARCH_SYMMETRIC));
    if constexpr (mode_b_dev_eligible) {
        constexpr bool use_row_serial =
            (nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::RowSerial) ||
            (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly);
        const bool discrete_hbm = !gizmo_gpu_memory_is_host_coherent();
        const int mode_b_min_n = (use_row_serial && nlr_spec_modeb_omp_work_per_active_v<Spec> < 64)
            ? (discrete_hbm ? 32 : 64) : 1;
        const int mode_b_min_pairs = discrete_hbm ? 1024 : 4096;
        if(gizmo_particle_storage_is_device_resident() && !gizmo_gpu_default_space_is_host() &&
           ctx.P == P && N >= mode_b_min_n &&
#ifdef _OPENMP
           !omp_in_parallel() && omp_get_level() == 0 &&
#endif
           nlr_spec_mode_b_device_eval_allowed<Spec>(ctx)) {
            size_t est_pairs = 0;
            bool valid = true;
            for(int aa = 0; aa < N; aa++) {
                const int len = get_cands(aa).second;
                if(len < 0 || est_pairs + (size_t)len > (size_t)INT_MAX) {valid = false; break;}
                est_pairs += (size_t)len;
            }
            if(valid && est_pairs >= (size_t)mode_b_min_pairs) {
                try {
                    std::vector<int> d_off((size_t)N + 1, 0), d_cands;
                    d_cands.reserve(est_pairs);
                    for(int aa = 0; aa < N; aa++) {
                        const auto span = get_cands(aa);
                        if(span.second > 0) {d_cands.insert(d_cands.end(), span.first, span.first + span.second);}
                        d_off[(size_t)aa + 1] = (int)d_cands.size();
                    }
                    if(evaluate_pairs_mode_b_device<Spec>(ctx, actives, N, d_off, d_cands, accums, cs, mode_b_min_pairs)) {
                        return;
                    }
                } catch(const std::bad_alloc &) {
                    /* Host staging OOM: fall back directly to the in-place host evaluator below. */
                }
            }
        }
    }

    auto load_neighbor = [&](int, int, int j, const typename Spec::ActiveData& active) {
        return Spec::load_neighbor(ctx, j, IdentitySidecar{}, active);
    };

    auto evaluate = [&](const auto& load) {
        /* Per-active evaluation. Writes ONLY accums[aa] plus call-local scratch, so
         * distinct aa are independent — the invariant the BitwiseReadonly threading
         * below relies on. */
        auto eval_one = [&](int aa) {
            Spec::zero_accum(accums[aa]);
            ScatterData s{};                              /* NoScatter for ActiveReduceOnly */
            const auto span = get_cands(aa);
            const int *cands_ptr = span.first;
            const int  cands_len = span.second;
            if constexpr (nlr_spec_has_bind_active_to_eval_context_v<Spec>) {
                typename Spec::ActiveData a = actives[aa];
                Spec::bind_active_to_eval_context(ctx, a);
                for(int kk = 0; kk < cands_len; kk++) {
                    int j = cands_ptr[kk];
                    if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {gx_motion_target_mark(motion_targets, j);}
                    NeighborData nb = load(aa, kk, j, a);
                    Spec::pair_kernel(a, nb, accums[aa], s, cs);
                }
            } else {
                const auto& a = actives[aa];
                for(int kk = 0; kk < cands_len; kk++) {
                    int j = cands_ptr[kk];
                    if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {gx_motion_target_mark(motion_targets, j);}
                    NeighborData nb = load(aa, kk, j, a);
                    Spec::pair_kernel(a, nb, accums[aa], s, cs);
                }
            }
        };

        if constexpr (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly) {
            static_assert(!Spec::uses_ghost_writeback,
                          "BitwiseReadonly eval tier requires uses_ghost_writeback==false "
                          "(no j-side ghost scatter)");
        }
        const bool omp_eligible =
            (eval_policy == EvalOMPPolicy::AllowProduction) &&
            (nlr_spec_modeb_eval_omp<Spec>() != ModeBEvalOMP::SerialOnly);
        long long total_pairs = -1;
        long long eval_work = (long long)N * nlr_spec_modeb_omp_work_per_active_v<Spec>;
        if(omp_eligible && N >= 1 &&
           (N < 2 || !gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, eval_work)))
        {
            total_pairs = 0;
            for(int aa = 0; aa < N; aa++) {total_pairs += (long long)get_cands(aa).second;}
            const long long pair_equiv = total_pairs / 32;
            if(pair_equiv > eval_work) {eval_work = pair_equiv;}
        }
        const int max_thr = std::max(1, gizmo_host_thread_count());
        const bool eval_use_omp  =
            (N >= 2) && omp_eligible &&
            gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, eval_work);

#ifdef _OPENMP
        /* When N is much smaller than thread count (e.g. 1-8 active sinks on 36T Grace)
         * but candidate lists are large, parallelize across disjoint candidate slices of
         * each active and merge thread-local AccumData in deterministic thread order.
         * Restricted to EpsilonAtomic specs so BitwiseReadonly specs preserve exact serial
         * candidate reduction order regardless of thread count. */
        if constexpr (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::EpsilonAtomic) {
        if(omp_eligible && max_thr > 1 && N >= 1 && N < max_thr / 2) {
            if(total_pairs < 0) {
                total_pairs = 0;
                for(int aa = 0; aa < N; aa++) {total_pairs += (long long)get_cands(aa).second;}
            }
            if(total_pairs >= 4096LL) {
                using AccumData = typename Spec::AccumData;
                const int nthr = max_thr;
                std::vector<AccumData> tacc((size_t)nthr);
                for(int aa = 0; aa < N; aa++) {
                    const auto span = get_cands(aa);
                    const int *cands_ptr = span.first;
                    const int  cands_len = span.second;
                    if(cands_len < 2048) {
                        eval_one(aa);
                        continue;
                    }
                    Spec::zero_accum(accums[aa]);
                    typename Spec::ActiveData a_bound = actives[aa];
                    if constexpr (nlr_spec_has_bind_active_to_eval_context_v<Spec>) {
                        Spec::bind_active_to_eval_context(ctx, a_bound);
                    }
                    const auto& a_ref = a_bound;
                    int used_threads = 0;
#pragma omp parallel num_threads(nthr)
                    {
                        const int tid = omp_get_thread_num();
                        const int actual_nthr = omp_get_num_threads();
#pragma omp single nowait
                        used_threads = actual_nthr;
                        AccumData &la = tacc[(size_t)tid];
                        Spec::zero_accum(la);
                        ScatterData s{};
                        const int k0 = (int)((long long)cands_len * tid / actual_nthr);
                        const int k1 = (int)((long long)cands_len * (tid + 1) / actual_nthr);
                        for(int kk = k0; kk < k1; kk++) {
                            int j = cands_ptr[kk];
                            if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {gx_motion_target_mark(motion_targets, j);}
                            NeighborData nb = load(aa, kk, j, a_ref);
                            Spec::pair_kernel(a_ref, nb, la, s, cs);
                        }
                    }
                    for(int th = 0; th < used_threads; th++) {Spec::merge_accum(accums[aa], tacc[(size_t)th]);}
                }
                return;
            }
        }
        }
#endif

        if(eval_use_omp) {
            const int omp_chunk = nlr_modeb_omp_chunk(N, MODEB_OMP_CHUNK_ACTIVE);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, omp_chunk)
#endif
            for(int aa = 0; aa < N; aa++) eval_one(aa);
        } else {
            for(int aa = 0; aa < N; aa++) eval_one(aa);
        }
    };

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if constexpr (nlr_mode_b_cache_eligible<Spec>) {
        using Entry = typename Spec::ModeBCacheEntry;
        if(local_epoch_entries && N == 1) {
            const auto *packed = static_cast<const Entry *>(local_epoch_entries);
            evaluate([&](int aa, int k, int j, const typename Spec::ActiveData& active) -> NeighborData {
                const int slot = mode_b_neighbor_indices.find_slot(j);
                return slot >= 0 ? Spec::load_neighbor_cached(ctx, j, packed[slot]) : load_neighbor(aa, k, j, active);
            });
            return;
        }
        /* The shared cache must stay outside OpenMP regions, including serialized ones.
         * Keep ForceSerialReference local epochs without a retained snapshot on the direct evaluator. */
        if(N >= 1 && eval_policy != EvalOMPPolicy::ForceSerialReference &&
#ifdef _OPENMP
           !omp_in_parallel() && omp_get_level() == 0 &&
#endif
           ctx.P == P && gizmo_particle_storage_is_device_resident() && gizmo_gpu_memory_is_host_coherent()) {
            auto& cache = mode_b_neighbor_indices;
            auto& entries = mode_b_neighbor_entries<Entry>;
            const bool allow_gpu_pack = !gizmo_gpu_default_space_is_host();
            const Entry *packed = nullptr;
            try {
                if(cache.build(N, std::min(ghost_get_num_local(), ctx.num_total), get_cands, allow_gpu_pack)) {
                    const auto& unique = cache.unique_indices;
                    const int count = (int)unique.size();
                    packed = entries.template pack_device<Spec>(ctx, unique);
                    if(!packed && count > 0 && N >= 16 && cache.last_local_pairs >= 2 * unique.size()) {
                        if(entries.host.size() < unique.size()) {entries.host.resize(count);}
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(eval_policy == EvalOMPPolicy::AllowProduction && gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, count))
#endif
                        for(int k = 0; k < count; ++k) {Spec::pack_mode_b_cache_entry(ctx, unique[k], entries.host[k]);}
                        packed = entries.host.data();
                    }
                }
            } catch(const std::bad_alloc &) {}
            if(packed) {
                if(retain) {*retain = {packed, cache.current_epoch};}
                evaluate([&](int aa, int k, int j, const typename Spec::ActiveData& active) -> NeighborData {
                    const int slot = cache.pair_slots[cache.row_offsets[aa] + k];
                    return slot >= 0 ? Spec::load_neighbor_cached(ctx, j, packed[slot]) : load_neighbor(aa, k, j, active);
                });
                return;
            }
        }
    }
#endif

    (void)retain; (void)local_epoch_entries;
    evaluate(load_neighbor);
}

template <typename Spec, typename DeviceCtx>
static void evaluate_pairs_post_drift(const DeviceCtx& ctx,
                                       const typename Spec::ActiveData *actives,
                                       int N,
                                       const std::vector<std::vector<int>>& per_active_cands,
                                       typename Spec::AccumData *accums,
                                       const typename Spec::CallScalars& cs,
                                       EvalOMPPolicy eval_policy,
                                       ModeBNeighborCacheSnapshot *retain = nullptr)
{
    evaluate_pairs_post_drift_with_getter<Spec>(
        ctx, actives, N,
        [&](int aa) -> std::pair<const int *, int> {
            const auto& v = per_active_cands[aa];
            return {v.data(), (int)v.size()};
        },
        accums, cs, eval_policy, retain);
}

/* ============================================================================
 * run_mode_b_local<Spec> — single-rank Mode B path.
 *
 * Three-epoch staging contract (matches Mode A timing exactly except step 3
 * runs host-side per query instead of inside a Kokkos kernel):
 *   (1) host pre-drift: Spec::search_radius  → radii[num_active]
 *   (2) host pre-drift: Spec::populate_call_scalars → CallScalars cs
 *   (3) host post-drift: Spec::load_active per query (KOKKOS_INLINE_FUNCTION
 *                         invoked host-side; same UVM/Pos epoch as Mode A's
 *                         device kernel)
 *
 * No Kokkos kernels in this path → no fence (project rule from contract).
 * No GPU NGL build, no SIDX, no arena_acquire — Mode B's whole point is
 * escaping that overhead for tiny-N.
 * ========================================================================== */

/* Helper: build the host-frozen ActiveData[] for self-rank actives. Called
 * BEFORE any drift so the active snapshot matches the legacy pack_query
 * epoch. (Note: this is NOT the same epoch as Mode A's device-staged
 * load_active post-NGL-build; documented at run_neighbor_loop dispatch site.)
 */
template <typename Spec, typename DeviceCtx>
static void build_self_actives_host_pre_drift(
    const neighbor_loop_args& args,
    const DeviceCtx& ctx,
    const double *radii,
    const typename Spec::CallScalars& cs,
    typename Spec::ActiveData *actives_out)
{
    const int N = args.num_active;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) N))
#endif
    for(int aa = 0; aa < N; aa++) {
        const int slot = args.active_call_slot ? args.active_call_slot[aa] : aa;
        actives_out[aa] = Spec::load_active(ctx, slot, args.active_list[aa],
                                             radii[aa], cs);
    }
}

template <typename Spec>
static void run_mode_b_local(const neighbor_loop_args& args, const double *radii)
{
    using ActiveData = typename Spec::ActiveData;
    using AccumData  = typename Spec::AccumData;
    using DeviceCtx  = typename Spec::DeviceContext;

    const int N = args.num_active;
    if(N <= 0) {
        /* Local-zero is legitimate (caller may enter unconditionally if
         * global_num_active > 0 — multi-rank Mode B requires that). */
        return;
    }

    /* (1) Radii are runner-staged and passed in; pointer is call-lifetime
     * only (do not store). See run_neighbor_loop contract in the header. */

    /* (2) Host pre-drift: per-call scalar globals into POD. */
    typename Spec::CallScalars cs = Spec::populate_call_scalars(args);

    DeviceCtx ctx;
    ctx.P         = args.P;
    ctx.CellP     = args.CellP;
    ctx.P_write   = args.P;
    ctx.num_total = args.num_total;
    ctx.host_only = 1;
    static_assert(std::is_base_of<NeighborLoopDeviceContextBase, DeviceCtx>::value,
                  "Spec::DeviceContext must publicly derive from NeighborLoopDeviceContextBase");
    static_assert(std::is_trivially_copyable<DeviceCtx>::value,
                  "Spec::DeviceContext must be trivially copyable; the runner captures it by value into Kokkos device lambdas");
    if constexpr (nlr_spec_has_extended_device_context_v<Spec>) {
        Spec::populate_device_context(args, ctx);
    }
    NlrDeviceContextCleanupGuard<Spec> _nlr_dctx_cleanup_guard(args, ctx);
    /* A hook that could not stage its buffers has already asked for the stop.
     * This path is host-local with no collectives, so returning leaves no peer
     * waiting; the guard above releases whatever the hook did obtain. */
    if(ctx.populate_failed) { return; }

    /* Freeze active snapshots host-side BEFORE drift. */
    std::vector<ActiveData> actives(N);
    build_self_actives_host_pre_drift<Spec>(args, ctx, radii, cs, actives.data());

    /* Helper layout: collect → drift → evaluate. */
    std::vector<std::vector<int>> cand_modeB;
    const unsigned int modeb_type_mask = nlr_effective_neighbor_type_mask(args, Spec::neighbor_type_mask);
    std::vector<AccumData> accums(N);
    const bool try_fused_local =
        nlr_spec_modeb_fused_filter_eval_eligible_v<Spec> &&
        gizmo_particle_storage_is_device_resident() &&
        !gizmo_gpu_default_space_is_host() &&
        !gizmo_gpu_memory_is_host_coherent() &&
        ctx.P == P &&
        N >= nlr_spec_modeb_fused_min_n<Spec>() &&
#ifdef _OPENMP
        !omp_in_parallel() && omp_get_level() == 0 &&
#endif
        nlr_spec_mode_b_device_eval_allowed<Spec>(ctx);
    if(try_fused_local) {
        const int num_local = ghost_get_num_local();
        const double jscale = nlr_spec_symmetric_j_radius_scale<Spec>();
        const mode_b_radius_policy_t rpol = nlr_spec_modeb_sym_step_cache_policy_v<Spec>;
        cand_modeB.assign(N, std::vector<int>{});
        bool fused_done = false;
        if(num_local > 0) {
            if constexpr (!nlr_spec_writes_neighbour_mass<Spec>::value) {
                nlr_prepare_mode_b_particle_shadow<Spec>(N);
            }
            const bool use_omp = gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK,
                                                         (long long)N * nlr_spec_modeb_omp_work_per_active_v<Spec>);
            if(use_omp) { mode_b_host_tree_ensure_for_host_fallback_if_worth((long)N); }
            const int omp_chunk = nlr_modeb_omp_chunk(N, MODEB_OMP_CHUNK_ACTIVE);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, omp_chunk) if(use_omp)
#endif
            for(int aa = 0; aa < N; aa++) {
                const int i = args.active_list[aa];
                const double h_q = radii[aa];
                if(h_q <= 0) continue;
                std::vector<int>& cands = cand_modeB[aa];
                cands.reserve(64);
                double pos_arr[3] = {(double)args.P[i].Pos[0], (double)args.P[i].Pos[1], (double)args.P[i].Pos[2]};
                mode_b_local_neighbor_walk_raw(pos_arr, h_q, modeb_type_mask, Spec::search_mode, rpol, cands, jscale);
            }
            size_t total_raw = 0;
            std::vector<int> raw_off((size_t)N + 1u, 0);
            bool count_ok = true;
            for(int aa = 0; aa < N; aa++) {
                const size_t sz = cand_modeB[aa].size();
                if(total_raw + sz > (size_t)INT_MAX) { count_ok = false; break; }
                total_raw += sz;
                raw_off[(size_t)aa + 1u] = (int)total_raw;
            }
            const size_t min_raw = nlr_spec_modeb_fused_min_raw<Spec>();
            if(count_ok && total_raw >= min_raw) {
                std::vector<int> raw;
                raw.reserve(total_raw);
                std::vector<ModeBDeviceQuery> q((size_t)N);
                for(int aa = 0; aa < N; aa++) {
                    const int i = args.active_list[aa];
                    q[(size_t)aa].pos[0] = (double)args.P[i].Pos[0];
                    q[(size_t)aa].pos[1] = (double)args.P[i].Pos[1];
                    q[(size_t)aa].pos[2] = (double)args.P[i].Pos[2];
                    q[(size_t)aa].h_search = radii[aa];
                    raw.insert(raw.end(), cand_modeB[aa].begin(), cand_modeB[aa].end());
                }
                fused_done = evaluate_pairs_mode_b_device_fused<Spec>(
                    ctx, actives.data(), N, q.data(), raw_off.data(), raw.data(), total_raw,
                    modeb_type_mask, rpol, jscale, accums.data(), cs, min_raw);
            }
        }
        if(!fused_done) {
            drift_and_filter_candidates<Spec>(cand_modeB, modeb_type_mask, [&](int aa, double *pos, double &h_q) {
                const int i = args.active_list[aa];
                pos[0] = (double)args.P[i].Pos[0]; pos[1] = (double)args.P[i].Pos[1]; pos[2] = (double)args.P[i].Pos[2];
                h_q = radii[aa];
            });
            evaluate_pairs_post_drift<Spec>(ctx, actives.data(), N, cand_modeB, accums.data(), cs, EvalOMPPolicy::AllowProduction);
        }
    } else {
        {
            collect_candidates_pre_drift<Spec>(args, radii, modeb_type_mask,
                                                DispatchPath::ModeB_HostWalker, cand_modeB);
        }
        {
            drift_and_filter_candidates<Spec>(cand_modeB, modeb_type_mask, [&](int aa, double *pos, double &h_q) {
                const int i = args.active_list[aa];
                pos[0] = (double)args.P[i].Pos[0]; pos[1] = (double)args.P[i].Pos[1]; pos[2] = (double)args.P[i].Pos[2];
                h_q = radii[aa];
            });
        }
        {
            evaluate_pairs_post_drift<Spec>(ctx, actives.data(), N, cand_modeB, accums.data(), cs, EvalOMPPolicy::AllowProduction);
        }
    }

    /* Host writeback — same code path as Mode A's writeback. */
    nlr_apply_active_writebacks<Spec>(args, 0, N, accums.data());
}






/* ============================================================================
 * Mode B remote (multi-rank) helpers
 *
 * STRONG INVARIANT:
 *   collect-all → drift-union → evaluate-all on each rank.
 *
 * On each rank, the local pool is walked TWICE per call: once for this
 * rank's own self-pair queries (its own actives), and once for queries
 * received from peers. Both candidate sets must be collected pre-drift,
 * then the drift covers their UNION (idempotent so duplicates are free),
 * then evaluation runs post-drift.
 *
 * Sequence:
 *   stage 1 (active rank) build self radii, cs, frozen actives[]
 *   stage 2 (active rank) build envelopes, ALL peers in broadcast pattern
 *   stage 3 (this rank)   collect self candidates pre-drift
 *   stage 4 (collective)  exchange queries (peer-to-peer) -> recv envelopes
 *   stage 5 (this rank)   flatten envelopes to peer_actives[] + provenance[]
 *   stage 6 (this rank)   collect peer candidates pre-drift
 *   stage 7 (this rank)   drift the UNION of the self and peer candidate sets
 *   stage 8 (this rank)   evaluate self candidates
 *   stage 9 (this rank)   evaluate peer candidates
 *   stage 10 (collective) exchange replies (tree result is what ships)
 *   stage 11 (active rank) merge replies via Spec::merge_accum, ascending
 *                                  rank for FP-reproducible order
 *   stage 12 (active rank) writeback
 *
 * Note: the host-frozen actives[] match Mode B /
 * legacy pack_query epoch, NOT Mode A's device-staged post-NGL-build
 * epoch — the two active epochs are not bit-equivalent.
 * ========================================================================== */

/* ============================================================================
 * mode_b_remote_evaluate_into_buffer<Spec> — extracted helper.
 *
 * Mechanical refactor of the existing run_mode_b_remote_impl body, extracting
 * stages 1-12 (queries / collect / drift / evaluate / merge / replies / merge)
 * + the env-gated active_dumps diagnostic into a reusable helper. The caller
 * provides the output AccumData buffer; the helper does NOT call
 * Spec::apply_active_writeback. Final-only writeback decision stays with the
 * caller ("let the caller decide whether to call
 * apply_active_writeback").
 *
 * Two callers:
 *   - run_mode_b_remote_impl (non-iterative wrapper): allocates per-call
 *     AccumData buffer, calls helper (which emits dumps internally on its
 *     locally-built actives[] view), then runs apply_active_writeback.
 *   - nlr_iter_dispatch_subgroup_mode_b_remote (iterative dispatch): calls
 *     helper with driver-owned compacted AccumData buffer; runner does
 *     final-only apply_active_writeback after the iter loop. (Per-iter
 *     active_dumps emits are harmless: env-gated, only fire under spike-test
 *     flags.)
 *
 * Epoch order is preserved EXACTLY: build self/peer
 * queries -> collect all candidate sets pre-drift -> exchange -> drift union
 * -> evaluate -> exchange replies -> merge replies
 * in deterministic peer order. No re-derivation; line-for-line move from
 * the old impl.
 * ========================================================================== */
/* ============================================================================
 * Answering another rank's queries against this rank's particles.
 *
 * A rank that receives a batch of queries has to return one accumulator per
 * query, and there is more than one way to arrive at them.  The host way walks
 * the local tree per query into a candidate list, drifts whatever the walk
 * touched, and then runs the pair kernel over the list.  A device way walks and
 * evaluates in a single pass and never builds a list at all.
 *
 * The seam is drawn around ALL THREE steps rather than around the evaluation
 * alone, and that is the whole point: an evaluation-only hook would take the
 * candidate list as an argument, so any backend behind it would still have to
 * build one -- which is precisely the cost a fused walk exists to avoid.  Drawn
 * here, "how the neighbours are found" and "whether they are ever written down"
 * are the backend's business rather than the transport's.
 *
 * The transport around this -- envelope exchange, provenance, reply exchange,
 * the bounded round loop -- does not know which backend ran and must not learn.
 * There is one body of MPI choreography for the peer wire and it stays that way.
 * ========================================================================== */
/* Per-subgroup call-local receiver-side candidate cache for Mode-B Specs.
 * Uses an open-addressed table and flat candidate buffer bounded strictly by
 * kMaxBytes (32 MiB) with zero per-entry heap allocations. */
struct NlrModeBPeerIterCache {
    static constexpr size_t   kMaxBytes      = 32u << 20;
    static constexpr size_t   kMaxTableBytes = 8u << 20;
    static constexpr size_t   kMaxCandBytes  = kMaxBytes - kMaxTableBytes;
    struct Key {
        int     origin_rank = -1;
        int64_t cache_slot  = -1;
        bool valid() const { return origin_rank >= 0 && cache_slot >= 0; }
        bool operator==(const Key &o) const { return origin_rank == o.origin_rank && cache_slot == o.cache_slot; }
        bool operator!=(const Key &o) const { return !(*this == o); }
    };
    static inline Key empty_key() { return Key{-1, -1}; }
    static inline Key make_key(int origin_rank, int64_t cache_slot) {
        return Key{origin_rank, cache_slot};
    }
    static inline size_t hash_key(const Key &k, size_t mask) {
        uint64_t h = static_cast<uint64_t>(k.cache_slot) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(k.origin_rank)) * 0x9e3779b97f4a7c15ULL);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<size_t>(h) & mask;
    }
    struct Entry {
        Key      key{};
        uint32_t gen      = 0;
        int      cnt      = 0;
        size_t   off      = 0;
        double   h_cached = 0.0;
        double   pos[3]   = {0.0, 0.0, 0.0};
        ModeBRowStorage storage = ModeBRowStorage::HostRows;
    };
    std::vector<Entry> table;
    std::vector<int>   cand_data;
    uint32_t           cur_gen   = 1;
    size_t             n_entries = 0;
    bool               cand_full = false;
    ModeBNativeRows *native_owner = nullptr;
    size_t native_region = 0;

    void reset_generation() {
        cur_gen++;
        if(cur_gen == 0) {
            cur_gen = 1;
            for(Entry &e : table) { e.key = empty_key(); e.gen = 0; }
        }
        n_entries = 0;
        cand_data.clear();
        cand_full = false;
    }

    void release() {
        std::vector<Entry>().swap(table);
        std::vector<int>().swap(cand_data);
        cur_gen = 1;
        n_entries = 0;
        cand_full = false;
    }

    size_t capacity_bytes() const {
        const size_t native_bytes = native_owner && native_region < native_owner->buffers.size()
            ? native_owner->buffers[native_region].capacity_bytes() : 0;
        return table.capacity() * sizeof(Entry) + cand_data.capacity() * sizeof(int) + native_bytes;
    }

    const Entry *find(const Key &key, ModeBRowStorage storage = ModeBRowStorage::HostRows) const {
        if(table.empty() || !key.valid()) return nullptr;
        const size_t mask = table.size() - 1u;
        size_t idx = hash_key(key, mask);
        for(size_t step = 0; step < table.size(); step++) {
            const Entry &e = table[idx];
            if(e.gen != cur_gen) return nullptr;
            if(e.key == key) return e.storage == storage ? &e : nullptr;
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }

    bool ensure_table_capacity(size_t add_entries) {
        const size_t need = n_entries + add_entries;
        if(!table.empty() && need * 2u <= table.size()) return true;
        size_t new_sz = table.empty() ? 256u : table.size();
        while(new_sz < need * 2u) {
            if(new_sz > (kMaxTableBytes / sizeof(Entry)) / 2u) return false;
            new_sz <<= 1;
        }
        if(new_sz * sizeof(Entry) > kMaxTableBytes) return false;
        const size_t native_bytes = native_owner && native_region < native_owner->buffers.size()
            ? native_owner->buffers[native_region].capacity_bytes() : 0;
        const size_t cand_bytes = cand_data.capacity() * sizeof(int);
        if(native_bytes > kMaxBytes || cand_bytes > kMaxBytes - native_bytes ||
           new_sz * sizeof(Entry) > kMaxBytes - native_bytes - cand_bytes) {return false;}
        std::vector<Entry> nt(new_sz);
        const size_t mask = new_sz - 1u;
        for(const Entry &e : table) {
            if(e.gen != cur_gen || !e.key.valid()) continue;
            size_t idx = hash_key(e.key, mask);
            while(nt[idx].gen == cur_gen) idx = (idx + 1u) & mask;
            nt[idx] = e;
        }
        table.swap(nt);
        return true;
    }

    bool upsert_span(const Key &key, double h_val, const double *pos, const int *cands_ptr, int cands_cnt) {
        if(!key.valid() || cands_cnt < 0) return false;
        if(!ensure_table_capacity(1u)) return false;
        const size_t cnt_u = (size_t)cands_cnt;
        const size_t need_cands = cand_data.size() + cnt_u;
        const size_t native_bytes = native_owner && native_region < native_owner->buffers.size()
            ? native_owner->buffers[native_region].capacity_bytes() : 0;
        const size_t table_bytes = table.capacity() * sizeof(Entry);
        if(native_bytes > kMaxBytes || table_bytes > kMaxBytes - native_bytes) {return false;}
        const size_t max_ints = std::min(kMaxCandBytes,
            kMaxBytes - native_bytes - table_bytes) / sizeof(int);
        if(need_cands > max_ints || cand_data.capacity() > max_ints) return false;
        if(need_cands > cand_data.capacity()) {
            if(cand_full) return false;
            size_t new_cap = cand_data.capacity() ? cand_data.capacity() * 2u : 1024u;
            if(new_cap < need_cands) new_cap = need_cands;
            if(new_cap > max_ints) new_cap = max_ints;
            std::vector<int> grown;
            grown.reserve(new_cap);
            if(grown.capacity() > max_ints) {
                cand_full = true;
                return false;
            }
            grown.insert(grown.end(), cand_data.begin(), cand_data.end());
            cand_data.swap(grown);
        }
        const size_t off = cand_data.size();
        if(cnt_u > 0 && cands_ptr) {
            cand_data.insert(cand_data.end(), cands_ptr, cands_ptr + cnt_u);
        }
        const size_t mask = table.size() - 1u;
        size_t idx = hash_key(key, mask);
        while(table[idx].gen == cur_gen && table[idx].key != key) {
            idx = (idx + 1u) & mask;
        }
        if(table[idx].gen != cur_gen) {n_entries++;}
        Entry ent;
        ent.key = key;
        ent.gen = cur_gen;
        ent.cnt = cands_cnt;
        ent.off = off;
        ent.h_cached = h_val;
        if(pos) { ent.pos[0] = pos[0]; ent.pos[1] = pos[1]; ent.pos[2] = pos[2]; }
        table[idx] = ent;
        return true;
    }

    bool upsert(const Key &key, double h_val, const double *pos, const std::vector<int> &cands) {
        return upsert_span(key, h_val, pos, cands.data(), (int)cands.size());
    }
};

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
/* Prepared before either numerical role is submitted. cand_data remains the
 * conserved HOST shadow: DeviceRows offsets name the SAME positions in ids/keep.
 * Unpublished suffixes are rolled back on admission refusal. */
template<typename Spec>
struct ModeBPeerNativePrepared {
    using ActiveData = typename Spec::ActiveData;
    NlrModeBPeerIterCache *cache = nullptr;
    ModeBNativeRowBuffer *buffer = nullptr;
    size_t old_candidates = 0, end = 0;
    bool committed = false;
    const std::vector<ActiveData> *actives = nullptr;
    const std::vector<NlrModeBPeerIterCache::Key> *keys = nullptr;
    std::vector<ModeBNativePairRow> &rows;
    std::vector<int> &staged_ids, &drift_ids;

    ModeBPeerNativePrepared(std::vector<ModeBNativePairRow> &r,
                           std::vector<int> &s, std::vector<int> &d)
        : rows(r), staged_ids(s), drift_ids(d) {}
    ModeBPeerNativePrepared(const ModeBPeerNativePrepared&) = delete;
    ModeBPeerNativePrepared& operator=(const ModeBPeerNativePrepared&) = delete;
    ~ModeBPeerNativePrepared() {rollback();}
    void rollback() noexcept {
        /* Call explicitly BEFORE legacy fallback can append its own HostRows.
         * Caller keeps this object through evaluate_roles' completion; no other
         * append to the same cache may interleave an uncommitted transaction. */
        if(cache && !committed) {
            if(!cache->native_owner || cache->native_owner->queued) {
                gizmo_fatal_hard_exit_reviewed(7791, "native peer rollback while work is queued",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            if(cache->cand_data.size() < old_candidates) {
                gizmo_fatal_hard_exit_reviewed(7791, "native peer rollback lost its shadow",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            cache->cand_data.resize(old_candidates);
        }
        cache = nullptr;
        buffer = nullptr;
    }
    ModeBNativeBatchRole<Spec> role() {
        ModeBNativeBatchRole<Spec> result;
        result.actives = actives ? actives->data() : nullptr;
        result.rows = &rows;
        result.staged_ids = &staged_ids;
        result.drift_ids = &drift_ids;
        result.retained = buffer;
        return result;
    }
    void commit() noexcept {
        /* Call ONLY after evaluate_roles returned true and adopted its results.
         * All table/storage capacity was reserved before numerical submission. */
        if(!cache || !buffer || !cache->native_owner || !cache->native_owner->in_use ||
           cache->native_owner->queued || cache->native_owner->ti_current != All.Ti_Current ||
           cache->native_owner->layout.generation != particle_arena::layout_stamp().generation) {
            gizmo_fatal_hard_exit_reviewed(7791, "native peer commit without completion",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        for(size_t k = 0; k < rows.size(); ++k) {
            if(rows[k].cache_offset < 0) {continue;}
            NlrModeBPeerIterCache::Entry entry;
            entry.key = (*keys)[k]; entry.gen = cache->cur_gen;
            entry.off = (size_t)rows[k].cache_offset; entry.cnt = rows[k].length;
            entry.h_cached = (double)(*actives)[k].h_search;
            for(int d = 0; d < 3; ++d) {entry.pos[d] = (double)(*actives)[k].pos[d];}
            entry.storage = ModeBRowStorage::DeviceRows;
            const size_t mask = cache->table.size() - 1u;
            size_t index = NlrModeBPeerIterCache::hash_key(entry.key, mask);
            size_t probes = 0;
            while(cache->table[index].gen == cache->cur_gen &&
                  cache->table[index].key != entry.key && probes < cache->table.size()) {
                index = (index + 1u) & mask;
                ++probes;
            }
            if(probes == cache->table.size()) {
                gizmo_fatal_hard_exit_reviewed(7791, "native peer preflight table exhausted",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            if(cache->table[index].gen != cache->cur_gen) {++cache->n_entries;}
            cache->table[index] = entry; /* duplicate keys: original row order, last wins */
        }
        buffer->used = end;
        committed = true;
    }
};

template<typename Spec>
static bool mode_b_native_prepare_peer(
    NlrModeBPeerIterCache &cache,
    const std::vector<typename Spec::ActiveData> &actives,
    const std::vector<int> &nodelist, const std::vector<int> &nnodes,
    const std::vector<NlrModeBPeerIterCache::Key> &keys,
    unsigned int type_mask, bool populate, bool exact_match,
    ModeBPeerNativePrepared<Spec> &prepared)
{
    const size_t count = actives.size();
    ModeBNativeRows *owner = cache.native_owner;
    if(prepared.cache || !owner || !owner->in_use || owner->queued ||
       owner->ti_current != All.Ti_Current ||
       owner->layout.generation != particle_arena::layout_stamp().generation ||
       count > (size_t)INT_MAX || keys.size() != count || nnodes.size() != count ||
       count > SIZE_MAX / NODELISTLENGTH || nodelist.size() != count * NODELISTLENGTH) {return false;}
    /* Receiving-only ranks can have self N==0: they must initialize their own
     * call regions here rather than relying on the self preparation path. */
    if(!owner->prepare_regions() || cache.native_region >= owner->buffers.size()) {return false;}
    auto &buffer = owner->buffers[cache.native_region];
    if(buffer.used > buffer.ids.extent(0) || buffer.used > buffer.keep.extent(0)) {return false;}
    const size_t old_candidates = cache.cand_data.size();
    const size_t append_start = std::max(old_candidates, buffer.used);
    if(append_start > (size_t)INT_MAX) {return false;}
    try {
        prepared.actives = &actives; /* caller-retained frozen true incoming h */
        prepared.keys = &keys;
        prepared.rows.assign(count, ModeBNativePairRow{});
        prepared.staged_ids.clear(); prepared.drift_ids.clear();
        std::vector<int> missing, missing_nodes, missing_counts;
        std::vector<typename Spec::ActiveData> missing_actives;
        missing.reserve(count); missing_actives.reserve(count); missing_counts.reserve(count);
        missing_nodes.reserve(count * NODELISTLENGTH);
        for(size_t k = 0; k < count; ++k) {
            const auto &active = actives[k];
            const auto *entry = cache.find(keys[k], ModeBRowStorage::DeviceRows);
            const double h = (double)active.h_search;
            if(entry && entry->cnt >= 0 && entry->off <= buffer.used &&
               (size_t)entry->cnt <= buffer.used - entry->off &&
               entry->off <= old_candidates && (size_t)entry->cnt <= old_candidates - entry->off &&
               (double)active.pos[0] == entry->pos[0] &&
               (double)active.pos[1] == entry->pos[1] &&
               (double)active.pos[2] == entry->pos[2] && h > 0.0 &&
               (exact_match ? h == entry->h_cached : h <= entry->h_cached)) {
                auto &row = prepared.rows[k];
                row.storage = ModeBRowStorage::DeviceRows;
                row.offset = (int)entry->off; row.length = entry->cnt;
                row.cache_offset = -1; /* hit mask is immutable and is NEVER narrowed */
                continue;
            }
            missing.push_back((int)k);
            missing_actives.push_back(active);
            missing_counts.push_back(nnodes[k]);
            missing_nodes.insert(missing_nodes.end(), nodelist.begin() + k * NODELISTLENGTH,
                                 nodelist.begin() + (k + 1u) * NODELISTLENGTH);
        }
        std::vector<std::vector<int>> candidates;
        /* ORIGINAL accepted host collector, not raw leaf enumeration. */
        if(!missing.empty()) {
            collect_candidates_for_remote_queries<Spec>(missing_actives, missing_nodes,
                missing_counts, type_mask, DispatchPath::ModeB_HostWalker, candidates);
        }
        size_t end = append_start, pending_count = 0;
        const int local_count = ghost_get_num_local();
        for(size_t mi = 0; mi < missing.size(); ++mi) {
            const size_t k = (size_t)missing[mi];
            const auto &ids = candidates[mi];
            constexpr size_t stage_limit = ModeBDeviceEvalPool::kRetainPinCapBytes / sizeof(int);
            if(prepared.staged_ids.size() > stage_limit ||
               ids.size() > stage_limit - prepared.staged_ids.size() ||
               ids.size() > (size_t)INT_MAX - prepared.staged_ids.size()) {return false;}
            auto &row = prepared.rows[k];
            row.storage = ModeBRowStorage::HostRows;
            row.offset = (int)prepared.staged_ids.size(); row.length = (int)ids.size();
            row.filter_query = {{(double)actives[k].pos[0], (double)actives[k].pos[1],
                                 (double)actives[k].pos[2]}, (double)actives[k].h_search};
            for(const int id : ids) {
                if(id < 0 || id >= local_count) {return false;}
            }
            prepared.staged_ids.insert(prepared.staged_ids.end(), ids.begin(), ids.end());
            prepared.drift_ids.insert(prepared.drift_ids.end(), ids.begin(), ids.end());
            if(populate && keys[k].valid() && (double)actives[k].h_search > 0.0) {
                if(ids.size() > (size_t)INT_MAX - end) {return false;}
                row.cache_offset = (int)end;
                ++pending_count;
                end += ids.size();
            }
        }
        std::sort(prepared.drift_ids.begin(), prepared.drift_ids.end());
        prepared.drift_ids.erase(std::unique(prepared.drift_ids.begin(), prepared.drift_ids.end()),
                                 prepared.drift_ids.end());
        /* Actual allocated HOST table/candidates + GPU 5B per retained ID.
         * All reserves and possible rehashes precede the first numerical enqueue. */
        if(pending_count > 0) {
            if(!cache.ensure_table_capacity(pending_count)) {return false;}
            if(end > NlrModeBPeerIterCache::kMaxCandBytes / sizeof(int)) {return false;}
            const size_t table_bytes = cache.table.capacity() * sizeof(NlrModeBPeerIterCache::Entry);
            const size_t existing_gpu = buffer.capacity_bytes();
            if(table_bytes > NlrModeBPeerIterCache::kMaxBytes ||
               existing_gpu > NlrModeBPeerIterCache::kMaxBytes - table_bytes) {return false;}
            const size_t host_budget = NlrModeBPeerIterCache::kMaxBytes - table_bytes - existing_gpu;
            if(end > host_budget / sizeof(int)) {return false;}
            if(end > cache.cand_data.capacity()) {
                std::vector<int> grown;
                grown.reserve(end);
                if(grown.capacity() > host_budget / sizeof(int)) {return false;}
                grown.insert(grown.end(), cache.cand_data.begin(), cache.cand_data.end());
                cache.cand_data.swap(grown);
            }
            const size_t host_bytes = cache.cand_data.capacity() * sizeof(int);
            if(table_bytes > NlrModeBPeerIterCache::kMaxBytes ||
               host_bytes > NlrModeBPeerIterCache::kMaxBytes - table_bytes) {return false;}
            const size_t gpu_budget = NlrModeBPeerIterCache::kMaxBytes - table_bytes - host_bytes;
            if(!mode_b_native_rows_reserve(*owner, buffer, end, gpu_budget)) {return false;}
            if(cache.capacity_bytes() > NlrModeBPeerIterCache::kMaxBytes) {return false;}
        }
        prepared.cache = &cache;
        prepared.buffer = &buffer;
        prepared.old_candidates = old_candidates;
        prepared.end = pending_count == 0 ? buffer.used : end;
        if(pending_count > 0) {
            cache.cand_data.resize(end); /* reserved, int: no throwing work below */
            for(size_t mi = 0; mi < missing.size(); ++mi) {
                const auto &row = prepared.rows[(size_t)missing[mi]];
                if(row.cache_offset >= 0 && row.length > 0) {
                    memcpy(cache.cand_data.data() + row.cache_offset,
                           prepared.staged_ids.data() + row.offset, (size_t)row.length * sizeof(int));
                }
            }
        }
        return true;
    } catch(const std::bad_alloc&) {
        return false;
    }
}
#endif

template <typename Spec>
struct NlrPeerAnswerHostWalk {
    using AccumData = typename Spec::AccumData;

    /* The host path: collect against the local pool, drift what the walk
     * touched, evaluate. When an eligible Spec supplies peer_cache, queries
     * reuse post-drift local candidates without re-walking or re-drifting
     * (bit-identical pos + h_q <= h_cached for envelope iterative specs,
     * bit-identical (pos, h_q) for step-scoped symmetric specs). */
    static void answer(const typename Spec::DeviceContext& ctx,
                       const typename Spec::CallScalars& cs,
                       const std::vector<typename Spec::ActiveData>& peer_actives,
                       const std::vector<int>& peer_nodelist_flat,
                       const std::vector<int>& peer_nnodes,
                       unsigned int neighbor_type_mask,
                       std::vector<AccumData>& peer_replies_out,
                       NlrModeBPeerIterCache *peer_cache = nullptr,
                       const std::vector<NlrModeBPeerIterCache::Key> *peer_cache_keys = nullptr,
                       bool peer_cache_populate = true,
                       bool peer_cache_exact_match = false,
                       ModeBNeighborCacheSnapshot *retain = nullptr)
    {
        const int K = (int)peer_actives.size();
        if(K <= 0) return;

        /* Wave 74W: discrete-HBM 1-fence fused filter+drift+eval for peer answer batches.
         * Strictly bypasses peer_cache population (P0-1) so unfiltered raw leaves can never
         * enter peer_cache, and requires peer_cache empty (n_entries == 0) so existing hits
         * on cached iterations are preserved. */
        const bool try_fused_peer =
            nlr_spec_modeb_fused_filter_eval_eligible_v<Spec> &&
            gizmo_particle_storage_is_device_resident() &&
            !gizmo_gpu_default_space_is_host() &&
            !gizmo_gpu_memory_is_host_coherent() &&
            ctx.P == P &&
            K >= nlr_spec_modeb_fused_min_n<Spec>() &&
            (peer_cache == nullptr || peer_cache->n_entries == 0u) &&
#ifdef _OPENMP
            !omp_in_parallel() && omp_get_level() == 0 &&
#endif
            nlr_spec_mode_b_device_eval_allowed<Spec>(ctx);
        if(try_fused_peer) {
            const int num_local = ghost_get_num_local();
            std::vector<std::vector<int>> cand_peer_raw((size_t)K);
            if(num_local > 0) {
                if constexpr (!nlr_spec_writes_neighbour_mass<Spec>::value) {
                    nlr_prepare_mode_b_particle_shadow<Spec>(K);
                }
                const double jscale = nlr_spec_symmetric_j_radius_scale<Spec>();
                const mode_b_radius_policy_t rpol = nlr_spec_modeb_sym_step_cache_policy_v<Spec>;
                const bool use_omp = gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK,
                                                             (long long)K * nlr_spec_modeb_omp_work_per_active_v<Spec>);
                if(use_omp) { mode_b_host_tree_ensure_for_host_fallback_if_worth((long)K); }
                const int omp_chunk = nlr_modeb_omp_chunk(K, MODEB_OMP_CHUNK_RECV);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, omp_chunk) if(use_omp)
#endif
                for(int k = 0; k < K; k++) {
                    const auto& active = peer_actives[k];
                    const double h_q = (double)active.h_search;
                    if(h_q <= 0) continue;
                    std::vector<int>& cands = cand_peer_raw[k];
                    cands.reserve(64);
                    double pos_arr[3] = {(double)active.pos[0], (double)active.pos[1], (double)active.pos[2]};
                    if(peer_nnodes[k] > 0) {
                        mode_b_walk_from_start_nodes_raw(pos_arr, h_q, neighbor_type_mask,
                                                         Spec::search_mode, rpol,
                                                         &peer_nodelist_flat[(size_t)k * NODELISTLENGTH],
                                                         peer_nnodes[k], cands, jscale);
                    } else {
                        mode_b_local_neighbor_walk_raw(pos_arr, h_q, neighbor_type_mask,
                                                       Spec::search_mode, rpol, cands, jscale);
                    }
                }
                size_t total_raw = 0;
                std::vector<int> raw_off((size_t)K + 1u, 0);
                bool count_ok = true;
                for(int k = 0; k < K; k++) {
                    const size_t sz = cand_peer_raw[k].size();
                    if(total_raw + sz > (size_t)INT_MAX) { count_ok = false; break; }
                    total_raw += sz;
                    raw_off[(size_t)k + 1u] = (int)total_raw;
                }
                const size_t min_raw = nlr_spec_modeb_fused_min_raw<Spec>();
                if(count_ok && total_raw >= min_raw) {
                    std::vector<int> raw(total_raw);
                    std::vector<ModeBDeviceQuery> q((size_t)K);
                    const bool pack_omp = (K >= 2) &&
                        gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)total_raw);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(pack_omp)
#endif
                    for(int k = 0; k < K; k++) {
                        q[(size_t)k].pos[0] = (double)peer_actives[k].pos[0];
                        q[(size_t)k].pos[1] = (double)peer_actives[k].pos[1];
                        q[(size_t)k].pos[2] = (double)peer_actives[k].pos[2];
                        q[(size_t)k].h_search = (double)peer_actives[k].h_search;
                        const size_t sz = cand_peer_raw[k].size();
                        if(sz > 0) {
                            memcpy(raw.data() + raw_off[(size_t)k], cand_peer_raw[k].data(), sz * sizeof(int));
                        }
                    }
                    constexpr bool kPeerCacheSpec =
                        nlr_spec_modeb_envelope_iter_cache_v<Spec> ||
                        nlr_spec_modeb_sym_step_cache_producer_v<Spec> ||
                        nlr_spec_modeb_sym_step_cache_consumer_v<Spec> ||
                        nlr_spec_modeb_fixed_iter_peer_cache_v<Spec>;
                    const bool want_peer_cache_out = kPeerCacheSpec &&
                        peer_cache != nullptr && peer_cache_keys != nullptr &&
                        (int)peer_cache_keys->size() == K && peer_cache_populate;
                    std::vector<int> p_filt_off, p_filt_cands;
                    if(evaluate_pairs_mode_b_device_fused<Spec>(
                           ctx, peer_actives.data(), K, q.data(), raw_off.data(), raw.data(), total_raw,
                           neighbor_type_mask, rpol, jscale, peer_replies_out.data(), cs, min_raw,
                           want_peer_cache_out ? &p_filt_off : nullptr,
                           want_peer_cache_out ? &p_filt_cands : nullptr)) {
                        if constexpr (kPeerCacheSpec) {
                            if(want_peer_cache_out && p_filt_off.size() == (size_t)K + 1u) {
                                for(int k = 0; k < K; k++) {
                                    const NlrModeBPeerIterCache::Key &key = (*peer_cache_keys)[k];
                                    const double h_q = (double)peer_actives[k].h_search;
                                    if(key.valid() && h_q > 0.0) {
                                        const int off0 = p_filt_off[(size_t)k];
                                        const int cnt0 = p_filt_off[(size_t)k + 1u] - off0;
                                        const double pos_k[3] = {
                                            (double)peer_actives[k].pos[0],
                                            (double)peer_actives[k].pos[1],
                                            (double)peer_actives[k].pos[2]
                                        };
                                        (void) peer_cache->upsert_span(key, h_q, pos_k,
                                            cnt0 > 0 ? (p_filt_cands.data() + off0) : nullptr, cnt0);
                                    }
                                }
                            }
                        }
                        return;
                    }
                }
            }
            drift_and_filter_candidates<Spec>(cand_peer_raw, neighbor_type_mask, [&](int k, double *pos, double &h_q) {
                pos[0] = (double)peer_actives[k].pos[0]; pos[1] = (double)peer_actives[k].pos[1]; pos[2] = (double)peer_actives[k].pos[2];
                h_q = (double)peer_actives[k].h_search;
            });
            if constexpr (nlr_spec_modeb_envelope_iter_cache_v<Spec> ||
                          nlr_spec_modeb_sym_step_cache_producer_v<Spec> ||
                          nlr_spec_modeb_sym_step_cache_consumer_v<Spec> ||
                          nlr_spec_modeb_fixed_iter_peer_cache_v<Spec>) {
                if(peer_cache != nullptr && peer_cache_keys != nullptr &&
                   (int)peer_cache_keys->size() == K && peer_cache_populate) {
                    for(int k = 0; k < K; k++) {
                        const NlrModeBPeerIterCache::Key &key = (*peer_cache_keys)[k];
                        const double h_q = (double)peer_actives[k].h_search;
                        if(key.valid() && h_q > 0.0) {
                            const double pos_k[3] = {
                                (double)peer_actives[k].pos[0],
                                (double)peer_actives[k].pos[1],
                                (double)peer_actives[k].pos[2]
                            };
                            (void) peer_cache->upsert(key, h_q, pos_k, cand_peer_raw[k]);
                        }
                    }
                }
            }
            evaluate_pairs_post_drift<Spec>(ctx, peer_actives.data(), K,
                                            cand_peer_raw, peer_replies_out.data(), cs, EvalOMPPolicy::AllowProduction, retain);
            return;
        }

        if constexpr (nlr_spec_modeb_envelope_iter_cache_v<Spec> ||
                      nlr_spec_modeb_sym_step_cache_producer_v<Spec> ||
                      nlr_spec_modeb_sym_step_cache_consumer_v<Spec> ||
                      nlr_spec_modeb_fixed_iter_peer_cache_v<Spec>) {
            if(peer_cache != nullptr && peer_cache_keys != nullptr && (int)peer_cache_keys->size() == K) {
                std::vector<int> k_miss_idx(K, -1);
                std::vector<int> miss_to_k;
                std::vector<size_t> hit_off(K, 0);
                std::vector<int> hit_cnt(K, 0);
                miss_to_k.reserve(K);
                for(int k = 0; k < K; k++) {
                    const NlrModeBPeerIterCache::Key &key = (*peer_cache_keys)[k];
                    const double h_q = (double)peer_actives[k].h_search;
                    if(key.valid() && h_q > 0.0) {
                        const NlrModeBPeerIterCache::Entry *e = peer_cache->find(key);
                        if(e != nullptr) {
                            const bool pos_match =
                                ((double)peer_actives[k].pos[0] == e->pos[0] &&
                                 (double)peer_actives[k].pos[1] == e->pos[1] &&
                                 (double)peer_actives[k].pos[2] == e->pos[2]);
                            const bool is_hit = pos_match &&
                                (peer_cache_exact_match ? (h_q == e->h_cached) : (h_q <= e->h_cached));
                            if(is_hit) {
                                hit_off[k] = e->off;
                                hit_cnt[k] = e->cnt;
                                continue;
                            }
                        }
                    }
                    k_miss_idx[k] = (int)miss_to_k.size();
                    miss_to_k.push_back(k);
                }
                const int n_miss = (int)miss_to_k.size();
                std::vector<std::vector<int>> cand_miss;
                if(n_miss > 0) {
                    if(n_miss == K) {
                        collect_candidates_for_remote_queries<Spec>(peer_actives,
                                                                     peer_nodelist_flat, peer_nnodes,
                                                                     neighbor_type_mask,
                                                                     DispatchPath::ModeB_HostWalker,
                                                                     cand_miss);
                    } else {
                        std::vector<typename Spec::ActiveData> miss_actives(n_miss);
                        std::vector<int> miss_nl((size_t)n_miss * NODELISTLENGTH);
                        std::vector<int> miss_nn(n_miss);
                        for(int mi = 0; mi < n_miss; mi++) {
                            const int k = miss_to_k[mi];
                            miss_actives[mi] = peer_actives[k];
                            miss_nn[mi] = peer_nnodes[k];
                            memcpy(&miss_nl[(size_t)mi * NODELISTLENGTH],
                                   &peer_nodelist_flat[(size_t)k * NODELISTLENGTH],
                                   NODELISTLENGTH * sizeof(int));
                        }
                        collect_candidates_for_remote_queries<Spec>(miss_actives,
                                                                     miss_nl, miss_nn,
                                                                     neighbor_type_mask,
                                                                     DispatchPath::ModeB_HostWalker,
                                                                     cand_miss);
                    }
                    drift_and_filter_candidates<Spec>(cand_miss, neighbor_type_mask, [&](int mi, double *pos, double &h_q) {
                        const int k = miss_to_k[mi];
                        pos[0] = (double)peer_actives[k].pos[0];
                        pos[1] = (double)peer_actives[k].pos[1];
                        pos[2] = (double)peer_actives[k].pos[2];
                        h_q    = (double)peer_actives[k].h_search;
                    });
                    if(peer_cache_populate) {
                        for(int mi = 0; mi < n_miss; mi++) {
                            const int k = miss_to_k[mi];
                            const NlrModeBPeerIterCache::Key &key = (*peer_cache_keys)[k];
                            const double h_q = (double)peer_actives[k].h_search;
                            if(key.valid() && h_q > 0.0) {
                                const double pos_k[3] = {
                                    (double)peer_actives[k].pos[0],
                                    (double)peer_actives[k].pos[1],
                                    (double)peer_actives[k].pos[2]
                                };
                                (void) peer_cache->upsert(key, h_q, pos_k, cand_miss[mi]);
                            }
                        }
                    }
                }
                const int *cache_buf = peer_cache->cand_data.data();
                evaluate_pairs_post_drift_with_getter<Spec>(
                    ctx, peer_actives.data(), K,
                    [&](int k) -> std::pair<const int *, int> {
                        const int mi = k_miss_idx[k];
                        if(mi < 0) {
                            const int cnt = hit_cnt[k];
                            return {cnt > 0 ? (cache_buf + hit_off[k]) : nullptr, cnt};
                        }
                        const auto &v = cand_miss[mi];
                        return {v.data(), (int)v.size()};
                    },
                    peer_replies_out.data(), cs, EvalOMPPolicy::AllowProduction, retain);
                return;
            }
        }

        /* Collect PEER candidate sets PRE-DRIFT (against MY local pool). */
        std::vector<std::vector<int>> cand_peer_tree;
        {
            collect_candidates_for_remote_queries<Spec>(peer_actives,
                                                         peer_nodelist_flat, peer_nnodes,
                                                         neighbor_type_mask,
                                                         DispatchPath::ModeB_HostWalker,
                                                         cand_peer_tree);
        }

        /* Drift THIS round's peer candidate sets (idempotent to All.Ti_Current). */
        {
            drift_and_filter_candidates<Spec>(cand_peer_tree, neighbor_type_mask, [&](int k, double *pos, double &h_q) {
                pos[0] = (double)peer_actives[k].pos[0]; pos[1] = (double)peer_actives[k].pos[1]; pos[2] = (double)peer_actives[k].pos[2];
                h_q = (double)peer_actives[k].h_search;
            });
        }

        /* Evaluate PEER queries post-drift -> peer_replies, shipped back to home rank. */
        evaluate_pairs_post_drift<Spec>(ctx, peer_actives.data(), K,
                                          cand_peer_tree, peer_replies_out.data(), cs, EvalOMPPolicy::AllowProduction, retain);
    }
};

/* The motion-target set for one call of a loop that writes neighbour
 * velocities: opened before any kernel, raised and closed after the writeback.
 * A loop without the trait touches none of this. */
template <typename Spec>
static void nlr_motion_targets_open(void)
{
    if constexpr (nlr_spec_writes_neighbour_motion_v<Spec>) {
        const int num_local = ghost_get_num_local();
        if(num_local <= 0) {return;}   /* nothing this rank owns can be marked */
        if(gx_motion_target_ensure(num_local) != 0) {
            /* Without the set no bound can be raised, and a bound not raised
             * under-includes silently. */
            if(ThisTask == 0) {fprintf(stderr, "[%s] FATAL: no memory for the motion-target set.\n", Spec::loop_name); fflush(stderr);}
            endrun(90001040);
            return;
        }
        const bool coherent_shadow = gizmo_particle_storage_is_device_resident() && gizmo_gpu_memory_is_host_coherent();
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
        const bool refresh_shadow = coherent_shadow;
#else
        const bool refresh_shadow = nlr_spec_writes_neighbour_mass<Spec>::value && coherent_shadow;
#endif
        gx_motion_target_begin_call(refresh_shadow);
    }
}
template <typename Spec>
static void nlr_motion_targets_close(int need_device_fence = 1)
{
    if constexpr (nlr_spec_writes_neighbour_motion_v<Spec>) {gx_motion_target_consume(need_device_fence);}
}
/* Opened where a call's inputs are final, closed when the call leaves scope
 * -- after its writeback, whichever return it takes. */
template <typename Spec>
struct NlrMotionTargetScope {
    int need_device_fence = 1;
    explicit NlrMotionTargetScope(int device_fence = 1) : need_device_fence(device_fence) {nlr_motion_targets_open<Spec>();}
    ~NlrMotionTargetScope() {nlr_motion_targets_close<Spec>(need_device_fence);}
};

/* One rank's queries answered from its own tree, device-resident end to end.
 * Returns false only when the device buffers could not be had, in which case
 * nothing was evaluated and the caller answers on the host instead. */
template <typename Spec>
static bool nlr_mode_d_evaluate_single_rank(const typename Spec::DeviceContext& ctx,
                                            const typename Spec::CallScalars& cs,
                                            const int *active_idx_host,
                                            const int *active_slot_host,
                                            const double *radii_host,
                                            int n,
                                            unsigned int supply_mask,
                                            const GxDeviceTreeView& tree,
                                            typename Spec::AccumData *accums_out);

/* Mode D's device-resident exchange (defined with the device walks below) and the call storage it runs in.  The
 * exchange returns true when it ended in a stop every rank agreed on.  Its actives come from the host (args, radii)
 * or, for a call iterating on the device, from one subgroup's segment of the device list of call slots still
 * iterating (ModeDDeviceQueries), and its results go to accums_out on the host, or stay in the call's storage --
 * at the segment's offset for a device-iterated call -- when accums_out is null. */
struct ModeDCallLease;
struct ModeDDeviceQueries {
    const int    *live;             /* [n_live] the call slots of one subgroup still iterating */
    int           n_live;
    int           result_offset;    /* where that subgroup's results go in the call's result rows */
    const int    *slot_index;       /* [call slots] each slot's particle */
    const double *slot_radius;      /* [call slots] each slot's search radius */
    bool single_subgroup;          /* iteration consensus immediately follows this exchange */
};
template <typename Spec>
static bool mode_d_exchange(ModeDCallLease &lease, const neighbor_loop_args& args, const double *radii,
                            const typename Spec::CallScalars& cs, const typename Spec::DeviceContext& ctx,
                            unsigned int type_mask, typename Spec::AccumData *accums_out,
                            const ModeDDeviceQueries *device_queries = nullptr);

struct NlrFusedExportRec { int peer; int node_off; int n_nodes; };

/* Conservative search-radius envelope for iterative one-way Mode-B caches.
 * Iteration 0 walks at exact h_q so cells converging on the first pass pay zero
 * inflation; unconverged misses at iter >= 1 walk with a 1.35x buffer clamped to
 * MaxKernelRadius while guaranteeing h_env >= h_q. */
static inline double nlr_mode_b_envelope_radius(double h_q, int iter_index)
{
    if(iter_index <= 0 || h_q <= 0.0) {return h_q;}
    double h_env = 1.35 * h_q;
    if(All.MaxKernelRadius > 0.0 && h_env > (double)All.MaxKernelRadius) {
        h_env = (double)All.MaxKernelRadius;
    }
    if(h_env < h_q) {h_env = h_q;}
    return h_env;
}

/* Per-subgroup call-local or step-scoped cache for Mode-B Specs.
 * Strict total byte cap (kMaxBytes = 64 MiB) covers metadata + flat candidate
 * buffer + export records + exported start-nodes; slots exceeding the cap stay
 * uncached and walk normally. Hit paths read directly from flat arrays. */
struct NlrModeBFixedIterCache {
    static constexpr size_t kMaxBytes = 64u << 20;
    bool initialized   = false;
    bool check_pos     = false;
    bool envelope_mode = false;
    int  num_slots     = 0;
    int  n_cached_slots = 0;
    std::vector<ModeBRowStorage>    slot_cached;
    std::vector<double>            cached_radius;
    std::vector<double>            cached_pos_x;
    std::vector<double>            cached_pos_y;
    std::vector<double>            cached_pos_z;
    std::vector<size_t>            cand_off;
    std::vector<int>               cand_cnt;
    std::vector<int>               rec_off;
    std::vector<int>               rec_cnt;
    std::vector<int>               cand_data;
    std::vector<NlrFusedExportRec> csr_recs;
    std::vector<int>               csr_nodes;
    size_t                         fixed_cap_bytes = 0;
    size_t                         used_bytes = 0;
    ModeBNativeRows                *native_owner = nullptr;
    size_t                         native_region = 0;

    static size_t per_slot_bytes(bool with_pos) {
        return sizeof(uint8_t) + (with_pos ? 4u : 1u) * sizeof(double) + sizeof(size_t) + 3u * sizeof(int);
    }

    size_t data_capacity_bytes() const {
        return cand_data.capacity() * sizeof(int) +
               csr_recs.capacity() * sizeof(NlrFusedExportRec) +
               csr_nodes.capacity() * sizeof(int);
    }

    size_t total_capacity_bytes() const {
        const size_t native_bytes = native_owner && native_region < native_owner->buffers.size()
            ? native_owner->buffers[native_region].capacity_bytes() : 0;
        return fixed_cap_bytes + data_capacity_bytes() + native_bytes;
    }

    void release() {
        initialized   = false;
        check_pos     = false;
        envelope_mode = false;
        num_slots     = 0;
        n_cached_slots = 0;
        fixed_cap_bytes = 0;
        used_bytes  = 0;
        std::vector<ModeBRowStorage>().swap(slot_cached);
        std::vector<double>().swap(cached_radius);
        std::vector<double>().swap(cached_pos_x);
        std::vector<double>().swap(cached_pos_y);
        std::vector<double>().swap(cached_pos_z);
        std::vector<size_t>().swap(cand_off);
        std::vector<int>().swap(cand_cnt);
        std::vector<int>().swap(rec_off);
        std::vector<int>().swap(rec_cnt);
        std::vector<int>().swap(cand_data);
        std::vector<NlrFusedExportRec>().swap(csr_recs);
        std::vector<int>().swap(csr_nodes);
    }

    void init_once(int n_slots, bool use_envelope = false) {
        if(initialized || n_slots <= 0) {return;}
        initialized   = true;
        check_pos     = use_envelope;
        envelope_mode = use_envelope;
        const size_t meta_bytes = (size_t)n_slots * per_slot_bytes(check_pos);
        if(meta_bytes >= kMaxBytes) {return;}
        num_slots = n_slots;
        n_cached_slots = 0;
        slot_cached.assign((size_t)n_slots, ModeBRowStorage::Missing);
        cached_radius.assign((size_t)n_slots, 0.0);
        if(check_pos) {
            cached_pos_x.assign((size_t)n_slots, 0.0);
            cached_pos_y.assign((size_t)n_slots, 0.0);
            cached_pos_z.assign((size_t)n_slots, 0.0);
        }
        cand_off.assign((size_t)n_slots, 0);
        cand_cnt.assign((size_t)n_slots, 0);
        rec_off.assign((size_t)n_slots, 0);
        rec_cnt.assign((size_t)n_slots, 0);
        const size_t meta_cap =
            slot_cached.capacity() * sizeof(uint8_t) +
            (cached_radius.capacity() + cached_pos_x.capacity() + cached_pos_y.capacity() + cached_pos_z.capacity()) * sizeof(double) +
            cand_off.capacity() * sizeof(size_t) +
            (cand_cnt.capacity() + rec_off.capacity() + rec_cnt.capacity()) * sizeof(int);
        if(meta_cap >= kMaxBytes) {
            release();
            initialized = true;
            return;
        }
        fixed_cap_bytes = meta_cap;
        used_bytes      = meta_cap;
    }

    void reset_for_step(int n_slots, bool with_pos, size_t outer_overhead_bytes) {
        if(n_slots <= 0 || outer_overhead_bytes >= kMaxBytes) {
            release();
            initialized     = true;
            fixed_cap_bytes = outer_overhead_bytes;
            used_bytes      = outer_overhead_bytes;
            return;
        }
        const size_t psb = per_slot_bytes(with_pos);
        const size_t meta_req = (size_t)n_slots * psb;
        if(meta_req >= (kMaxBytes - outer_overhead_bytes)) {
            release();
            initialized     = true;
            fixed_cap_bytes = outer_overhead_bytes;
            used_bytes      = outer_overhead_bytes;
            return;
        }
        initialized = true;
        check_pos   = with_pos;
        envelope_mode = false;
        num_slots   = 0;
        n_cached_slots = 0;
        fixed_cap_bytes = outer_overhead_bytes;
        cand_data.clear();
        csr_recs.clear();
        csr_nodes.clear();
        const size_t n_u = (size_t)n_slots;
        if(slot_cached.capacity() < n_u || (slot_cached.capacity() > n_u * 2u && slot_cached.capacity() * psb > (2u << 20))) {
            std::vector<ModeBRowStorage>().swap(slot_cached);
            std::vector<double>().swap(cached_radius);
            std::vector<double>().swap(cached_pos_x);
            std::vector<double>().swap(cached_pos_y);
            std::vector<double>().swap(cached_pos_z);
            std::vector<size_t>().swap(cand_off);
            std::vector<int>().swap(cand_cnt);
            std::vector<int>().swap(rec_off);
            std::vector<int>().swap(rec_cnt);
            slot_cached.reserve(n_u);
            cached_radius.reserve(n_u);
            if(with_pos) {
                cached_pos_x.reserve(n_u);
                cached_pos_y.reserve(n_u);
                cached_pos_z.reserve(n_u);
            }
            cand_off.reserve(n_u);
            cand_cnt.reserve(n_u);
            rec_off.reserve(n_u);
            rec_cnt.reserve(n_u);
        }
        slot_cached.assign(n_u, ModeBRowStorage::Missing);
        cached_radius.assign(n_u, 0.0);
        if(with_pos) {
            cached_pos_x.assign(n_u, 0.0);
            cached_pos_y.assign(n_u, 0.0);
            cached_pos_z.assign(n_u, 0.0);
        } else {
            std::vector<double>().swap(cached_pos_x);
            std::vector<double>().swap(cached_pos_y);
            std::vector<double>().swap(cached_pos_z);
        }
        cand_off.assign(n_u, 0);
        cand_cnt.assign(n_u, 0);
        rec_off.assign(n_u, 0);
        rec_cnt.assign(n_u, 0);

        const size_t meta_cap =
            slot_cached.capacity() * sizeof(uint8_t) +
            (cached_radius.capacity() + cached_pos_x.capacity() + cached_pos_y.capacity() + cached_pos_z.capacity()) * sizeof(double) +
            cand_off.capacity() * sizeof(size_t) +
            (cand_cnt.capacity() + rec_off.capacity() + rec_cnt.capacity()) * sizeof(int);
        if(meta_cap >= (kMaxBytes - outer_overhead_bytes)) {
            release();
            initialized     = true;
            fixed_cap_bytes = outer_overhead_bytes;
            used_bytes      = outer_overhead_bytes;
            return;
        }
        fixed_cap_bytes = outer_overhead_bytes + meta_cap;
        const size_t data_cap = data_capacity_bytes();
        if(fixed_cap_bytes + data_cap > kMaxBytes) {
            std::vector<int>().swap(cand_data);
            std::vector<NlrFusedExportRec>().swap(csr_recs);
            std::vector<int>().swap(csr_nodes);
        }
        num_slots  = n_slots;
        used_bytes = fixed_cap_bytes;
    }

    bool is_hit(int slot, double radius, const double *pos = nullptr,
                ModeBRowStorage storage = ModeBRowStorage::HostRows) const {
        if(slot < 0 || slot >= num_slots || slot_cached[(size_t)slot] != storage) {
            return false;
        }
        if(envelope_mode) {
            if(radius > cached_radius[(size_t)slot]) {return false;}
        } else {
            if(cached_radius[(size_t)slot] != radius) {return false;}
        }
        if(check_pos) {
            if(!pos) {return false;}
            if(cached_pos_x[(size_t)slot] != pos[0] ||
               cached_pos_y[(size_t)slot] != pos[1] ||
               cached_pos_z[(size_t)slot] != pos[2]) {
                return false;
            }
        }
        return true;
    }
};

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
/* Cold refusal adapter only. Every shadow ID was canonically drifted before
 * DeviceRows publication. A matching call/layout/position is mandatory. */
static bool mode_b_native_self_host_row(NlrModeBFixedIterCache &cache, int slot,
    const double pos[3], unsigned mask, int search_mode,
    mode_b_radius_policy_t policy, double jscale)
{
    auto *owner = cache.native_owner;
    if(!owner || !owner->in_use || owner->queued || owner->ti_current != All.Ti_Current ||
       owner->layout.generation != particle_arena::layout_stamp().generation ||
       slot < 0 || slot >= cache.num_slots || !cache.check_pos || !pos ||
       cache.cached_pos_x[slot] != pos[0] || cache.cached_pos_y[slot] != pos[1] ||
       cache.cached_pos_z[slot] != pos[2]) {return false;}
    if(cache.slot_cached[slot] == ModeBRowStorage::HostRows) {return true;}
    if(cache.slot_cached[slot] != ModeBRowStorage::DeviceRows) {return false;}
    const size_t off = cache.cand_off[slot];
    const int count = cache.cand_cnt[slot];
    if(count < 0 || off > cache.cand_data.size() ||
       (size_t)count > cache.cand_data.size() - off) {return false;}
    const int local = ghost_get_num_local();
    for(int k = 0; k < count; ++k) {
        const int j = cache.cand_data[off + (size_t)k];
        if(j < 0 || j >= local) {return false;}
    }
    const size_t kept = mode_b_filter_candidates_post_drift_slice(pos,
        cache.cached_radius[slot], mask, search_mode, policy, jscale,
        count ? cache.cand_data.data() + off : nullptr, (size_t)count);
    cache.cand_cnt[slot] = (int)kept;
    cache.slot_cached[slot] = ModeBRowStorage::HostRows; // publish last
    return true;
}

/* Grow-only retained-cap admission. A rejected allocation never replaces v;
 * temporary growth memory is additional and subject to normal allocator limits. */
template<class T>
static bool mode_b_native_self_reserve(std::vector<T> &v, size_t need, size_t limit)
{
    if(v.capacity() >= need) {return v.capacity() <= limit / sizeof(T);}
    if(need > limit / sizeof(T)) {return false;}
    std::vector<T> next;
    next.reserve(need);
    if(next.capacity() > limit / sizeof(T)) {return false;}
    next.insert(next.end(), v.begin(), v.end());
    v.swap(next);
    return true;
}

struct ModeBNativeSelfTransaction {
    struct Pending {int slot; size_t off; int count, rec_off, rec_count; double h, pos[3];};
    NlrModeBFixedIterCache *cache = nullptr;
    ModeBNativeRowBuffer *buffer = nullptr;
    std::vector<Pending> pending; // O(active), call-local metadata, no new pool
    size_t old_ids = 0, old_recs = 0, old_nodes = 0, end_ids = 0;
    bool ready = false;
    ModeBNativeSelfTransaction() = default;
    ModeBNativeSelfTransaction(const ModeBNativeSelfTransaction&) = delete;
    ModeBNativeSelfTransaction& operator=(const ModeBNativeSelfTransaction&) = delete;
    void rollback() noexcept {
        if(!cache) {return;}
        if(cache->native_owner->queued) {
            gizmo_fatal_hard_exit_reviewed(7791, "native self transaction abandoned in flight",
                __FILE__, __LINE__, __FUNCTION__);
        }
        cache->cand_data.resize(old_ids); cache->csr_recs.resize(old_recs);
        cache->csr_nodes.resize(old_nodes); cache->used_bytes = cache->total_capacity_bytes();
        cache = nullptr; buffer = nullptr; ready = false; pending.clear();
    }
    ~ModeBNativeSelfTransaction() {rollback();}
    void commit() noexcept {
        if(!ready || !cache || !buffer || cache->native_owner->queued ||
           cache->native_owner->ti_current != All.Ti_Current ||
           cache->native_owner->layout.generation != particle_arena::layout_stamp().generation) {
            gizmo_fatal_hard_exit_reviewed(7791, "native self cache commit before completion",
                __FILE__, __LINE__, __FUNCTION__);
        }
        for(const auto &p : pending) {
            if(cache->slot_cached[p.slot] == ModeBRowStorage::Missing) {++cache->n_cached_slots;}
            cache->cand_off[p.slot] = p.off; cache->cand_cnt[p.slot] = p.count;
            cache->rec_off[p.slot] = p.rec_off; cache->rec_cnt[p.slot] = p.rec_count;
            cache->cached_radius[p.slot] = p.h;
            if(cache->check_pos) {
                cache->cached_pos_x[p.slot] = p.pos[0]; cache->cached_pos_y[p.slot] = p.pos[1];
                cache->cached_pos_z[p.slot] = p.pos[2];
            }
            /* Exact empty interiors need no device predicate/mask and retain
             * legal stock CPU local epochs when the whole frame has no edges. */
            cache->slot_cached[p.slot] = p.count == 0 && p.rec_count == 0
                ? ModeBRowStorage::HostRows : ModeBRowStorage::DeviceRows; // publish last
        }
        buffer->used = end_ids;
        cache->used_bytes = cache->total_capacity_bytes();
        cache = nullptr; buffer = nullptr; ready = false; pending.clear();
    }
};

/* Invoke after ORIGINAL conservative self walk, before any submission. aa_miss
 * uses -1 for a validated HostRows OR DeviceRows hit; caller still owns original
 * miss/export maps. miss_span(mi) returns the original accepted pre-drift span.
 * Never call commit unless evaluate_roles returned true and completed its fence.
 * On false, materialize DeviceRows via host_row, rescan HostRows-only and take
 * stock route; no native descriptor or changed aa_miss may reach stock getters. */
template<class Spec, class MissSpan>
static bool mode_b_native_self_prepare(NlrModeBFixedIterCache &cache,
    const typename Spec::ActiveData *actives, int n, const int *slots,
    const std::vector<int> &aa_miss, const std::vector<double> *miss_radii,
    const std::vector<int> &source_rec_off, const std::vector<NlrFusedExportRec> &source_recs,
    const std::vector<int> &source_nodes, bool populate_cache, MissSpan miss_span,
    std::vector<ModeBNativePairRow> &rows, std::vector<int> &staged,
    std::vector<int> &drift, ModeBNativeBatchRole<Spec> &role,
    ModeBNativeSelfTransaction &txn)
{
    if(txn.cache || n <= 0 || !actives || !slots || aa_miss.size() != (size_t)n) {return false;}
    role = {};
    if((size_t)n > ModeBDeviceEvalPool::kRetainPinCapBytes /
       (sizeof(typename Spec::ActiveData) + sizeof(ModeBNativePairRow) + sizeof(typename Spec::AccumData))) {return false;}
    auto *owner = cache.native_owner;
    if(!owner || !owner->in_use || owner->queued || owner->ti_current != All.Ti_Current ||
       owner->layout.generation != particle_arena::layout_stamp().generation ||
       !owner->prepare_regions() || cache.native_region >= owner->buffers.size()) {return false;}
    auto &buffer = owner->buffers[cache.native_region];
    if(buffer.used > cache.cand_data.size()) {return false;} // integer shadow must cover every native row
    struct CapacityReceipt {
        NlrModeBFixedIterCache &cache;
        ~CapacityReceipt() {cache.used_bytes = cache.total_capacity_bytes();}
    } capacity_receipt{cache};
    try {
        rows.assign((size_t)n, ModeBNativePairRow{}); staged.clear(); drift.clear();
        txn.pending.clear(); txn.pending.reserve((size_t)n);
        size_t end_ids = cache.cand_data.size(), add_recs = 0, add_nodes = 0;
        const int local = ghost_get_num_local();
        for(int aa = 0; aa < n; ++aa) {
            auto &row = rows[(size_t)aa]; const int slot = slots[aa], mi = aa_miss[(size_t)aa];
            if(slot < 0 || slot >= cache.num_slots) {return false;}
            const double pos[3] = {(double)actives[aa].pos[0], (double)actives[aa].pos[1], (double)actives[aa].pos[2]};
            if(mi >= 0 && miss_radii && (size_t)mi >= miss_radii->size()) {return false;}
            double h = mi >= 0 && miss_radii ? (*miss_radii)[(size_t)mi] : (double)actives[aa].h_search;
            for(int d = 0; d < 3; ++d) {row.filter_query.pos[d] = pos[d];}
            row.filter_query.h_search = h;
            const int *ids = nullptr; int count = 0;
            if(mi < 0) {
                const auto tag = cache.slot_cached[(size_t)slot];
                if(!cache.is_hit(slot, (double)actives[aa].h_search, pos, tag) ||
                   (tag != ModeBRowStorage::HostRows && tag != ModeBRowStorage::DeviceRows)) {return false;}
                const size_t off = cache.cand_off[(size_t)slot]; count = cache.cand_cnt[(size_t)slot];
                if(count < 0 || off > cache.cand_data.size() || (size_t)count > cache.cand_data.size() - off) {return false;}
                if(tag == ModeBRowStorage::DeviceRows) {
                    if(off > buffer.used || (size_t)count > buffer.used - off || off > (size_t)INT_MAX) {return false;}
                    row.storage = tag; row.offset = (int)off; row.length = count; continue;
                }
                ids = count ? cache.cand_data.data() + off : nullptr;
                h = cache.cached_radius[(size_t)slot];
                row.filter_query.h_search = h;
            } else {
                if(miss_radii && (size_t)mi >= miss_radii->size()) {return false;}
                const auto span = miss_span(mi); ids = span.first; count = span.second;
            }
            if(count < 0 || (count && !ids) || staged.size() > (size_t)INT_MAX - (size_t)count ||
               (size_t)count > ModeBDeviceEvalPool::kRetainPinCapBytes/sizeof(int) ||
               staged.size() > ModeBDeviceEvalPool::kRetainPinCapBytes/sizeof(int) - (size_t)count) {return false;}
            for(int k = 0; k < count; ++k) {if(ids[k] < 0 || ids[k] >= local) {return false;}}
            row.offset = (int)staged.size(); row.length = count;
            if(count) {staged.insert(staged.end(), ids, ids + count);}
            if(mi >= 0 && count) {drift.insert(drift.end(), ids, ids + count);}
            if(!populate_cache) {continue;}
            if(end_ids > (size_t)INT_MAX - (size_t)count) {return false;}
            int r0, r1;
            if(mi < 0) {
                r0 = cache.rec_off[(size_t)slot]; const int nr = cache.rec_cnt[(size_t)slot];
                if(r0 < 0 || nr < 0 || r0 > INT_MAX - nr) {return false;}
                r1 = r0 + nr;
            } else {
                if((size_t)mi + 1u >= source_rec_off.size()) {return false;}
                r0 = source_rec_off[(size_t)mi]; r1 = source_rec_off[(size_t)mi + 1u];
            }
            const auto &records = mi < 0 ? cache.csr_recs : source_recs;
            const auto &node_ids = mi < 0 ? cache.csr_nodes : source_nodes;
            if(r0 < 0 || r1 < r0 || (size_t)r1 > records.size()) {return false;}
            size_t nodes = 0;
            for(int r = r0; r < r1; ++r) {
                const auto &rec = records[(size_t)r];
                if(rec.node_off < 0 || rec.n_nodes < 0 || (size_t)rec.node_off > node_ids.size() ||
                   (size_t)rec.n_nodes > node_ids.size() - (size_t)rec.node_off) {return false;}
                nodes += (size_t)rec.n_nodes;
            }
            if(nodes > (size_t)INT_MAX || cache.csr_recs.size() + add_recs > (size_t)INT_MAX - (size_t)(r1-r0) ||
               cache.csr_nodes.size() + add_nodes > (size_t)INT_MAX - nodes) {return false;}
            row.cache_offset = (int)end_ids;
            txn.pending.push_back({slot, end_ids, count, (int)(cache.csr_recs.size()+add_recs), r1-r0,
                                   h, {pos[0], pos[1], pos[2]}});
            end_ids += (size_t)count; add_recs += (size_t)(r1-r0); add_nodes += nodes;
        }
        std::sort(txn.pending.begin(), txn.pending.end(), [](const auto &x, const auto &y) {return x.slot < y.slot;});
        for(size_t k = 1; k < txn.pending.size(); ++k) {
            if(txn.pending[k-1].slot == txn.pending[k].slot) {return false;}
        }
        std::sort(drift.begin(), drift.end()); drift.erase(std::unique(drift.begin(), drift.end()), drift.end());
        if(drift.size() > (size_t)INT_MAX) {return false;}
        const size_t cap = NlrModeBFixedIterCache::kMaxBytes;
        auto room_for = [&](size_t old_bytes) {
            const size_t total = cache.total_capacity_bytes();
            return total <= cap && old_bytes <= total ? cap - total + old_bytes : size_t(0);
        };
        if(!mode_b_native_self_reserve(cache.cand_data, end_ids, room_for(cache.cand_data.capacity()*sizeof(int))) ||
           !mode_b_native_self_reserve(cache.csr_recs, cache.csr_recs.size()+add_recs, room_for(cache.csr_recs.capacity()*sizeof(NlrFusedExportRec))) ||
           !mode_b_native_self_reserve(cache.csr_nodes, cache.csr_nodes.size()+add_nodes, room_for(cache.csr_nodes.capacity()*sizeof(int))) ||
           !mode_b_native_rows_reserve(*owner, buffer, end_ids, room_for(buffer.capacity_bytes())) ||
           cache.total_capacity_bytes() > cap) {return false;}
        txn.cache = &cache; txn.buffer = &buffer; txn.old_ids = cache.cand_data.size();
        txn.old_recs = cache.csr_recs.size(); txn.old_nodes = cache.csr_nodes.size(); txn.end_ids = end_ids;
        cache.cand_data.resize(end_ids);
        // No allocation follows these reserves; all appended destinations are disjoint.
        for(int aa = 0; aa < n; ++aa) {
            const auto &row = rows[(size_t)aa]; if(row.cache_offset < 0) {continue;}
            const int mi = aa_miss[(size_t)aa];
            if(row.length) {memcpy(cache.cand_data.data() + row.cache_offset, staged.data() + row.offset, (size_t)row.length*sizeof(int));}
            const int slot = slots[aa];
            const int r0 = mi < 0 ? cache.rec_off[(size_t)slot] : source_rec_off[(size_t)mi];
            const int r1 = mi < 0 ? r0 + cache.rec_cnt[(size_t)slot] : source_rec_off[(size_t)mi+1u];
            for(int r = r0; r < r1; ++r) {
                // Index old prefixes after reserves. No retained vector references,
                // and no self-range vector::insert when promoting a HostRows hit.
                auto rec = mi < 0 ? cache.csr_recs[(size_t)r] : source_recs[(size_t)r];
                const int from = rec.node_off; rec.node_off = (int)cache.csr_nodes.size();
                for(int k = 0; k < rec.n_nodes; ++k) {
                    const int node = mi < 0 ? cache.csr_nodes[(size_t)from+(size_t)k]
                                           : source_nodes[(size_t)from+(size_t)k];
                    cache.csr_nodes.push_back(node);
                }
                cache.csr_recs.push_back(rec);
            }
        }
        role.actives = actives; role.rows = &rows; role.staged_ids = &staged; role.drift_ids = &drift; role.retained = &buffer;
        txn.ready = true; cache.used_bytes = cache.total_capacity_bytes(); return true;
    } catch(const std::bad_alloc&) {txn.rollback(); return false;}
}
#endif

/* Cross-call Mode-B symmetric neighborhood cache shared across same-step
 * sink passes (SinkEnv1 -> SinkEnv2 -> SinkFeed -> SinkSwk) and hydro corridor
 * passes (GradientsSpec -> GradientsIterSpec -> HydroForceSpec) on multi-rank runs.
 * Keyed on exact step/tree/active-set metadata and invalidated in O(1) via atomic
 * epoch bump on every tree, particle-slot, position, type, density, or drift
 * mutation (and via RAII on consumer-only exit). Total capacity is capped at 64 MiB. */
struct NlrModeBSymStepCache {
    std::atomic<bool>      valid{false};
    std::atomic<uint64_t>  epoch{0};
    integertime            ti_current         = -1;
    int                    num_local          = -1;
    int                    ntask              = -1;
    unsigned int           neighbor_type_mask = 0;
    mode_b_radius_policy_t radius_policy      = MODE_B_RADIUS_DEFAULT;
    double                 jscale             = 0.0;
    std::vector<int>       active_indices;
    std::vector<int>       subgroup_slots;
    std::vector<std::pair<int, int>> sorted_idx_slot;
    NlrModeBFixedIterCache cache;

    void invalidate() {
        valid.store(false, std::memory_order_release);
        epoch.fetch_add(1u, std::memory_order_acq_rel);
    }

    void release() {
        valid.store(false, std::memory_order_release);
        epoch.fetch_add(1u, std::memory_order_acq_rel);
        std::vector<int>().swap(active_indices);
        std::vector<int>().swap(subgroup_slots);
        std::vector<std::pair<int, int>>().swap(sorted_idx_slot);
        cache.release();
    }

    bool matches_meta(integertime ti, int nloc, int nt, unsigned int tbm,
                      mode_b_radius_policy_t rpol, double js) const
    {
        return valid.load(std::memory_order_acquire) &&
               ti_current == ti && num_local == nloc && ntask == nt &&
               neighbor_type_mask == tbm && radius_policy == rpol && jscale == js &&
               cache.num_slots == (int)active_indices.size();
    }

    bool project_slots(integertime ti, int nloc, int nt, unsigned int tbm,
                       mode_b_radius_policy_t rpol, double js,
                       const int *alist, int n,
                       std::vector<int>& out_slots, int *out_n_mapped)
    {
        out_slots.clear();
        if(out_n_mapped) {*out_n_mapped = 0;}
        if(!matches_meta(ti, nloc, nt, tbm, rpol, js)) {return false;}
        if(n == (int)active_indices.size() &&
           (n == 0 || std::memcmp(active_indices.data(), alist, (size_t)n * sizeof(int)) == 0)) {
            if(out_n_mapped) {*out_n_mapped = n;}
            return true;
        }
        if(n <= 0 || !alist || active_indices.empty()) {return true;}
        if(sorted_idx_slot.size() != active_indices.size()) {
            sorted_idx_slot.resize(active_indices.size());
            for(size_t s = 0; s < active_indices.size(); s++) {
                sorted_idx_slot[s] = {active_indices[s], (int)s};
            }
            std::sort(sorted_idx_slot.begin(), sorted_idx_slot.end(),
                      [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                          return a.first < b.first;
                      });
        }
        out_slots.assign((size_t)n, -1);
        int mapped = 0;
        for(int aa = 0; aa < n; aa++) {
            const int pidx = alist[aa];
            auto it = std::lower_bound(sorted_idx_slot.begin(), sorted_idx_slot.end(), pidx,
                                       [](const std::pair<int, int>& e, int key) {return e.first < key;});
            if(it != sorted_idx_slot.end() && it->first == pidx) {
                out_slots[(size_t)aa] = it->second;
                mapped++;
            }
        }
        if(out_n_mapped) {*out_n_mapped = mapped;}
        return true;
    }

    bool reset_for_producer(integertime ti, int nloc, int nt, unsigned int tbm,
                            mode_b_radius_policy_t rpol, double js,
                            const int *alist, int n)
    {
        valid.store(false, std::memory_order_release);
        sorted_idx_slot.clear();
        if(n <= 0 || !alist) {
            cache.release();
            return false;
        }
        const size_t n_u = (size_t)n;
        const size_t outer_req = n_u * 2u * sizeof(int);
        if(outer_req >= NlrModeBFixedIterCache::kMaxBytes) {
            release();
            return false;
        }
        if(active_indices.capacity() < n_u || (active_indices.capacity() > n_u * 2u && active_indices.capacity() * sizeof(int) > (2u << 20))) {
            std::vector<int>().swap(active_indices);
            std::vector<int>().swap(subgroup_slots);
            std::vector<std::pair<int, int>>().swap(sorted_idx_slot);
            active_indices.reserve(n_u);
            subgroup_slots.reserve(n_u);
        }
        active_indices.assign(alist, alist + n);
        subgroup_slots.resize(n_u);
        for(int aa = 0; aa < n; aa++) {subgroup_slots[(size_t)aa] = aa;}
        const size_t outer_cap = (active_indices.capacity() + subgroup_slots.capacity()) * sizeof(int);
        if(outer_cap >= NlrModeBFixedIterCache::kMaxBytes) {
            release();
            return false;
        }
        cache.reset_for_step(n, /*with_pos=*/true, outer_cap);
        if(cache.num_slots != n) {
            release();
            return false;
        }
        ti_current         = ti;
        num_local          = nloc;
        ntask              = nt;
        neighbor_type_mask = tbm;
        radius_policy      = rpol;
        jscale             = js;
        return true;
    }
};

/* Independent receiver-side step cache for same-step symmetric remote queries.
 * Armed on every rank regardless of local N_active == 0 so idle ranks still
 * reuse local candidate walks for incoming remote queries across consecutive passes. */
struct NlrModeBSymPeerCache {
    std::atomic<bool>      valid{false};
    std::atomic<uint64_t>  epoch{0};
    integertime            ti_current         = -1;
    int                    num_local          = -1;
    int                    ntask              = -1;
    unsigned int           neighbor_type_mask = 0;
    mode_b_radius_policy_t radius_policy      = MODE_B_RADIUS_DEFAULT;
    double                 jscale             = 0.0;
    NlrModeBPeerIterCache  cache;

    void invalidate() {
        valid.store(false, std::memory_order_release);
        epoch.fetch_add(1u, std::memory_order_acq_rel);
    }

    void release() {
        valid.store(false, std::memory_order_release);
        epoch.fetch_add(1u, std::memory_order_acq_rel);
        cache.release();
    }

    bool matches(integertime ti, int nloc, int nt, unsigned int tbm,
                 mode_b_radius_policy_t rpol, double js) const {
        return valid.load(std::memory_order_acquire) &&
               ti_current == ti && num_local == nloc && ntask == nt &&
               neighbor_type_mask == tbm && radius_policy == rpol && jscale == js;
    }

    void reset_for_producer(integertime ti, int nloc, int nt, unsigned int tbm,
                            mode_b_radius_policy_t rpol, double js) {
        valid.store(false, std::memory_order_release);
        ti_current         = ti;
        num_local          = nloc;
        ntask              = nt;
        neighbor_type_mask = tbm;
        radius_policy      = rpol;
        jscale             = js;
        cache.reset_generation();
    }
};

/* Spec-independent persistent scratch workspace for mode_b_remote_evaluate_into_buffer<Spec>.
 * Eliminates millions of per-call std::vector heap alloc/frees across Mode-B calls (tsink alone
 * holds modeb_nthreads * NTask inner vectors) while capping retained host DRAM at 64 MiB. */
struct ModeBRemoteWorkspace {
    static constexpr size_t kMaxRetainedBytes = 64u << 20;
    struct SelfCandRef { int tid; size_t off; int len; };
    struct AaMeta { int tid; int rec_off; int n_recs; int node_off; int n_nodes; };
    struct Provenance {
        int source_gidx; int source_peer; int source_qi;
        int origin_slot; int origin_rank;
    };

    bool in_use = false;
    uint32_t release_count = 0;
    ModeBExportSink export_sink;
    std::vector<ModeBExportSink> tsink;
    std::vector<std::vector<NlrFusedExportRec>> trecs;
    std::vector<std::vector<int>> tnodes;
    std::vector<std::vector<int>> flat_self_cands;
    std::vector<std::vector<int>> tscratch;
    std::vector<SelfCandRef> flat_self_refs;
    std::vector<AaMeta> meta;
    std::vector<int> csr_rec_off;
    std::vector<NlrFusedExportRec> csr_recs;
    std::vector<int> csr_nodes;
    std::vector<int> aa_miss_idx;
    std::vector<int> miss_to_aa;
    std::vector<double> miss_walk_radii;
    std::vector<double> queries;
    std::vector<int> pruned_nodes;
    std::vector<int> raw_off;
    std::vector<int> raw;
    std::vector<ModeBDeviceQuery> q_dev;
    std::vector<int> filtered_off;
    std::vector<int> filtered;
    std::vector<int> group_peers;
    std::vector<Provenance> peer_provenance;
    std::vector<int> peer_nodelist_flat;
    std::vector<int> peer_nnodes;
    std::vector<NlrModeBPeerIterCache::Key> peer_cache_keys;
    std::vector<ModeBNativePairRow> self_native_rows;
    std::vector<int> self_native_staged_ids;
    std::vector<int> self_native_drift_ids;
    std::vector<ModeBNativePairRow> peer_native_rows;
    std::vector<int> peer_native_staged_ids;
    std::vector<int> peer_native_drift_ids;

    size_t bulk_capacity_bytes() const {
        size_t b = 0;
        for(const auto &v : trecs) {b += v.capacity() * sizeof(NlrFusedExportRec);}
        for(const auto &v : tnodes) {b += v.capacity() * sizeof(int);}
        for(const auto &v : flat_self_cands) {b += v.capacity() * sizeof(int);}
        for(const auto &v : tscratch) {b += v.capacity() * sizeof(int);}
        b += flat_self_refs.capacity() * sizeof(SelfCandRef);
        b += meta.capacity() * sizeof(AaMeta);
        b += csr_rec_off.capacity() * sizeof(int);
        b += csr_recs.capacity() * sizeof(NlrFusedExportRec);
        b += csr_nodes.capacity() * sizeof(int);
        b += aa_miss_idx.capacity() * sizeof(int);
        b += miss_to_aa.capacity() * sizeof(int);
        b += miss_walk_radii.capacity() * sizeof(double);
        b += queries.capacity() * sizeof(double);
        b += pruned_nodes.capacity() * sizeof(int);
        b += raw_off.capacity() * sizeof(int);
        b += raw.capacity() * sizeof(int);
        b += q_dev.capacity() * sizeof(ModeBDeviceQuery);
        b += filtered_off.capacity() * sizeof(int);
        b += filtered.capacity() * sizeof(int);
        b += group_peers.capacity() * sizeof(int);
        b += peer_provenance.capacity() * sizeof(Provenance);
        b += peer_nodelist_flat.capacity() * sizeof(int);
        b += peer_nnodes.capacity() * sizeof(int);
        b += peer_cache_keys.capacity() * sizeof(NlrModeBPeerIterCache::Key);
        b += self_native_rows.capacity() * sizeof(ModeBNativePairRow);
        b += self_native_staged_ids.capacity() * sizeof(int);
        b += self_native_drift_ids.capacity() * sizeof(int);
        b += peer_native_rows.capacity() * sizeof(ModeBNativePairRow);
        b += peer_native_staged_ids.capacity() * sizeof(int);
        b += peer_native_drift_ids.capacity() * sizeof(int);
        return b;
    }

    size_t capacity_bytes() const {
        size_t b = bulk_capacity_bytes();
        for(const auto &v : export_sink.nodes_per_peer) {b += v.capacity() * sizeof(int);}
        b += export_sink.touched_peers.capacity() * sizeof(int);
        for(const auto &s : tsink) {
            for(const auto &v : s.nodes_per_peer) {b += v.capacity() * sizeof(int);}
            b += s.touched_peers.capacity() * sizeof(int);
        }
        return b;
    }

    void clear_sizes() {
        export_sink.clear_all();
        for(auto &s : tsink) {s.clear_all();}
        for(auto &v : trecs) {v.clear();}
        for(auto &v : tnodes) {v.clear();}
        for(auto &v : flat_self_cands) {v.clear();}
        for(auto &v : tscratch) {v.clear();}
        flat_self_refs.clear();
        meta.clear();
        csr_rec_off.clear();
        csr_recs.clear();
        csr_nodes.clear();
        aa_miss_idx.clear();
        miss_to_aa.clear();
        miss_walk_radii.clear();
        queries.clear();
        pruned_nodes.clear();
        raw_off.clear();
        raw.clear();
        q_dev.clear();
        filtered_off.clear();
        filtered.clear();
        group_peers.clear();
        peer_provenance.clear();
        peer_nodelist_flat.clear();
        peer_nnodes.clear();
        peer_cache_keys.clear();
        self_native_rows.clear();
        self_native_staged_ids.clear();
        self_native_drift_ids.clear();
        peer_native_rows.clear();
        peer_native_staged_ids.clear();
        peer_native_drift_ids.clear();
    }

    /* Bulk non-tsink capacities are checked every release; per-thread/per-rank tsink
     * inner vector capacities are checked every 64 releases to avoid O(threads*NTask) scans. */
    void trim_if_over_cap() {
        clear_sizes();
        const bool full_check = ((++release_count & 63u) == 0u);
        if(bulk_capacity_bytes() <= kMaxRetainedBytes && (!full_check || capacity_bytes() <= kMaxRetainedBytes)) {
            return;
        }
        for(auto &v : flat_self_cands) {std::vector<int>().swap(v);}
        for(auto &v : trecs) {std::vector<NlrFusedExportRec>().swap(v);}
        for(auto &v : tnodes) {std::vector<int>().swap(v);}
        for(auto &v : tscratch) {std::vector<int>().swap(v);}
        std::vector<SelfCandRef>().swap(flat_self_refs);
        std::vector<AaMeta>().swap(meta);
        std::vector<int>().swap(csr_rec_off);
        std::vector<NlrFusedExportRec>().swap(csr_recs);
        std::vector<int>().swap(csr_nodes);
        std::vector<double>().swap(queries);
        std::vector<int>().swap(raw_off);
        std::vector<int>().swap(raw);
        std::vector<ModeBDeviceQuery>().swap(q_dev);
        std::vector<int>().swap(filtered_off);
        std::vector<int>().swap(filtered);
        std::vector<Provenance>().swap(peer_provenance);
        std::vector<int>().swap(peer_nodelist_flat);
        std::vector<int>().swap(peer_nnodes);
        std::vector<NlrModeBPeerIterCache::Key>().swap(peer_cache_keys);
        std::vector<ModeBNativePairRow>().swap(self_native_rows);
        std::vector<int>().swap(self_native_staged_ids);
        std::vector<int>().swap(self_native_drift_ids);
        std::vector<ModeBNativePairRow>().swap(peer_native_rows);
        std::vector<int>().swap(peer_native_staged_ids);
        std::vector<int>().swap(peer_native_drift_ids);
        if(capacity_bytes() > kMaxRetainedBytes) {
            release();
        }
    }

    void release() {
        export_sink = ModeBExportSink{};
        std::vector<ModeBExportSink>().swap(tsink);
        std::vector<std::vector<NlrFusedExportRec>>().swap(trecs);
        std::vector<std::vector<int>>().swap(tnodes);
        std::vector<std::vector<int>>().swap(flat_self_cands);
        std::vector<std::vector<int>>().swap(tscratch);
        std::vector<SelfCandRef>().swap(flat_self_refs);
        std::vector<AaMeta>().swap(meta);
        std::vector<int>().swap(csr_rec_off);
        std::vector<NlrFusedExportRec>().swap(csr_recs);
        std::vector<int>().swap(csr_nodes);
        std::vector<int>().swap(aa_miss_idx);
        std::vector<int>().swap(miss_to_aa);
        std::vector<double>().swap(miss_walk_radii);
        std::vector<double>().swap(queries);
        std::vector<int>().swap(pruned_nodes);
        std::vector<int>().swap(raw_off);
        std::vector<int>().swap(raw);
        std::vector<ModeBDeviceQuery>().swap(q_dev);
        std::vector<int>().swap(filtered_off);
        std::vector<int>().swap(filtered);
        std::vector<int>().swap(group_peers);
        std::vector<Provenance>().swap(peer_provenance);
        std::vector<int>().swap(peer_nodelist_flat);
        std::vector<int>().swap(peer_nnodes);
        std::vector<NlrModeBPeerIterCache::Key>().swap(peer_cache_keys);
        std::vector<ModeBNativePairRow>().swap(self_native_rows);
        std::vector<int>().swap(self_native_staged_ids);
        std::vector<int>().swap(self_native_drift_ids);
        std::vector<ModeBNativePairRow>().swap(peer_native_rows);
        std::vector<int>().swap(peer_native_staged_ids);
        std::vector<int>().swap(peer_native_drift_ids);
    }
};

static ModeBRemoteWorkspace g_nlr_mode_b_remote_ws;

struct ModeBRemoteWorkspaceLease {
    ModeBRemoteWorkspace *ws = nullptr;
    bool owns_heap = false;
    ModeBRemoteWorkspaceLease() {
        /* mode_b_remote_evaluate_into_buffer is collective and single-threaded at entry;
         * nested/re-entrant or parallel-region calls fall back to a heap-owned workspace. */
#ifdef _OPENMP
        if(!omp_in_parallel() && !g_nlr_mode_b_remote_ws.in_use) {
#else
        if(!g_nlr_mode_b_remote_ws.in_use) {
#endif
            g_nlr_mode_b_remote_ws.in_use = true;
            ws = &g_nlr_mode_b_remote_ws;
            ws->clear_sizes();
        } else {
            ws = new ModeBRemoteWorkspace();
            owns_heap = true;
        }
    }
    ModeBRemoteWorkspaceLease(const ModeBRemoteWorkspaceLease&) = delete;
    ModeBRemoteWorkspaceLease& operator=(const ModeBRemoteWorkspaceLease&) = delete;
    ~ModeBRemoteWorkspaceLease() {
        if(!ws) {return;}
        if(owns_heap) {
            delete ws;
        } else {
            ws->trim_if_over_cap();
            ws->in_use = false;
        }
    }
    ModeBRemoteWorkspace& operator*() const {return *ws;}
    ModeBRemoteWorkspace* operator->() const {return ws;}
};

static NlrModeBSymStepCache g_nlr_mode_b_sym_step_cache;
static NlrModeBSymPeerCache g_nlr_mode_b_sym_peer_cache;

void nlr_mode_b_sym_step_cache_invalidate(void)
{
    g_nlr_mode_b_sym_step_cache.invalidate();
    g_nlr_mode_b_sym_peer_cache.invalidate();
}

void nlr_mode_b_sym_step_cache_release(void)
{
    g_nlr_mode_b_sym_step_cache.release();
    g_nlr_mode_b_sym_peer_cache.release();
    if(!g_nlr_mode_b_remote_ws.in_use) {g_nlr_mode_b_remote_ws.release();}
}

/* Keep the stock true-h chunks intact. Full-envelope-only nodes fill spare
 * slots, then additional chunks whose scalar answer is explicitly zero. Thus
 * each entry/scalar alternative covers the same CURRENT numerical subset,
 * including mixed replies, while all Entry chunks cover the whole envelope. */
template <typename ActiveData>
static void mode_b_append_entry_queries(
    const NlrModeBEntryQueryEnvelope<ActiveData> &prototype,
    const int *full_nodes, int count, const double pos[3],
    std::vector<NlrModeBEntryQueryEnvelope<ActiveData>> &out)
{
    std::vector<int> current, extra;
    current.reserve((size_t)count);
    extra.reserve((size_t)count);
    for(int k = 0; k < count; ++k) {
        (mode_b_oneway_node_overlaps_query(pos, (double)prototype.active.h_search, full_nodes[k])
            ? current : extra).push_back(full_nodes[k]);
    }
    const size_t first = out.size();
    for(size_t begin = 0; begin < current.size(); begin += NODELISTLENGTH) {
        auto query = prototype;
        /* Chunk membership differs from the older pruned peer-cache key. Do
         * not reuse that key without a matching full-envelope certificate. */
        query.cache_slot = -1;
        query.n_nodes = (int)std::min((size_t)NODELISTLENGTH, current.size() - begin);
        query.full_n_nodes = query.n_nodes;
        for(int k = 0; k < NODELISTLENGTH; ++k) {
            query.NodeList[k] = query.full_nodes[k] = k < query.n_nodes ? current[begin + (size_t)k] : -1;
        }
        out.push_back(query);
    }
    size_t next = 0;
    if(out.size() > first) {
        auto &last = out.back();
        while(last.full_n_nodes < NODELISTLENGTH && next < extra.size()) {
            last.full_nodes[last.full_n_nodes++] = extra[next++];
        }
    }
    while(next < extra.size()) {
        auto query = prototype;
        query.cache_slot = -1;
        query.n_nodes = 0; /* ZERO scalar answer, never a root-walk request. */
        query.full_n_nodes = 0;
        for(int k = 0; k < NODELISTLENGTH; ++k) {query.NodeList[k] = query.full_nodes[k] = -1;}
        while(query.full_n_nodes < NODELISTLENGTH && next < extra.size()) {
            query.full_nodes[query.full_n_nodes++] = extra[next++];
        }
        out.push_back(query);
    }
}

template <typename Spec>
static void mode_b_remote_evaluate_into_buffer(
    const neighbor_loop_args& args,
    const double *radii,
    const typename Spec::CallScalars& cs,
    const typename Spec::DeviceContext& ctx,         /* caller-owned */
    unsigned int neighbor_type_mask,                  /* explicit caller param */
    typename Spec::AccumData *accums_out,             /* size = args.num_active; caller-owned */
    NlrModeBFixedIterCache *iter_cache = nullptr,     /* optional fixed-radius or envelope cross-iter/step cache */
    const int *subgroup_slots = nullptr,              /* [N] maps aa -> subgroup slot in iter_cache */
    bool populate_cache = true,                       /* false for read-only consumer hits */
    int iter_index = 0,                               /* current iteration (envelope inflation applies at iter > 0) */
    NlrModeBPeerIterCache *peer_cache = nullptr,      /* optional receiver-side cross-iter/step candidate cache */
    bool peer_cache_populate = true,                 /* false for read-only peer-cache consumers */
    ModeBNeighborCacheSnapshot *retain = nullptr,
    ModeBFusedLocalEpochSlotState<Spec> *local_epoch_state = nullptr)
{
    using ActiveData    = typename Spec::ActiveData;
    using AccumData     = typename Spec::AccumData;
    using DeviceCtx     = typename Spec::DeviceContext;
    using Envelope      = NlrQueryEnvelope<ActiveData>;
    using ReplyEnvelope = NlrReplyEnvelope<AccumData>;

    static_assert(std::is_trivially_copyable<Envelope>::value,
        "NlrQueryEnvelope must be trivially-copyable for byte-level MPI transfer");
    static_assert(std::is_trivially_copyable<ReplyEnvelope>::value,
        "NlrReplyEnvelope must be trivially-copyable for byte-level MPI transfer");

    const int N    = args.num_active;     /* may be 0 on this rank; collective entry */
    const int nt   = NTask;
    const int rank = ThisTask;

    std::vector<ActiveData> actives_host;
    ActiveData *actives = nullptr;
    if(N > 0) {
        actives_host.resize(N);
        build_self_actives_host_pre_drift<Spec>(args, ctx, radii, cs,
                                                  actives_host.data());
        actives = actives_host.data();
    }

    ModeBRemoteWorkspaceLease ws_lease;
    ModeBRemoteWorkspace &ws = *ws_lease;

    const double jscale = nlr_spec_symmetric_j_radius_scale<Spec>();

    static const ModeBTopleafMap no_topleaf_map;
    const ModeBTopleafMap &topleaf_map = (N > 0 && nt > 1) ? mode_b_topleaf_map_current() : no_topleaf_map;
    ModeBExportSink &export_sink = ws.export_sink;
    if(N > 0 && nt > 1) { export_sink.ensure_size(nt); export_sink.clear_all(); }

    std::vector<int> &csr_rec_off = ws.csr_rec_off;
    std::vector<NlrFusedExportRec> &csr_recs = ws.csr_recs;
    std::vector<int> &csr_nodes = ws.csr_nodes;

    const int modeb_nthreads = gizmo_host_thread_count();

    const bool use_cache = (iter_cache != nullptr && subgroup_slots != nullptr && iter_cache->num_slots > 0);
    const bool use_envelope = (use_cache && iter_cache->envelope_mode && nlr_spec_modeb_envelope_iter_cache_v<Spec>);
    bool native_self_admit = false;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    if constexpr (nlr_spec_modeb_fused_filter_eval_eligible_v<Spec> && nlr_local_epochs<Spec>::value) {
        native_self_admit = use_envelope && iter_cache->native_owner &&
            iter_cache->native_owner->in_use && !iter_cache->native_owner->queued &&
            iter_cache->native_owner->ti_current == All.Ti_Current &&
            iter_cache->native_owner->layout.generation == particle_arena::layout_stamp().generation &&
            ctx.P == P && nlr_spec_mode_b_device_eval_allowed<Spec>(ctx);
    }
#endif
    std::vector<int> &aa_miss_idx = ws.aa_miss_idx;
    std::vector<int> &miss_to_aa = ws.miss_to_aa;
    int n_miss = N;
    if(use_cache && N > 0) {
        aa_miss_idx.assign(N, -1);
        miss_to_aa.reserve(N);
        for(int aa = 0; aa < N; aa++) {
            const int slot = subgroup_slots[aa];
            const double h_q = (nt > 1) ? (double)actives[aa].h_search : radii[aa];
            double pos_q[3];
            if(iter_cache->check_pos) {
                if(nt > 1) {
                    pos_q[0] = (double)actives[aa].pos[0];
                    pos_q[1] = (double)actives[aa].pos[1];
                    pos_q[2] = (double)actives[aa].pos[2];
                } else {
                    const int i = args.active_list[aa];
                    pos_q[0] = (double)args.P[i].Pos[0];
                    pos_q[1] = (double)args.P[i].Pos[1];
                    pos_q[2] = (double)args.P[i].Pos[2];
                }
            }
            const bool native_hit = native_self_admit &&
                iter_cache->is_hit(slot, h_q, iter_cache->check_pos ? pos_q : nullptr, ModeBRowStorage::DeviceRows);
            if(!native_hit && !iter_cache->is_hit(slot, h_q, iter_cache->check_pos ? pos_q : nullptr)) {
                aa_miss_idx[aa] = (int)miss_to_aa.size();
                miss_to_aa.push_back(aa);
            }
        }
        n_miss = (int)miss_to_aa.size();
    }

    /* Wave 74W + 77W: discrete-HBM 1-fence fused filter+drift+eval (+ optional interior
     * local-epoch epilogue) on missed self queries, across BOTH iter 0 (1.0x) and iter >= 1
     * (1.35x envelope, even when some boundary slots hit iter_cache). */
    const bool try_fused_self =
        nlr_spec_modeb_fused_filter_eval_eligible_v<Spec> &&
        gizmo_particle_storage_is_device_resident() &&
        !gizmo_gpu_default_space_is_host() &&
        !gizmo_gpu_memory_is_host_coherent() &&
        ctx.P == P &&
        nt > 1 &&
        n_miss >= nlr_spec_modeb_fused_min_n<Spec>() &&
#ifdef _OPENMP
        !omp_in_parallel() && omp_get_level() == 0 &&
#endif
        nlr_spec_mode_b_device_eval_allowed<Spec>(ctx);

    std::vector<double> &miss_walk_radii = ws.miss_walk_radii;
    if(n_miss > 0 && use_envelope) {
        miss_walk_radii.resize(n_miss);
        for(int mi = 0; mi < n_miss; mi++) {
            const int aa = miss_to_aa[mi];
            const double h_q = (nt > 1) ? (double)actives[aa].h_search : radii[aa];
            miss_walk_radii[mi] = nlr_mode_b_envelope_radius(h_q, iter_index);
        }
    }

    /* Collect SELF candidates PRE-DRIFT for cache misses (all N when uncached).
     * On multi-rank runs (nt > 1), store candidates in per-thread flat buffers
     * to eliminate O(n_miss) per-active heap allocations and malloc contention. */
    using SelfCandRef = ModeBRemoteWorkspace::SelfCandRef;
    using AaMeta = ModeBRemoteWorkspace::AaMeta;
    std::vector<std::vector<int>> cand_self_tree;
    std::vector<std::vector<int>> &flat_self_cands = ws.flat_self_cands;
    std::vector<SelfCandRef>      &flat_self_refs = ws.flat_self_refs;
    bool use_flat_self_cands = false;
    if(n_miss > 0) {
        if constexpr (!nlr_spec_writes_neighbour_mass<Spec>::value) {
            nlr_prepare_mode_b_particle_shadow<Spec>(n_miss);
        }
        if(nt > 1) {
            use_flat_self_cands = true;
            flat_self_refs.assign(n_miss, SelfCandRef{0, 0, 0});
            csr_rec_off.assign(n_miss + 1, 0);
            const bool use_omp_self = (n_miss >= 2) &&
                                      gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK,
                                                              (long long)n_miss * nlr_spec_modeb_omp_work_per_active_v<Spec>);
            if(use_omp_self) {
                const int omp_chunk = nlr_modeb_omp_chunk(n_miss, MODEB_OMP_CHUNK_ACTIVE);
                std::vector<AaMeta> &meta = ws.meta;
                meta.resize(n_miss);
                std::vector<ModeBExportSink> &tsink = ws.tsink;
                if((int)tsink.size() < modeb_nthreads) {tsink.resize(modeb_nthreads);}
                for(int t = 0; t < modeb_nthreads; t++) {tsink[t].ensure_size(nt); tsink[t].clear_all();}
                std::vector<std::vector<NlrFusedExportRec>> &trecs = ws.trecs;
                if((int)trecs.size() < modeb_nthreads) {trecs.resize(modeb_nthreads);}
                for(int t = 0; t < modeb_nthreads; t++) {trecs[t].clear();}
                std::vector<std::vector<int>> &tnodes = ws.tnodes;
                if((int)tnodes.size() < modeb_nthreads) {tnodes.resize(modeb_nthreads);}
                for(int t = 0; t < modeb_nthreads; t++) {tnodes[t].clear();}
                if((int)flat_self_cands.size() < modeb_nthreads) {flat_self_cands.resize(modeb_nthreads);}
                for(auto &v : flat_self_cands) {v.clear();}
                std::vector<std::vector<int>> &tscratch = ws.tscratch;
                if((int)tscratch.size() < modeb_nthreads) {tscratch.resize(modeb_nthreads);}
                mode_b_host_tree_ensure_for_host_fallback_if_worth((long)n_miss);
#ifdef _OPENMP
#pragma omp parallel num_threads(modeb_nthreads)
#endif
                {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    ModeBExportSink& sink = tsink[tid];
                    std::vector<NlrFusedExportRec>& lrecs = trecs[tid];
                    std::vector<int>& lnodes = tnodes[tid];
                    std::vector<int>& lcands = flat_self_cands[tid];
                    std::vector<int>& scratch = tscratch[tid];
                    if(scratch.capacity() < 128) {scratch.reserve(128);}
#ifdef _OPENMP
#pragma omp for schedule(dynamic, omp_chunk)
#endif
                    for(int mi = 0; mi < n_miss; mi++) {
                        const int aa = use_cache ? miss_to_aa[mi] : mi;
                        AaMeta& m = meta[mi];
                        m.tid = tid; m.rec_off = (int)lrecs.size(); m.node_off = (int)lnodes.size();
                        m.n_recs = 0; m.n_nodes = 0;
                        const double h_q = use_envelope ? miss_walk_radii[mi] : (double)actives[aa].h_search;
                        if(h_q <= 0) continue;
                        double pos_arr[3] = {(double)actives[aa].pos[0],
                                             (double)actives[aa].pos[1],
                                             (double)actives[aa].pos[2]};
                        sink.clear_all();
                        scratch.clear();
                        if constexpr (nlr_spec_modeb_raw_gpu_filter_v<Spec>) {
                            const bool walk_raw = try_fused_self ||
                                (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 &&
                                 Spec::search_mode == MODE_B_SEARCH_SYMMETRIC &&
                                 gizmo_particle_storage_is_device_resident());
                            if(walk_raw) {
                                mode_b_walk_and_export_raw(pos_arr, h_q, neighbor_type_mask,
                                                           Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                           &scratch, topleaf_map, sink, jscale);
                            } else {
                                mode_b_walk_and_export(pos_arr, h_q, neighbor_type_mask,
                                                        Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                        &scratch, topleaf_map, sink, jscale);
                            }
                        } else {
                            mode_b_walk_and_export(pos_arr, h_q, neighbor_type_mask,
                                                    Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                    &scratch, topleaf_map, sink, jscale);
                        }
                        if(!scratch.empty()) {
                            const size_t off = lcands.size();
                            lcands.insert(lcands.end(), scratch.begin(), scratch.end());
                            flat_self_refs[mi] = SelfCandRef{tid, off, (int)scratch.size()};
                        }
                        for(int p : sink.sorted_touched_peers()) {
                            if(p == rank) continue;
                            const std::vector<int>& nodes = sink.nodes_per_peer[p];
                            const int nn = (int)nodes.size();
                            NlrFusedExportRec rec;
                            rec.peer = p; rec.node_off = (int)lnodes.size(); rec.n_nodes = nn;
                            lrecs.push_back(rec);
                            lnodes.insert(lnodes.end(), nodes.begin(), nodes.end());
                            m.n_recs++;
                            m.n_nodes += nn;
                        }
                    }
                }
                /* Deterministic active-ordered merge (prefix offsets + OpenMP scatter). */
                size_t total_recs = 0, total_nodes = 0;
                for(int mi = 0; mi < n_miss; mi++) {
                    csr_rec_off[mi] = (int)total_recs;
                    meta[mi].node_off = (int)total_nodes;
                    total_recs += (size_t)meta[mi].n_recs;
                    total_nodes += (size_t)meta[mi].n_nodes;
                }
                csr_rec_off[n_miss] = (int)total_recs;
                csr_recs.resize(total_recs);
                csr_nodes.resize(total_nodes);
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_miss))
#endif
                for(int mi = 0; mi < n_miss; mi++) {
                    const AaMeta& m = meta[mi];
                    if(m.n_recs == 0) continue;
                    const std::vector<NlrFusedExportRec>& lrecs = trecs[m.tid];
                    const std::vector<int>& lnodes = tnodes[m.tid];
                    int rcur = csr_rec_off[mi];
                    int ncur = m.node_off;
                    for(int rr = 0; rr < m.n_recs; rr++) {
                        NlrFusedExportRec rec = lrecs[m.rec_off + rr];
                        const int local_node_off = rec.node_off;
                        rec.node_off = ncur;
                        for(int q = 0; q < rec.n_nodes; q++)
                            csr_nodes[ncur++] = lnodes[local_node_off + q];
                        csr_recs[rcur++] = rec;
                    }
                }
            } else {
                if(flat_self_cands.empty()) {flat_self_cands.resize(1);}
                for(auto &v : flat_self_cands) {v.clear();}
                std::vector<int>& lcands = flat_self_cands[0];
                if(ws.tscratch.empty()) {ws.tscratch.resize(1);}
                std::vector<int>& scratch = ws.tscratch[0];
                if(scratch.capacity() < 128) {scratch.reserve(128);}
                for(int mi = 0; mi < n_miss; mi++) {
                    const int aa = use_cache ? miss_to_aa[mi] : mi;
                    csr_rec_off[mi] = (int)csr_recs.size();
                    const double h_q = use_envelope ? miss_walk_radii[mi] : (double)actives[aa].h_search;
                    if(h_q <= 0) continue;
                    double pos_arr[3] = {(double)actives[aa].pos[0],
                                         (double)actives[aa].pos[1],
                                         (double)actives[aa].pos[2]};
                    export_sink.clear_all();
                    scratch.clear();
                    if constexpr (nlr_spec_modeb_raw_gpu_filter_v<Spec>) {
                        const bool walk_raw = try_fused_self ||
                            (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 &&
                             Spec::search_mode == MODE_B_SEARCH_SYMMETRIC &&
                             gizmo_particle_storage_is_device_resident());
                        if(walk_raw) {
                            mode_b_walk_and_export_raw(pos_arr, h_q, neighbor_type_mask,
                                                       Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                       &scratch, topleaf_map, export_sink, jscale);
                        } else {
                            mode_b_walk_and_export(pos_arr, h_q, neighbor_type_mask,
                                                    Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                    &scratch, topleaf_map, export_sink, jscale);
                        }
                    } else {
                        mode_b_walk_and_export(pos_arr, h_q, neighbor_type_mask,
                                                Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>,
                                                &scratch, topleaf_map, export_sink, jscale);
                    }
                    if(!scratch.empty()) {
                        const size_t off = lcands.size();
                        lcands.insert(lcands.end(), scratch.begin(), scratch.end());
                        flat_self_refs[mi] = SelfCandRef{0, off, (int)scratch.size()};
                    }
                    for(int p : export_sink.sorted_touched_peers()) {
                        if(p == rank) continue;
                        const std::vector<int>& nodes = export_sink.nodes_per_peer[p];
                        const int nn = (int)nodes.size();
                        NlrFusedExportRec rec;
                        rec.peer = p; rec.node_off = (int)csr_nodes.size(); rec.n_nodes = nn;
                        csr_recs.push_back(rec);
                        csr_nodes.insert(csr_nodes.end(), nodes.begin(), nodes.end());
                    }
                }
                csr_rec_off[n_miss] = (int)csr_recs.size();
            }
        } else {
            if(use_cache && (n_miss < N || use_envelope)) {
                std::vector<int> miss_act_idx(n_miss);
                std::vector<double> miss_rad(n_miss);
                for(int mi = 0; mi < n_miss; mi++) {
                    const int aa = miss_to_aa[mi];
                    miss_act_idx[mi] = args.active_list[aa];
                    miss_rad[mi]     = use_envelope ? miss_walk_radii[mi] : radii[aa];
                }
                neighbor_loop_args miss_args = args;
                miss_args.active_list = miss_act_idx.data();
                miss_args.num_active  = n_miss;
                collect_candidates_pre_drift<Spec>(miss_args, miss_rad.data(),
                                                   neighbor_type_mask,
                                                   DispatchPath::ModeB_HostWalker,
                                                   cand_self_tree);
            } else {
                collect_candidates_pre_drift<Spec>(args, radii,
                                                   neighbor_type_mask,
                                                   DispatchPath::ModeB_HostWalker,
                                                   cand_self_tree);
            }
        }
    }

    const bool defer_self_eval = nlr_spec_modeb_allow_self_overlap_v<Spec> && (nt > 1) && (N > 0);

    using XReply = ReplyEnvelope;
    ModeBBoundedExchange<Envelope, XReply> xch;

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    ModeBNativeBatchRole<Spec> self_native_role;
    ModeBNativeSelfTransaction self_native_transaction;
    bool self_native_ready = false;
    using NativeIterScratch = typename nlr_spec_iter_scratch_or_dummy<Spec>::type;
    std::vector<int> native_le_pidx, native_le_cslot, native_le_next;
    std::vector<unsigned char> native_le_interior, native_le_done;
    std::vector<double> native_le_cached_r, native_le_cached_pos, native_le_radii;
    std::vector<NativeIterScratch> native_le_scratch;
    ModeBFusedLocalEpochKernelIO<Spec> native_le_io;
    auto publish_native_local_epoch = [&]() {
        if(self_native_role.epoch_io == nullptr) {return;}
        bool any = false;
        for(int aa = 0; aa < N; ++aa) {
            if(!native_le_done[(size_t)aa]) {continue;} // consumed, not necessarily converged
            const int slot = subgroup_slots[aa];
            local_epoch_state->done[(size_t)slot] = (unsigned char)1u;
            local_epoch_state->next_iter[(size_t)slot] = native_le_next[(size_t)aa];
            local_epoch_state->slot_radii[slot] = native_le_radii[(size_t)aa];
            local_epoch_state->slot_scratch[slot] = native_le_scratch[(size_t)aa];
            any = true;
        }
        if(any) {local_epoch_state->any_done = true;}
        if(native_le_io.stop_code > local_epoch_state->stop_code) {
            local_epoch_state->stop_code = native_le_io.stop_code;
            local_epoch_state->stop_particle = native_le_io.stop_particle;
        }
    };
    /* A refused native frame may still have valid DeviceRows cache hits.
     * Convert only those completed rows at their ORIGINAL cached radius;
     * stock CPU getters must never interpret conservative IDs as exact rows. */
    auto restore_self_host_hits = [&]() {
        if(!native_self_admit) {return;}
        for(int aa = 0; aa < N; ++aa) {
            if(aa_miss_idx[(size_t)aa] >= 0) {continue;}
            const int slot = subgroup_slots[aa];
            if(iter_cache->slot_cached[(size_t)slot] != ModeBRowStorage::DeviceRows) {continue;}
            const double pos[3] = {(double)actives[aa].pos[0], (double)actives[aa].pos[1],
                                   (double)actives[aa].pos[2]};
            if(!mode_b_native_self_host_row(*iter_cache, slot, pos, neighbor_type_mask,
                    Spec::search_mode, nlr_spec_modeb_sym_step_cache_policy_v<Spec>, jscale)) {
                gizmo_fatal_hard_exit_reviewed(7791, "native self cache lost its completed host shadow",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
        }
    };
    if constexpr (nlr_spec_modeb_fused_filter_eval_eligible_v<Spec> && nlr_local_epochs<Spec>::value) {
        if(native_self_admit && N > 0 && !try_fused_self && (n_miss == 0 || use_flat_self_cands)) {
            self_native_ready = mode_b_native_self_prepare<Spec>(*iter_cache, actives, N,
                subgroup_slots, aa_miss_idx, use_envelope ? &miss_walk_radii : nullptr,
                csr_rec_off, csr_recs, csr_nodes, populate_cache,
                [&](int mi) -> std::pair<const int*, int> {
                    const auto &ref = flat_self_refs[(size_t)mi];
                    return {ref.len ? flat_self_cands[(size_t)ref.tid].data() + ref.off : nullptr, ref.len};
                }, ws.self_native_rows, ws.self_native_staged_ids, ws.self_native_drift_ids,
                self_native_role, self_native_transaction);
        }
    }
    if constexpr (nlr_spec_modeb_fused_local_epoch_eligible_v<Spec>) {
        if(self_native_ready) {
            bool any_interior = false, any_edges = false;
            for(int aa = 0; aa < N; ++aa) {
                const int mi = aa_miss_idx[(size_t)aa], slot = subgroup_slots[aa];
                const bool interior = mi < 0 ? iter_cache->rec_cnt[(size_t)slot] == 0
                    : csr_rec_off[(size_t)mi + 1u] == csr_rec_off[(size_t)mi];
                any_interior = any_interior || interior;
                any_edges = any_edges || ws.self_native_rows[(size_t)aa].length > 0;
            }
            /* Whole zero-edge frames stay kernel-free and commit exact empty
             * interiors as HostRows for the existing CPU local-epoch loop. */
            if(any_interior && any_edges) {
                if(!local_epoch_state || !args.active_list || !args.active_call_slot ||
                   !local_epoch_state->slot_radii || !local_epoch_state->slot_scratch ||
                   local_epoch_state->num_slots < 1) {self_native_ready = false;}
                else try {
                    native_le_pidx.resize((size_t)N); native_le_cslot.resize((size_t)N);
                    native_le_interior.resize((size_t)N); native_le_cached_r.resize((size_t)N);
                    if(iter_cache->check_pos) {native_le_cached_pos.resize((size_t)N * 3u);}
                    native_le_radii.resize((size_t)N); native_le_scratch.resize((size_t)N);
                    native_le_next.assign((size_t)N, -1); native_le_done.assign((size_t)N, (unsigned char)0u);
                    /* SlotState storage is allocated before either role can submit. */
                    if((int)local_epoch_state->done.size() < local_epoch_state->num_slots) {
                        local_epoch_state->done.resize((size_t)local_epoch_state->num_slots, (unsigned char)0u);
                    }
                    if((int)local_epoch_state->next_iter.size() < local_epoch_state->num_slots) {
                        local_epoch_state->next_iter.resize((size_t)local_epoch_state->num_slots, -1);
                    }
                    for(int aa = 0; aa < N; ++aa) {
                        const int mi = aa_miss_idx[(size_t)aa], slot = subgroup_slots[aa];
                        if(slot < 0 || slot >= local_epoch_state->num_slots) {
                            self_native_ready = false; break;
                        }
                        native_le_pidx[(size_t)aa] = args.active_list[aa];
                        native_le_cslot[(size_t)aa] = args.active_call_slot[aa];
                        native_le_interior[(size_t)aa] = mi < 0
                            ? (unsigned char)(iter_cache->rec_cnt[(size_t)slot] == 0)
                            : (unsigned char)(csr_rec_off[(size_t)mi + 1u] == csr_rec_off[(size_t)mi]);
                        native_le_cached_r[(size_t)aa] = mi < 0 ? iter_cache->cached_radius[(size_t)slot]
                            : (use_envelope ? miss_walk_radii[(size_t)mi] : (double)actives[aa].h_search);
                        for(int d = 0; iter_cache->check_pos && d < 3; ++d) {
                            native_le_cached_pos[(size_t)aa * 3u + (size_t)d] = mi < 0
                                ? (d == 0 ? iter_cache->cached_pos_x[(size_t)slot]
                                   : d == 1 ? iter_cache->cached_pos_y[(size_t)slot]
                                            : iter_cache->cached_pos_z[(size_t)slot])
                                : (double)actives[aa].pos[d];
                        }
                        native_le_radii[(size_t)aa] = local_epoch_state->slot_radii[slot];
                        native_le_scratch[(size_t)aa] = local_epoch_state->slot_scratch[slot];
                    }
                    if(self_native_ready) {
                        native_le_io.particle_idx = native_le_pidx.data();
                        native_le_io.call_slot = native_le_cslot.data();
                        native_le_io.is_interior = native_le_interior.data();
                        native_le_io.cached_radius = native_le_cached_r.data();
                        native_le_io.cached_pos = iter_cache->check_pos ? native_le_cached_pos.data() : nullptr;
                        native_le_io.radii = native_le_radii.data(); native_le_io.scratch = native_le_scratch.data();
                        native_le_io.next_iter = native_le_next.data(); native_le_io.done = native_le_done.data();
                        native_le_io.iter_index = local_epoch_state->iter_index;
                        native_le_io.this_task = local_epoch_state->this_task;
                        native_le_io.ti_current = local_epoch_state->ti_current;
                        native_le_io.envelope_mode = use_envelope; native_le_io.check_pos = iter_cache->check_pos;
                        self_native_role.epoch_io = &native_le_io;
                    }
                } catch(const std::bad_alloc&) {self_native_ready = false;}
            }
        }
    }
    if(!self_native_ready) {
        self_native_transaction.rollback();
        restore_self_host_hits();
    }
#endif

    auto run_self_drift_cache_eval = [&](ModeBBoundedExchange<Envelope, XReply> *progress_xch) {
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        if constexpr (nlr_spec_modeb_fused_filter_eval_eligible_v<Spec> && nlr_local_epochs<Spec>::value) {
            if(self_native_ready) {
                ModeBNativeBatchRole<Spec> no_peer;
                if(mode_b_native_evaluate_roles<Spec>(*iter_cache->native_owner, no_peer, self_native_role,
                       ctx, cs, neighbor_type_mask, nlr_spec_modeb_sym_step_cache_policy_v<Spec>, jscale,
                       nullptr, accums_out, [&]() {if(progress_xch) {progress_xch->progress();}})) {
                    self_native_transaction.commit();
                    publish_native_local_epoch();
                    self_native_ready = false;
                    return;
                }
                self_native_transaction.rollback();
                self_native_ready = false;
                restore_self_host_hits();
            }
        }
#endif
        bool gpu_fused_self_eval_done = false;
        bool gpu_fused_have_filtered_for_cache = false;
        std::vector<unsigned char> le_done_miss;
        /* Snapshot true cache-hit slots (aa_miss_idx[aa] < 0) BEFORE the iter_cache store loop
         * mutates aa_miss_idx[aa] = -1 for newly stored misses (prevents P0-1 overflow & double-eval). */
        std::vector<int>        fused_hit_aa;
        std::vector<ActiveData> fused_hit_actives;
        std::vector<AccumData>  fused_hit_accums;
        if(n_miss > 0) {
            if(use_flat_self_cands) {
                const mode_b_radius_policy_t rpol = nlr_spec_modeb_sym_step_cache_policy_v<Spec>;
                size_t total_cands = 0;
                for(const auto& b : flat_self_cands) {total_cands += b.size();}
                if(total_cands > 0) {
                    std::vector<double> &queries = ws.queries;
                    queries.resize((size_t)n_miss * 4u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_miss))
#endif
                    for(int mi = 0; mi < n_miss; mi++) {
                        if(flat_self_refs[mi].len <= 0) {
                            queries[(size_t)mi * 4u + 0] = 0.0;
                            queries[(size_t)mi * 4u + 1] = 0.0;
                            queries[(size_t)mi * 4u + 2] = 0.0;
                            queries[(size_t)mi * 4u + 3] = 0.0;
                            continue;
                        }
                        const int aa = use_cache ? miss_to_aa[mi] : mi;
                        queries[(size_t)mi * 4u + 0] = (double)actives[aa].pos[0];
                        queries[(size_t)mi * 4u + 1] = (double)actives[aa].pos[1];
                        queries[(size_t)mi * 4u + 2] = (double)actives[aa].pos[2];
                        queries[(size_t)mi * 4u + 3] = use_envelope ? miss_walk_radii[mi] : (double)actives[aa].h_search;
                    }
                    bool gpu_filtered_self = false;
                    if constexpr (nlr_spec_modeb_raw_gpu_filter_v<Spec>) {
                        const size_t min_raw_fused = nlr_spec_modeb_fused_min_raw<Spec>();
                        const bool can_try_fused_here = try_fused_self && (n_miss > 0) &&
                            (total_cands >= min_raw_fused) && (total_cands <= (size_t)INT_MAX);
                        const size_t min_raw_host = mode_b_gpu_filter_min_raw();
                        const bool can_try_legacy_host_filter =
                            (nlr_spec_modeb_omp_work_per_active_v<Spec> >= 64 && Spec::search_mode == MODE_B_SEARCH_SYMMETRIC) &&
                            gizmo_particle_storage_is_device_resident() &&
                            (total_cands >= min_raw_host) && (total_cands <= (size_t)INT_MAX);
                        if(can_try_fused_here || can_try_legacy_host_filter) {
                            std::vector<int> &raw_off = ws.raw_off;
                            std::vector<int> &raw = ws.raw;
                            raw_off.resize((size_t)n_miss + 1u);
                            raw_off[0] = 0;
                            for(int mi = 0; mi < n_miss; mi++) {
                                raw_off[(size_t)mi + 1u] = raw_off[(size_t)mi] + std::max(0, flat_self_refs[mi].len);
                            }
                            const size_t total_raw_self = (size_t)raw_off[(size_t)n_miss];
                            raw.resize(total_raw_self);
                            std::vector<ModeBDeviceQuery> &q = ws.q_dev;
                            q.resize((size_t)n_miss);
                            const bool pack_omp = (n_miss >= 2) &&
                                gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)total_raw_self);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(pack_omp)
#endif
                            for(int mi = 0; mi < n_miss; mi++) {
                                q[(size_t)mi].pos[0] = queries[(size_t)mi * 4u + 0];
                                q[(size_t)mi].pos[1] = queries[(size_t)mi * 4u + 1];
                                q[(size_t)mi].pos[2] = queries[(size_t)mi * 4u + 2];
                                q[(size_t)mi].h_search = queries[(size_t)mi * 4u + 3];
                                const SelfCandRef &ref = flat_self_refs[mi];
                                if(ref.len > 0) {
                                    const int *ptr = flat_self_cands[(size_t)ref.tid].data() + ref.off;
                                    memcpy(raw.data() + raw_off[(size_t)mi], ptr, (size_t)ref.len * sizeof(int));
                                }
                            }
                            const bool want_self_cache_out = (use_cache && populate_cache);
                            bool fused_ran = false;
                            if(can_try_fused_here) {
                                std::vector<ActiveData> actives_miss;
                                std::vector<AccumData>  accums_miss;
                                const ActiveData *fused_actives_ptr = actives;
                                AccumData        *fused_accums_ptr  = accums_out;
                                bool prep_ok = true;
                                if(n_miss < N) {
                                    try {
                                        actives_miss.resize((size_t)n_miss);
                                        accums_miss.resize((size_t)n_miss);
                                        for(int mi = 0; mi < n_miss; mi++) {
                                            actives_miss[(size_t)mi] = actives[miss_to_aa[mi]];
                                        }
                                        if(use_cache) {
                                            const size_t n_hit = (size_t)(N - n_miss);
                                            fused_hit_aa.clear();
                                            fused_hit_actives.clear();
                                            fused_hit_aa.reserve(n_hit);
                                            fused_hit_actives.reserve(n_hit);
                                            for(int aa = 0; aa < N; aa++) {
                                                if(aa_miss_idx[aa] < 0) {
                                                    fused_hit_aa.push_back(aa);
                                                    fused_hit_actives.push_back(actives[aa]);
                                                }
                                            }
                                            fused_hit_accums.resize(fused_hit_aa.size());
                                        }
                                        fused_actives_ptr = actives_miss.data();
                                        fused_accums_ptr  = accums_miss.data();
                                    } catch(...) {
                                        fused_hit_aa.clear();
                                        fused_hit_actives.clear();
                                        fused_hit_accums.clear();
                                        prep_ok = false;
                                    }
                                }
                                using IterScratch = typename nlr_spec_iter_scratch_or_dummy<Spec>::type;
                                std::vector<int>           le_pidx;
                                std::vector<int>           le_cslot;
                                std::vector<unsigned char> le_interior;
                                std::vector<double>        le_cached_r;
                                std::vector<double>        le_cached_pos;
                                std::vector<double>        le_radii;
                                std::vector<IterScratch>   le_scratch;
                                std::vector<int>           le_next_iter;
                                ModeBFusedLocalEpochKernelIO<Spec> le_io;
                                ModeBFusedLocalEpochKernelIO<Spec> *le_io_ptr = nullptr;
                                if constexpr (nlr_spec_modeb_fused_local_epoch_eligible_v<Spec>) {
                                    if(prep_ok && local_epoch_state != nullptr && use_cache &&
                                       subgroup_slots != nullptr && args.active_list != nullptr &&
                                       args.active_call_slot != nullptr &&
                                       local_epoch_state->slot_radii != nullptr &&
                                       local_epoch_state->slot_scratch != nullptr) {
                                        const bool le_check_pos = iter_cache->check_pos;
                                        try {
                                            le_pidx.resize((size_t)n_miss);
                                            le_cslot.resize((size_t)n_miss);
                                            le_interior.resize((size_t)n_miss);
                                            le_cached_r.resize((size_t)n_miss);
                                            if(le_check_pos) {le_cached_pos.resize((size_t)n_miss * 3u);}
                                            le_radii.resize((size_t)n_miss);
                                            le_scratch.resize((size_t)n_miss);
                                            le_next_iter.assign((size_t)n_miss, -1);
                                            le_done_miss.assign((size_t)n_miss, (unsigned char)0u);
                                            if((int)local_epoch_state->done.size() < local_epoch_state->num_slots) {
                                                local_epoch_state->done.assign((size_t)local_epoch_state->num_slots, (unsigned char)0u);
                                                local_epoch_state->next_iter.assign((size_t)local_epoch_state->num_slots, -1);
                                            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_miss))
#endif
                                            for(int mi = 0; mi < n_miss; mi++) {
                                                const int aa = use_cache ? miss_to_aa[mi] : mi;
                                                const int slot = subgroup_slots[aa];
                                                le_pidx[(size_t)mi]     = args.active_list[aa];
                                                le_cslot[(size_t)mi]    = args.active_call_slot[aa];
                                                le_interior[(size_t)mi] = (csr_rec_off[mi + 1] == csr_rec_off[mi]) ? (unsigned char)1u : (unsigned char)0u;
                                                le_cached_r[(size_t)mi] = use_envelope ? miss_walk_radii[mi] : (double)actives[aa].h_search;
                                                if(le_check_pos) {
                                                    le_cached_pos[(size_t)mi * 3u + 0u] = (double)actives[aa].pos[0];
                                                    le_cached_pos[(size_t)mi * 3u + 1u] = (double)actives[aa].pos[1];
                                                    le_cached_pos[(size_t)mi * 3u + 2u] = (double)actives[aa].pos[2];
                                                }
                                                le_radii[(size_t)mi]   = local_epoch_state->slot_radii[slot];
                                                le_scratch[(size_t)mi] = local_epoch_state->slot_scratch[slot];
                                            }
                                            le_io.particle_idx  = le_pidx.data();
                                            le_io.call_slot     = le_cslot.data();
                                            le_io.is_interior   = le_interior.data();
                                            le_io.cached_radius = le_cached_r.data();
                                            le_io.cached_pos    = le_check_pos ? le_cached_pos.data() : nullptr;
                                            le_io.radii         = le_radii.data();
                                            le_io.scratch       = le_scratch.data();
                                            le_io.next_iter     = le_next_iter.data();
                                            le_io.done          = le_done_miss.data();
                                            le_io.iter_index    = local_epoch_state->iter_index;
                                            le_io.this_task     = local_epoch_state->this_task;
                                            le_io.ti_current    = local_epoch_state->ti_current;
                                            le_io.envelope_mode = use_envelope;
                                            le_io.check_pos     = le_check_pos;
                                            le_io_ptr           = &le_io;
                                        } catch(...) {
                                            le_done_miss.clear();
                                            le_io_ptr = nullptr;
                                        }
                                    }
                                }
                                if(prep_ok &&
                                   evaluate_pairs_mode_b_device_fused<Spec>(
                                       ctx, fused_actives_ptr, n_miss, q.data(), raw_off.data(), raw.data(), raw.size(),
                                       neighbor_type_mask, rpol, jscale, fused_accums_ptr, cs, min_raw_fused,
                                       want_self_cache_out ? &ws.filtered_off : nullptr,
                                       want_self_cache_out ? &ws.filtered : nullptr,
                                       le_io_ptr)) {
                                    fused_ran = true;
                                    gpu_filtered_self = true;
                                    gpu_fused_self_eval_done = true;
                                    if(n_miss < N) {
                                        for(int mi = 0; mi < n_miss; mi++) {
                                            accums_out[miss_to_aa[mi]] = accums_miss[(size_t)mi];
                                        }
                                    }
                                    if constexpr (nlr_spec_modeb_fused_local_epoch_eligible_v<Spec>) {
                                        if(le_io_ptr != nullptr) {
                                            bool any_le = false;
                                            for(int mi = 0; mi < n_miss; mi++) {
                                                if(!le_done_miss[(size_t)mi]) {continue;}
                                                const int aa = use_cache ? miss_to_aa[mi] : mi;
                                                const int slot = subgroup_slots[aa];
                                                local_epoch_state->done[(size_t)slot]      = (unsigned char)1u;
                                                local_epoch_state->next_iter[(size_t)slot] = le_next_iter[(size_t)mi];
                                                local_epoch_state->slot_radii[slot]        = le_radii[(size_t)mi];
                                                local_epoch_state->slot_scratch[slot]      = le_scratch[(size_t)mi];
                                                any_le = true;
                                            }
                                            if(any_le) {local_epoch_state->any_done = true;}
                                            if(le_io.stop_code > local_epoch_state->stop_code) {
                                                local_epoch_state->stop_code     = le_io.stop_code;
                                                local_epoch_state->stop_particle = le_io.stop_particle;
                                            }
                                        }
                                    }
                                    if(want_self_cache_out && ws.filtered_off.size() == (size_t)n_miss + 1u) {
                                        if(flat_self_cands.empty()) {flat_self_cands.resize(1);}
                                        for(size_t t = 1; t < flat_self_cands.size(); t++) {flat_self_cands[t].clear();}
                                        flat_self_cands[0].swap(ws.filtered);
                                        for(int mi = 0; mi < n_miss; mi++) {
                                            const int off0 = ws.filtered_off[(size_t)mi];
                                            const int len0 = ws.filtered_off[(size_t)mi + 1] - off0;
                                            flat_self_refs[mi] = SelfCandRef{0, (size_t)off0, len0};
                                        }
                                        gpu_fused_have_filtered_for_cache = true;
                                    }
                                } else {
                                    le_done_miss.clear();
                                }
                            }
                            if(!fused_ran && can_try_legacy_host_filter) {
                                std::vector<int> &filtered_off = ws.filtered_off;
                                std::vector<int> &filtered = ws.filtered;
                                filtered_off.clear();
                                filtered.clear();
                                if(mode_b_gpu_filter_drift_filter(q.data(), n_miss, raw_off.data(), raw.data(),
                                                                  raw.size(), neighbor_type_mask, Spec::search_mode,
                                                                  rpol, jscale, filtered_off, filtered)) {
                                    if(flat_self_cands.empty()) {flat_self_cands.resize(1);}
                                    for(size_t t = 1; t < flat_self_cands.size(); t++) {flat_self_cands[t].clear();}
                                    flat_self_cands[0].swap(filtered);
                                    for(int mi = 0; mi < n_miss; mi++) {
                                        const int off0 = filtered_off[(size_t)mi];
                                        const int len0 = filtered_off[(size_t)mi + 1] - off0;
                                        flat_self_refs[mi] = SelfCandRef{0, (size_t)off0, len0};
                                    }
                                    gpu_filtered_self = true;
                                }
                            }
                        }
                    }
                    if(gpu_filtered_self) {
                        /* Already filtered & drifted in HBM3e; flat_self_cands[0] holds exact accepted lists. */
                    } else if(mode_b_drift_distinct_candidates(flat_self_cands) == 0) {
                        const int nthr = std::max(1, gizmo_host_thread_count());
                        const int chunk = (n_miss < 4 * nthr) ? 1 : gizmo_omp_particle_chunk((long long)n_miss);
                        const bool filter_omp = (n_miss >= 2) &&
                            (gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, (long long)n_miss) ||
                             gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)total_cands));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, chunk) if(filter_omp)
#endif
                        for(int mi = 0; mi < n_miss; mi++) {
                            SelfCandRef &ref = flat_self_refs[mi];
                            if(ref.len <= 0) continue;
                            int *ptr = flat_self_cands[(size_t)ref.tid].data() + ref.off;
                            ref.len = (int)mode_b_filter_candidates_post_drift_slice(
                                &queries[(size_t)mi * 4u], queries[(size_t)mi * 4u + 3],
                                neighbor_type_mask, Spec::search_mode, rpol, jscale, ptr, (size_t)ref.len);
                        }
                    } else {
                        /* OOM fallback: drift + filter per miss serially. */
                        std::vector<int> tmp;
                        for(int mi = 0; mi < n_miss; mi++) {
                            SelfCandRef &ref = flat_self_refs[mi];
                            if(ref.len <= 0) continue;
                            int *ptr = flat_self_cands[(size_t)ref.tid].data() + ref.off;
                            tmp.assign(ptr, ptr + ref.len);
                            mode_b_drift_and_filter_candidates(
                                &queries[(size_t)mi * 4u], queries[(size_t)mi * 4u + 3],
                                neighbor_type_mask, Spec::search_mode, rpol, jscale, tmp);
                            if(!tmp.empty()) memcpy(ptr, tmp.data(), tmp.size() * sizeof(int));
                            ref.len = (int)tmp.size();
                        }
                    }
                }
            } else {
                drift_and_filter_candidates<Spec>(cand_self_tree, neighbor_type_mask, [&](int mi, double *pos, double &h_q) {
                    const int aa = use_cache ? miss_to_aa[mi] : mi;
                    const int i = args.active_list[aa];
                    pos[0] = (double)args.P[i].Pos[0]; pos[1] = (double)args.P[i].Pos[1]; pos[2] = (double)args.P[i].Pos[2];
                    h_q = use_envelope ? miss_walk_radii[mi] : radii[aa];
                });
            }
            if(progress_xch) {progress_xch->progress();}
        }

        if(use_cache && populate_cache && (!gpu_fused_self_eval_done || gpu_fused_have_filtered_for_cache) && n_miss > 0) {
            size_t add_cands = 0, add_recs = 0, add_nodes = 0;
            size_t budget_rem = (iter_cache->used_bytes < NlrModeBFixedIterCache::kMaxBytes)
                ? (NlrModeBFixedIterCache::kMaxBytes - iter_cache->used_bytes) : 0;
            int n_store = 0;
            std::vector<uint8_t> store_flag(n_miss, 0);
            for(int mi = 0; mi < n_miss; mi++) {
                /* Slots advanced on GPU inside the fused local-epoch epilogue either converged,
                 * exhausted max_iters, or already missed cached_radius — they can never hit
                 * this iter_cache entry again, so skip copying their lists into host RAM. */
                if(mi < (int)le_done_miss.size() && le_done_miss[(size_t)mi]) continue;
                const int aa = miss_to_aa[mi];
                const int slot = subgroup_slots[aa];
                if(slot < 0 || slot >= iter_cache->num_slots) continue;
                if(!use_envelope && iter_cache->slot_cached[(size_t)slot] != ModeBRowStorage::Missing) continue;
                const size_t nc = use_flat_self_cands ? (size_t)flat_self_refs[mi].len : cand_self_tree[mi].size();
                const size_t nr = (nt > 1) ? (size_t)(csr_rec_off[mi + 1] - csr_rec_off[mi]) : 0;
                size_t nn = 0;
                if(nt > 1) {
                    for(int r = csr_rec_off[mi]; r < csr_rec_off[mi + 1]; r++) {nn += (size_t)csr_recs[r].n_nodes;}
                }
                const size_t need = nc * sizeof(int) + nr * sizeof(NlrFusedExportRec) + nn * sizeof(int);
                if(need <= budget_rem) {
                    budget_rem -= need;
                    add_cands += nc; add_recs += nr; add_nodes += nn;
                    store_flag[mi] = 1;
                    n_store++;
                }
            }
            if(n_store > 0) {
                const size_t req_cands = iter_cache->cand_data.size() + add_cands;
                const size_t req_recs  = iter_cache->csr_recs.size() + add_recs;
                const size_t req_nodes = iter_cache->csr_nodes.size() + add_nodes;
                const bool was_empty = iter_cache->cand_data.empty() && iter_cache->csr_recs.empty() && iter_cache->csr_nodes.empty();
                if(was_empty) {
                    const size_t peak_data =
                        ((iter_cache->cand_data.capacity() > req_cands) ? iter_cache->cand_data.capacity() : req_cands) * sizeof(int) +
                        ((iter_cache->csr_recs.capacity()  > req_recs)  ? iter_cache->csr_recs.capacity()  : req_recs)  * sizeof(NlrFusedExportRec) +
                        ((iter_cache->csr_nodes.capacity() > req_nodes) ? iter_cache->csr_nodes.capacity() : req_nodes) * sizeof(int);
                    if(iter_cache->fixed_cap_bytes + peak_data > NlrModeBFixedIterCache::kMaxBytes) {
                        std::vector<int>().swap(iter_cache->cand_data);
                        std::vector<NlrFusedExportRec>().swap(iter_cache->csr_recs);
                        std::vector<int>().swap(iter_cache->csr_nodes);
                    }
                }
                iter_cache->cand_data.reserve(req_cands);
                iter_cache->csr_recs.reserve(req_recs);
                iter_cache->csr_nodes.reserve(req_nodes);
                if(iter_cache->total_capacity_bytes() > NlrModeBFixedIterCache::kMaxBytes) {
                    if(was_empty) {
                        std::vector<int>().swap(iter_cache->cand_data);
                        std::vector<NlrFusedExportRec>().swap(iter_cache->csr_recs);
                        std::vector<int>().swap(iter_cache->csr_nodes);
                    } else {
                        std::vector<int>(iter_cache->cand_data).swap(iter_cache->cand_data);
                        std::vector<NlrFusedExportRec>(iter_cache->csr_recs).swap(iter_cache->csr_recs);
                        std::vector<int>(iter_cache->csr_nodes).swap(iter_cache->csr_nodes);
                    }
                    iter_cache->used_bytes = iter_cache->total_capacity_bytes();
                    n_store = 0;
                }
            }
            if(n_store > 0) {
                for(int mi = 0; mi < n_miss; mi++) {
                    if(!store_flag[mi]) continue;
                    const int aa = miss_to_aa[mi];
                    const int slot = subgroup_slots[aa];
                    const double h_stored = use_envelope
                        ? miss_walk_radii[mi]
                        : ((nt > 1) ? (double)actives[aa].h_search : radii[aa]);
                    const int *c_ptr = use_flat_self_cands
                        ? (flat_self_refs[mi].len > 0 ? (flat_self_cands[(size_t)flat_self_refs[mi].tid].data() + flat_self_refs[mi].off) : nullptr)
                        : cand_self_tree[mi].data();
                    const int c_len = use_flat_self_cands ? flat_self_refs[mi].len : (int)cand_self_tree[mi].size();
                    iter_cache->cand_off[(size_t)slot] = iter_cache->cand_data.size();
                    iter_cache->cand_cnt[(size_t)slot] = c_len;
                    if(c_len > 0) {iter_cache->cand_data.insert(iter_cache->cand_data.end(), c_ptr, c_ptr + c_len);}
                    if(nt > 1) {
                        const int r0 = csr_rec_off[mi], r1 = csr_rec_off[mi + 1];
                        iter_cache->rec_off[(size_t)slot] = (int)iter_cache->csr_recs.size();
                        iter_cache->rec_cnt[(size_t)slot] = r1 - r0;
                        for(int r = r0; r < r1; r++) {
                            NlrFusedExportRec rec = csr_recs[r];
                            const int src_off = rec.node_off;
                            rec.node_off = (int)iter_cache->csr_nodes.size();
                            iter_cache->csr_recs.push_back(rec);
                            iter_cache->csr_nodes.insert(iter_cache->csr_nodes.end(),
                                                         csr_nodes.begin() + src_off,
                                                         csr_nodes.begin() + src_off + rec.n_nodes);
                        }
                    } else {
                        iter_cache->rec_off[(size_t)slot] = 0;
                        iter_cache->rec_cnt[(size_t)slot] = 0;
                    }
                    iter_cache->cached_radius[(size_t)slot] = h_stored;
                    if(iter_cache->check_pos) {
                        if(nt > 1) {
                            iter_cache->cached_pos_x[(size_t)slot] = (double)actives[aa].pos[0];
                            iter_cache->cached_pos_y[(size_t)slot] = (double)actives[aa].pos[1];
                            iter_cache->cached_pos_z[(size_t)slot] = (double)actives[aa].pos[2];
                        } else {
                            const int i = args.active_list[aa];
                            iter_cache->cached_pos_x[(size_t)slot] = (double)args.P[i].Pos[0];
                            iter_cache->cached_pos_y[(size_t)slot] = (double)args.P[i].Pos[1];
                            iter_cache->cached_pos_z[(size_t)slot] = (double)args.P[i].Pos[2];
                        }
                    }
                    if(iter_cache->slot_cached[(size_t)slot] == ModeBRowStorage::Missing) { ++iter_cache->n_cached_slots; }
                    iter_cache->slot_cached[(size_t)slot]   = ModeBRowStorage::HostRows;
                    aa_miss_idx[aa] = -1;
                }
                const size_t logical_bytes = iter_cache->fixed_cap_bytes +
                    iter_cache->cand_data.size() * sizeof(int) +
                    iter_cache->csr_recs.size() * sizeof(NlrFusedExportRec) +
                    iter_cache->csr_nodes.size() * sizeof(int);
                const size_t cap_bytes = iter_cache->total_capacity_bytes();
                iter_cache->used_bytes = (cap_bytes > logical_bytes) ? cap_bytes : logical_bytes;
            }
            if(progress_xch) {progress_xch->progress();}
        }

        if(N > 0 && !gpu_fused_self_eval_done) {
            evaluate_pairs_post_drift_with_getter<Spec>(
                ctx, actives, N,
                [&](int aa) -> std::pair<const int *, int> {
                    if(use_cache && aa_miss_idx[aa] < 0) {
                        const int slot = subgroup_slots[aa];
                        const int cnt = iter_cache->cand_cnt[(size_t)slot];
                        return {cnt > 0 ? &iter_cache->cand_data[iter_cache->cand_off[(size_t)slot]] : nullptr, cnt};
                    }
                    const int mi = use_cache ? aa_miss_idx[aa] : aa;
                    if(use_flat_self_cands) {
                        const SelfCandRef &ref = flat_self_refs[mi];
                        return {ref.len > 0 ? (flat_self_cands[(size_t)ref.tid].data() + ref.off) : nullptr, ref.len};
                    }
                    const auto& v = cand_self_tree[mi];
                    return {v.data(), (int)v.size()};
                },
                accums_out, cs, EvalOMPPolicy::AllowProduction, retain);
            if(progress_xch) {progress_xch->progress();}
        } else if(N > 0 && gpu_fused_self_eval_done) {
            const int nh = (int)fused_hit_aa.size();
            if(nh > 0 && use_cache) {
                evaluate_pairs_post_drift_with_getter<Spec>(
                    ctx, fused_hit_actives.data(), nh,
                    [&](int hi) -> std::pair<const int *, int> {
                        const int slot = subgroup_slots[fused_hit_aa[(size_t)hi]];
                        const int cnt = iter_cache->cand_cnt[(size_t)slot];
                        return {cnt > 0 ? &iter_cache->cand_data[iter_cache->cand_off[(size_t)slot]] : nullptr, cnt};
                    },
                    fused_hit_accums.data(), cs, EvalOMPPolicy::AllowProduction, retain);
                for(int hi = 0; hi < nh; hi++) {
                    accums_out[fused_hit_aa[(size_t)hi]] = fused_hit_accums[(size_t)hi];
                }
            }
            if(progress_xch) {progress_xch->progress();}
        }
    };

    bool self_eval_done = false;
    if(!defer_self_eval) {
        run_self_drift_cache_eval(nullptr);
        self_eval_done = true;
    }

    constexpr size_t kReplyBytes = sizeof(ReplyEnvelope);
    const long long kEnvPairBytes = (long long)sizeof(Envelope) + (long long)kReplyBytes;
    long long bunch = (long long) comm_chunk_bytes() /
                      (kEnvPairBytes > 0 ? kEnvPairBytes : 1);
    if(bunch < 1) bunch = 1;

    long long diag_export_qr = 0, diag_node_appends = 0;
    int cursor = 0;
    int any_more_rounds = 0;

    do {
        any_more_rounds = 0;
        long long round_env_count = 0;
        std::vector<std::vector<Envelope>> queries_per_peer(nt);

        if(N > 0 && nt > 1) {
            int aa = cursor;
            std::vector<int> &pruned_nodes = ws.pruned_nodes;
            pruned_nodes.clear();
            for(; aa < N; aa++) {
                const bool from_cache = (use_cache && aa_miss_idx[aa] < 0);
                const NlrFusedExportRec *recs_base = nullptr;
                const int *nodes_base = nullptr;
                int r0 = 0, r1 = 0;
                double export_built_h = (double)actives[aa].h_search;
                if(from_cache) {
                    const int slot = subgroup_slots[aa];
                    recs_base  = iter_cache->csr_recs.data();
                    nodes_base = iter_cache->csr_nodes.data();
                    r0 = iter_cache->rec_off[(size_t)slot];
                    r1 = r0 + iter_cache->rec_cnt[(size_t)slot];
                    export_built_h = iter_cache->cached_radius[(size_t)slot];
                } else {
                    const int mi = use_cache ? aa_miss_idx[aa] : aa;
                    recs_base  = csr_recs.data();
                    nodes_base = csr_nodes.data();
                    r0 = csr_rec_off[mi];
                    r1 = csr_rec_off[mi + 1];
                    if(use_envelope) {export_built_h = miss_walk_radii[mi];}
                }
                const double h_q = (double)actives[aa].h_search;
                const bool prune_env_nodes = (use_envelope && export_built_h > h_q);
                double pos_aa[3] = {0.0, 0.0, 0.0};
                if(prune_env_nodes) {
                    pos_aa[0] = (double)actives[aa].pos[0];
                    pos_aa[1] = (double)actives[aa].pos[1];
                    pos_aa[2] = (double)actives[aa].pos[2];
                }
                long long add = 0;
                for(int r = r0; r < r1; r++)
                    add += (recs_base[r].n_nodes + NODELISTLENGTH - 1) / NODELISTLENGTH;
                if(round_env_count > 0 && round_env_count + add > bunch) break;
                if(round_env_count == 0 && add > bunch) {
                    nlr_warn_once_rank0("modeb_oversize_active",
                        "[mode_b B2a caller=%s] single active's export set (%lld envelopes, "
                        "~%lld bytes) exceeds CommChunkSize bunch (%lld envelopes); shipping a solo "
                        "oversized round — cap ineffective for this call (raise CommChunkSize).",
                        Spec::loop_name, add, add * kEnvPairBytes, bunch);
                }
                long long actual_add = 0;
                for(int rr = r0; rr < r1; rr++) {
                    const NlrFusedExportRec& rec = recs_base[rr];
                    const int p = rec.peer;
                    const int* nd = &nodes_base[rec.node_off];
                    int nn = rec.n_nodes;
                    if(prune_env_nodes) {
                        pruned_nodes.clear();
                        for(int k = 0; k < nn; k++) {
                            if(mode_b_oneway_node_overlaps_query(pos_aa, h_q, nd[k])) {
                                pruned_nodes.push_back(nd[k]);
                            }
                        }
                        nn = (int)pruned_nodes.size();
                        if(nn == 0) continue;
                        nd = pruned_nodes.data();
                    }
                    diag_export_qr++; diag_node_appends += nn;
                    const int n_chunks = (nn + NODELISTLENGTH - 1) / NODELISTLENGTH;
                    constexpr bool kSymPeerCacheSpec =
                        nlr_spec_modeb_sym_step_cache_producer_v<Spec> ||
                        nlr_spec_modeb_sym_step_cache_consumer_v<Spec>;
                    constexpr bool kFixedIterPeerCacheSpec = nlr_spec_modeb_fixed_iter_peer_cache_v<Spec>;
                    const bool sym_key_ok = kSymPeerCacheSpec &&
                        !prune_env_nodes &&
                        args.active_list != nullptr &&
                        args.active_list[aa] >= 0 &&
                        (n_chunks == 1 || ((from_cache || populate_cache) && n_chunks <= 4096));
                    const bool fixed_iter_key_ok = kFixedIterPeerCacheSpec &&
                        use_cache && subgroup_slots != nullptr && subgroup_slots[aa] >= 0 &&
                        !prune_env_nodes &&
                        (n_chunks == 1 || ((from_cache || populate_cache) && n_chunks <= 4096));
                    int chunk_idx = 0;
                    for(int c = 0; c < nn; c += NODELISTLENGTH, chunk_idx++) {
                        int64_t env_cache_slot = -1;
                        if(use_envelope && subgroup_slots != nullptr) {
                            /* Iterative envelope pruning can shift nodes across chunk boundaries,
                             * so restrict envelope peer-cache keying to single-chunk exports. */
                            if(subgroup_slots[aa] >= 0 && n_chunks == 1) {
                                env_cache_slot = (int64_t)subgroup_slots[aa] << 12;
                            }
                        } else if(sym_key_ok && chunk_idx >= 0 && chunk_idx < 4096) {
                            env_cache_slot = ((int64_t)args.active_list[aa] << 12) | (int64_t)chunk_idx;
                        } else if(fixed_iter_key_ok && chunk_idx >= 0 && chunk_idx < 4096) {
                            env_cache_slot = ((int64_t)subgroup_slots[aa] << 12) | (int64_t)chunk_idx;
                        }
                        Envelope env;
                        env.origin_slot = aa;
                        env.origin_rank = rank;
                        int cnt = 0;
                        for(; cnt < NODELISTLENGTH && (c + cnt) < nn; cnt++) {
                            env.NodeList[cnt] = nd[c + cnt];
                        }
                        env.n_nodes = cnt;
                        env.cache_slot = env_cache_slot;
                        for(int t = cnt; t < NODELISTLENGTH; t++) env.NodeList[t] = -1;
                        env.active = actives[aa];
                        queries_per_peer[p].push_back(env);
                        actual_add++;
                    }
                }
                round_env_count += actual_add;
            }
            cursor = aa;
        } else {
            cursor = N;
        }

        xch.begin(queries_per_peer, cursor < N, &any_more_rounds);
        if(!xch.has_payload()) {
            if(defer_self_eval && !self_eval_done) {
                run_self_drift_cache_eval(nullptr);
                self_eval_done = true;
            }
            continue;
        }
        const size_t group_budget_bytes = comm_chunk_bytes();

        std::vector<int> &group_peers = ws.group_peers;
        group_peers.clear();
        std::vector<std::vector<Envelope>> group_queries;
        while(true) {
            bool have_group;
            {
                have_group = xch.next_group(group_budget_bytes, group_peers, group_queries);
            }
            if(!have_group) break;

            std::vector<ActiveData> peer_actives;
            using Provenance = ModeBRemoteWorkspace::Provenance;
            std::vector<Provenance> &peer_provenance = ws.peer_provenance;
            std::vector<int> &peer_nodelist_flat = ws.peer_nodelist_flat;
            std::vector<int> &peer_nnodes = ws.peer_nnodes;
            std::vector<NlrModeBPeerIterCache::Key> &peer_cache_keys = ws.peer_cache_keys;
            peer_provenance.clear();
            peer_nodelist_flat.clear();
            peer_nnodes.clear();
            peer_cache_keys.clear();
            size_t total_recv = 0;
            for(size_t gi = 0; gi < group_peers.size(); gi++) {
                total_recv += group_queries[gi].size();
            }
            peer_actives.reserve(total_recv);
            peer_provenance.reserve(total_recv);
            peer_nodelist_flat.reserve(total_recv * NODELISTLENGTH);
            peer_nnodes.reserve(total_recv);
            constexpr bool kSymPeerCache =
                nlr_spec_modeb_sym_step_cache_producer_v<Spec> ||
                nlr_spec_modeb_sym_step_cache_consumer_v<Spec>;
            constexpr bool kFixedIterPeerCache = nlr_spec_modeb_fixed_iter_peer_cache_v<Spec>;
            const bool use_peer_cache = (peer_cache != nullptr) &&
                                        (nlr_spec_modeb_envelope_iter_cache_v<Spec> || kSymPeerCache || kFixedIterPeerCache);
            if(use_peer_cache) {peer_cache_keys.reserve(total_recv);}
            for(size_t gi = 0; gi < group_peers.size(); gi++) {
                const int p = group_peers[gi];
                for(int qi = 0; qi < (int)group_queries[gi].size(); qi++) {
                    const Envelope& env = group_queries[gi][qi];
                    if(env.origin_rank != p) {
                        fprintf(stderr, "[neighbor_loop_runner ABORT rank=%d caller=%s] "
                                "envelope origin_rank=%d but received from peer=%d "
                                "(qi=%d). Transport corruption?\n",
                                rank, Spec::loop_name, env.origin_rank, p, qi);
                        fflush(stderr);
                        endrun(81220);
                    }
                    peer_actives.push_back(env.active);
                    peer_provenance.push_back({(int)gi, p, qi, env.origin_slot, p});
                    peer_nnodes.push_back(env.n_nodes);
                    for(int t = 0; t < NODELISTLENGTH; t++) peer_nodelist_flat.push_back(env.NodeList[t]);
                    if(use_peer_cache) {
                        peer_cache_keys.push_back(env.cache_slot >= 0
                            ? NlrModeBPeerIterCache::make_key(p, env.cache_slot)
                            : NlrModeBPeerIterCache::empty_key());
                    }
                }
            }

            const int K = (int)peer_actives.size();
            std::vector<AccumData> peer_replies(K);
            /* Allocate the original wire reply slots BEFORE any native drift.
             * No allocation refusal may strand the final peer after submission. */
            std::vector<std::vector<XReply>> replies_for_group(group_peers.size());
            for(size_t gi = 0; gi < group_peers.size(); gi++) {
                replies_for_group[gi].assign(group_queries[gi].size(), XReply{});
            }
            bool native_peer_done = false;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
            if constexpr (nlr_spec_modeb_fused_filter_eval_eligible_v<Spec> && nlr_local_epochs<Spec>::value) {
                if(use_peer_cache && peer_cache->native_owner && ctx.P == P &&
                   xch.prepare_native_reply_group(group_peers.size()) &&
                   nlr_spec_mode_b_device_eval_allowed<Spec>(ctx)) {
                    ModeBPeerNativePrepared<Spec> transaction(ws.peer_native_rows,
                        ws.peer_native_staged_ids, ws.peer_native_drift_ids);
                    if(mode_b_native_prepare_peer<Spec>(*peer_cache, peer_actives,
                           peer_nodelist_flat, peer_nnodes, peer_cache_keys, neighbor_type_mask,
                           peer_cache_populate, kSymPeerCache || kFixedIterPeerCache, transaction)) {
                        auto peer_role = transaction.role();
                        ModeBNativeBatchRole<Spec> no_self;
                        const bool join_self = defer_self_eval && !self_eval_done && self_native_ready &&
                            !xch.has_more_incoming_groups() &&
                            peer_cache->native_owner == iter_cache->native_owner;
                        auto &self_role = join_self ? self_native_role : no_self;
                        native_peer_done = mode_b_native_evaluate_roles<Spec>(*peer_cache->native_owner,
                            peer_role, self_role, ctx, cs, neighbor_type_mask,
                            nlr_spec_modeb_sym_step_cache_policy_v<Spec>, jscale,
                            peer_replies.data(), join_self ? accums_out : nullptr, [&]() {xch.progress();});
                        if(native_peer_done) {
                            transaction.commit();
                            if(join_self) {
                                self_native_transaction.commit();
                                publish_native_local_epoch();
                                self_native_ready = false;
                                self_eval_done = true;
                            }
                        }
                    }
                    /* Must precede the legacy answer, which may append to this
                     * same cache. A late suffix rollback would erase its rows. */
                    if(!native_peer_done) {transaction.rollback();}
                }
            }
#endif
            if(!native_peer_done) {NlrPeerAnswerHostWalk<Spec>::answer(ctx, cs, peer_actives,
                                                peer_nodelist_flat, peer_nnodes,
                                                neighbor_type_mask,
                                                peer_replies,
                                                use_peer_cache ? peer_cache : nullptr,
                                                use_peer_cache ? &peer_cache_keys : nullptr,
                                                peer_cache_populate,
                                                kSymPeerCache || kFixedIterPeerCache, retain);}
            {
                for(int k = 0; k < K; k++) {
                    const Provenance& pv = peer_provenance[k];
                    XReply& re = replies_for_group[pv.source_gidx][pv.source_qi];
                    re.origin_slot = pv.origin_slot;
                    re.origin_rank = pv.origin_rank;
                    re.accum = peer_replies[k];
                }
                xch.send_group_replies(group_peers, std::move(replies_for_group));
                xch.progress();
            }
        }   /* end whole-peer group loop */

        if(defer_self_eval && !self_eval_done) {
            run_self_drift_cache_eval(&xch);
            self_eval_done = true;
        }

        {
            auto recv_replies = [&]{
                return xch.finish();
            }();
            for (int p = 0; p < nt; p++) {
                if (p == rank) continue;
                const int q_to_p = xch.sent_counts[p];
                for (int qi = 0; qi < q_to_p; qi++) {
                    const XReply& re = recv_replies[p][qi];
                    if(re.origin_rank != rank) {
                        fprintf(stderr, "[neighbor_loop_runner ABORT rank=%d caller=%s] "
                                "reply envelope origin_rank=%d != ThisTask=%d from "
                                "peer=%d qi=%d. Transport/peer-side corruption?\n",
                                rank, Spec::loop_name, re.origin_rank, rank, p, qi);
                        fflush(stderr);
                        endrun(81223); continue;
                    }
                    const int slot = re.origin_slot;
                    if(slot < 0 || slot >= N) {
                        fprintf(stderr, "[neighbor_loop_runner ABORT rank=%d caller=%s] "
                                "reply envelope slot %d out of range [0,%d) from peer %d.\n",
                                rank, Spec::loop_name, slot, N, p);
                        fflush(stderr);
                        endrun(81224); continue;
                    }
                    Spec::merge_accum(accums_out[slot], re.accum);
                }
            }
        }
    } while(any_more_rounds);
}

/* ============================================================================
 * run_mode_b_remote_impl<Spec> — non-iterative thin wrapper.
 * ========================================================================== */
template <typename Spec>
static void run_mode_b_remote_impl(const neighbor_loop_args& args, const double *radii)
{
    using AccumData    = typename Spec::AccumData;
    using DeviceCtx    = typename Spec::DeviceContext;

    const int N = args.num_active;

    typename Spec::CallScalars cs = Spec::populate_call_scalars(args);

    DeviceCtx ctx;
    ctx.P         = args.P;
    ctx.CellP     = args.CellP;
    ctx.P_write   = args.P;
    ctx.num_total = args.num_total;
    ctx.host_only = 1;
    static_assert(std::is_base_of<NeighborLoopDeviceContextBase, DeviceCtx>::value,
                  "Spec::DeviceContext must publicly derive from NeighborLoopDeviceContextBase");
    static_assert(std::is_trivially_copyable<DeviceCtx>::value,
                  "Spec::DeviceContext must be trivially copyable; "
                  "captured by value into Kokkos device lambdas");
    if constexpr (nlr_spec_has_extended_device_context_v<Spec>) {
        Spec::populate_device_context(args, ctx);
    }
    NlrDeviceContextCleanupGuard<Spec> _nlr_dctx_cleanup_guard(args, ctx);

    std::vector<AccumData> accums_self(N);
    for (int aa = 0; aa < N; aa++) {
        Spec::zero_accum(accums_self[aa]);
    }

    /* Cross-call Mode-B symmetric neighborhood cache (opt-in per Spec). */
    constexpr bool kSymCacheProducer = nlr_spec_modeb_sym_step_cache_producer_v<Spec>;
    constexpr bool kSymCacheConsumer = nlr_spec_modeb_sym_step_cache_consumer_v<Spec>;
    constexpr bool kSymCacheTopoInv  = nlr_spec_modeb_sym_step_cache_topology_invariant_v<Spec>;
    constexpr mode_b_radius_policy_t kCachePolicy = nlr_spec_modeb_sym_step_cache_policy_v<Spec>;
    static_assert(!kSymCacheProducer ||
                  (Spec::search_mode == MODE_B_SEARCH_SYMMETRIC &&
                   Spec::write_pattern == WritePattern::ActiveReduceOnly &&
                   (kSymCacheTopoInv ||
                    (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly &&
                     !Spec::uses_ghost_writeback))),
                  "mode_b_sym_step_cache_producer requires a symmetric ActiveReduceOnly Spec that is BitwiseReadonly (no writeback) or explicitly topology-invariant");
    static_assert(!kSymCacheConsumer || (Spec::search_mode == MODE_B_SEARCH_SYMMETRIC),
                  "mode_b_sym_step_cache_consumer requires MODE_B_SEARCH_SYMMETRIC");

    struct ModeBSymCacheInvalidateGuard {
        bool armed = false;
        ~ModeBSymCacheInvalidateGuard() {
            if(armed) {nlr_mode_b_sym_step_cache_invalidate();}
        }
    };
    ModeBSymCacheInvalidateGuard sym_cache_guard;
    if constexpr (kSymCacheConsumer && !kSymCacheProducer) {
        sym_cache_guard.armed = true;
    }

    const unsigned int eff_tbm = nlr_effective_neighbor_type_mask(args, Spec::neighbor_type_mask);
    NlrModeBFixedIterCache *sym_cache_ptr = nullptr;
    const int *sym_slots_ptr = nullptr;
    std::vector<int> sym_projected_slots;
    bool sym_populate = true;
    bool sym_producer_armed = false;
    uint64_t sym_start_epoch = 0;
    NlrModeBPeerIterCache *sym_peer_cache_ptr = nullptr;
    bool sym_peer_populate = false;
    bool sym_peer_producer_armed = false;
    uint64_t sym_peer_start_epoch = 0;

    if constexpr (kSymCacheProducer || kSymCacheConsumer) {
        if(args.active_call_slot == nullptr) {
            const integertime cur_ti = All.Ti_Current;
            const int cur_nloc = ghost_get_num_local();
            const double cur_jscale = nlr_spec_symmetric_j_radius_scale<Spec>();
            if(N > 0 && args.active_list != nullptr) {
                int n_mapped = 0;
                const bool meta_matched = g_nlr_mode_b_sym_step_cache.project_slots(
                    cur_ti, cur_nloc, NTask, eff_tbm, kCachePolicy, cur_jscale,
                    args.active_list, N, sym_projected_slots, &n_mapped);
                if constexpr (kSymCacheProducer && !kSymCacheConsumer) {
                    sym_start_epoch = g_nlr_mode_b_sym_step_cache.epoch.load(std::memory_order_acquire);
                    if(g_nlr_mode_b_sym_step_cache.reset_for_producer(
                           cur_ti, cur_nloc, NTask, eff_tbm, kCachePolicy, cur_jscale,
                           args.active_list, N)) {
                        sym_cache_ptr = &g_nlr_mode_b_sym_step_cache.cache;
                        sym_slots_ptr = g_nlr_mode_b_sym_step_cache.subgroup_slots.data();
                        sym_populate = true;
                        sym_producer_armed = true;
                    }
                } else if constexpr (kSymCacheProducer && kSymCacheConsumer) {
                    sym_start_epoch = g_nlr_mode_b_sym_step_cache.epoch.load(std::memory_order_acquire);
                    if(meta_matched && n_mapped > 0) {
                        g_nlr_mode_b_sym_step_cache.valid.store(false, std::memory_order_release);
                        sym_cache_ptr = &g_nlr_mode_b_sym_step_cache.cache;
                        sym_slots_ptr = sym_projected_slots.empty()
                            ? g_nlr_mode_b_sym_step_cache.subgroup_slots.data()
                            : sym_projected_slots.data();
                        sym_populate = true;
                        sym_producer_armed = true;
                    } else if(g_nlr_mode_b_sym_step_cache.reset_for_producer(
                                  cur_ti, cur_nloc, NTask, eff_tbm, kCachePolicy, cur_jscale,
                                  args.active_list, N)) {
                        sym_cache_ptr = &g_nlr_mode_b_sym_step_cache.cache;
                        sym_slots_ptr = g_nlr_mode_b_sym_step_cache.subgroup_slots.data();
                        sym_populate = true;
                        sym_producer_armed = true;
                    }
                } else {
                    if(meta_matched && n_mapped > 0) {
                        sym_cache_ptr = &g_nlr_mode_b_sym_step_cache.cache;
                        sym_slots_ptr = sym_projected_slots.empty()
                            ? g_nlr_mode_b_sym_step_cache.subgroup_slots.data()
                            : sym_projected_slots.data();
                        sym_populate = false;
                    }
                }
            } else if constexpr (kSymCacheProducer && !kSymCacheConsumer) {
                g_nlr_mode_b_sym_step_cache.invalidate();
            }

            if(NTask > 1) {
                const bool peer_matched = g_nlr_mode_b_sym_peer_cache.matches(
                    cur_ti, cur_nloc, NTask, eff_tbm, kCachePolicy, cur_jscale);
                if constexpr (kSymCacheProducer && !kSymCacheConsumer) {
                    sym_peer_start_epoch = g_nlr_mode_b_sym_peer_cache.epoch.load(std::memory_order_acquire);
                    g_nlr_mode_b_sym_peer_cache.reset_for_producer(
                        cur_ti, cur_nloc, NTask, eff_tbm, kCachePolicy, cur_jscale);
                    sym_peer_cache_ptr = &g_nlr_mode_b_sym_peer_cache.cache;
                    sym_peer_populate = true;
                    sym_peer_producer_armed = true;
                } else if constexpr (kSymCacheProducer && kSymCacheConsumer) {
                    sym_peer_start_epoch = g_nlr_mode_b_sym_peer_cache.epoch.load(std::memory_order_acquire);
                    if(peer_matched) {
                        g_nlr_mode_b_sym_peer_cache.valid.store(false, std::memory_order_release);
                    } else {
                        g_nlr_mode_b_sym_peer_cache.reset_for_producer(
                            cur_ti, cur_nloc, NTask, eff_tbm, kCachePolicy, cur_jscale);
                    }
                    sym_peer_cache_ptr = &g_nlr_mode_b_sym_peer_cache.cache;
                    sym_peer_populate = true;
                    sym_peer_producer_armed = true;
                } else {
                    if(peer_matched) {
                        sym_peer_cache_ptr = &g_nlr_mode_b_sym_peer_cache.cache;
                        sym_peer_populate = false;
                    }
                }
            }
        }
    }

    mode_b_remote_evaluate_into_buffer<Spec>(args, radii, cs, ctx,
                                             eff_tbm,
                                             (N > 0) ? accums_self.data() : nullptr,
                                             sym_cache_ptr, sym_slots_ptr, sym_populate,
                                             0, sym_peer_cache_ptr, sym_peer_populate);

    nlr_apply_active_writebacks<Spec>(args, 0, N, accums_self.data());

    if(sym_producer_armed && g_nlr_mode_b_sym_step_cache.epoch.load(std::memory_order_acquire) == sym_start_epoch) {
        g_nlr_mode_b_sym_step_cache.valid.store(true, std::memory_order_release);
    }
    if(sym_peer_producer_armed && g_nlr_mode_b_sym_peer_cache.epoch.load(std::memory_order_acquire) == sym_peer_start_epoch) {
        g_nlr_mode_b_sym_peer_cache.valid.store(true, std::memory_order_release);
    }
}

template <typename Spec>
static void run_mode_b_remote(const neighbor_loop_args& args, const double *radii) {
    run_mode_b_remote_impl<Spec>(args, radii);
}

/* Whether a loop can be answered by the fused device walk at all: a one-way
 * search whose pair kernel may run concurrently, and whose active rebinding
 * the device evaluation does not perform.  Compile-time, so the machinery is
 * instantiated only for loops that can reach it. */
template <typename Spec>
constexpr bool nlr_spec_mode_d_eligible_v =
    (Spec::search_mode == MODE_B_SEARCH_ONEWAY) &&
    (nlr_spec_modeb_eval_omp<Spec>() != ModeBEvalOMP::SerialOnly) &&
    !nlr_spec_has_bind_active_to_eval_context_v<Spec>;

/* Mode D for a single-pass loop: the same transport and the same device walk
 * the iterative driver uses, without the per-iteration compaction.  The
 * particles are read from the device-resident arena, as on Mode A, because
 * that is where the walk evaluates them; the tree was prepared and voted on at
 * the dispatch site, once, before this is entered. */
template <typename Spec>
static void run_mode_d(const neighbor_loop_args& args, const double *radii, ModeDCallLease &lease,
                       const GxDeviceTreeView& tree)
{
    using AccumData = typename Spec::AccumData;
    using DeviceCtx = typename Spec::DeviceContext;

    const int N = args.num_active;

    typename Spec::CallScalars cs = Spec::populate_call_scalars(args);

    GIZMO_GPU_ENSURE_ALL_FRESH();
    gpu_particles_arena_set_site(Spec::loop_name);
    gpu_particles_arena_acquire(args.num_total, args.P, args.CellP);

    DeviceCtx ctx;
    ctx.P         = gpu_particles_arena_P();
    ctx.CellP     = (args.CellP != nullptr) ? gpu_particles_arena_CellP() : nullptr;
    ctx.P_write   = ctx.P;
    ctx.num_total = args.num_total;
    ctx.host_only = 0;
    if constexpr (nlr_spec_has_extended_device_context_v<Spec>) {
        Spec::populate_device_context(args, ctx);
    }

    std::vector<AccumData> accums(N);
    for(int aa = 0; aa < N; aa++) {Spec::zero_accum(accums[aa]);}

    bool evaluated = true, stopped = false;
    {
        /* The guard releases the Spec's context after the writeback below, the
         * order the other wrappers keep. */
        NlrDeviceContextCleanupGuard<Spec> _nlr_dctx_cleanup_guard(args, ctx);
        /* A hook that could not stage its buffers has already asked for the
         * stop. Alone, this rank enters no collective, so it returns here as
         * Mode A does and the request drains at the caller's next poll. With
         * peers it proceeds, for the reason the host transport states at its
         * own population site: returning would desync the query/reply exchange
         * the peers enter, and every reader of a hook-owned buffer tests for
         * its absence first. */
        if(ctx.populate_failed && NTask == 1) {
            gpu_particles_arena_mark_clean_after_scatter(Spec::loop_name);
            return;
        }
        if(NTask > 1) {
            /* Every rank enters the exchange, with or without actives of its own. */
            stopped = mode_d_exchange<Spec>(lease, args, radii, cs, ctx, nlr_effective_neighbor_type_mask(args, Spec::neighbor_type_mask),
                                  (N > 0) ? accums.data() : nullptr);
        } else if(N > 0) {
            /* Each entry's slot into the call-level staging: carried by a
             * narrowed list, its position otherwise. */
            std::vector<int> slots(N);
            for(int aa = 0; aa < N; aa++) {slots[aa] = args.active_call_slot ? args.active_call_slot[aa] : aa;}
            evaluated = nlr_mode_d_evaluate_single_rank<Spec>(
                ctx, cs, args.active_list, slots.data(), radii, N,
                nlr_effective_neighbor_type_mask(args, Spec::neighbor_type_mask),
                tree, accums.data());
        }
        /* An exchange that ended in an agreed stop leaves no result to write back. */
        if(evaluated && !stopped) {
            nlr_apply_active_writebacks<Spec>(args, 0, N, accums.data());
        }
    }
    gpu_particles_arena_mark_clean_after_scatter(Spec::loop_name);

    /* Out of device memory is a reason to answer differently, never to answer
     * less: the host walker takes the call.  Only the single-rank shape can get
     * here -- with peers the transport above has already been entered -- so
     * the change of backend is invisible to every other rank. */
    if(!evaluated) {run_mode_b_local<Spec>(args, radii);}
}

/* ============================================================================
 * Caller-built list helpers (corridor support; see struct nlr_external_csr).
 *
 * When a loop is handed a caller-built list (args.external_csr, or
 * NlrSubgroup::external_csr), Mode A skips gpu_ngb_list_build and instead
 * stages the caller's host CSR into Kokkos memory shaped like a
 * gpu_neighbor_list_t -- so the rest of the Mode-A path is unchanged. Only
 * the build site (replaced with this helper) differs between the two paths.
 *
 * The runner OWNS the SharedSpace/DeviceSpace allocations made here and
 * frees them with gpu_ngb_list_free, as for a built list. It does NOT free the caller's
 * host buffers (active_indices / offsets / neighbors). Contract: caller
 * keeps host CSR alive for the duration of every run_neighbor_loop call
 * that injects it; a corridor owns its lists across all of its consumers. */
/* Exhaustion is reported by returning NULL, so a caller NULL-check can
 * controlled-stop with attribution (the label appears in the memory ledger)
 * instead of a hard terminate. */
static void *nlr_shared_alloc_bytes(size_t bytes, const char *label)
{
    if(bytes == 0) { return NULL; }
    return gizmo_gpu_alloc_shared(bytes, label);
}

/* One wording for every runner staging buffer that could not be had. The stop is
 * drained at the next phase boundary; until then the loop simply leaves its actives
 * untouched. Nothing here returns early past a collective — the ghost-writeback
 * pair around the kernel work still fires, so no peer rank is left waiting. */
static void nlr_stop_no_staging_memory(const char *loop_name, const char *what, size_t bytes)
{
    char msg[256];
    snprintf(msg, sizeof(msg),
             "%s: could not allocate %s (%.1f MB); this loop leaves its actives untouched",
             loop_name ? loop_name : "neighbour loop", what,
             (double) bytes / (1024.0 * 1024.0));
    gizmo_request_controlled_stop(7713, msg, __FILE__, __LINE__, __FUNCTION__);
}

/* Whether a caller-built list answers this loop's search (contract on struct
 * nlr_external_csr).  `rows`, `radii` and `type_mask` are the loop's own: its
 * active list, the search radius it gives each row, its effective neighbour-type
 * mask.  Returns nullptr when the list may be used, else the reason, with the
 * stop code in *code.  O(rows), no collective. */
static inline bool
nlr_external_csr_has_valid_device_backing(const nlr_external_csr *ec)
{
    if(!ec || !ec->device) {return false;}
    const gpu_neighbor_list_t *dev = ec->device;
    const bool count_valid = dev->host_count_ready
        ? dev->total_pairs >= 0 && dev->total_pairs == ec->total_pairs
        : gpu_ngb_resident_count_valid(dev);
    return (dev->num_active == ec->num_active && count_valid &&
            dev->offsets != nullptr &&
            dev->d_active != nullptr &&
            (dev->total_pairs == 0 || dev->neighbors != nullptr));
}

template <typename Spec>
static const char *
nlr_external_csr_mismatch(const nlr_external_csr *ec, const int *rows, int n,
                          const double *radii, unsigned int type_mask, int *code,
                          uint64_t row_order = 0, const int *device_rows = nullptr)
{
    constexpr bool wider_ok = nlr_spec_accepts_wider_neighbor_list_v<Spec>;
    const double scale = nlr_spec_symmetric_j_radius_scale<Spec>();
    *code = 7300;
    if(ec->type_mask != type_mask)                    {return "built for other neighbour types";}
    if(ec->search_mode != Spec::search_mode)          {return "built for another search mode";}
    if(nlr_radius_policy_for_mask(ec->radius_policy, type_mask) !=
       nlr_radius_policy_for_mask(Spec::radius_policy, type_mask)) {return "built under another radius policy";}
    if(wider_ok ? !(ec->neighbor_radius_scale >= scale)
                : !(ec->neighbor_radius_scale == scale)) {return "built with another neighbour-radius scale";}
    if(ec->num_active != n)                           {*code = 7301; return "num_active mismatch";}
    if(!ec->query_radii && n > 0 && ec->device_active_indices) {
        const bool exact_order = row_order
            ? row_order == ec->row_order && device_rows == ec->device_active_indices
            : ec->active_indices && rows == ec->active_indices;
        if(ec->layout.generation != particle_arena::layout_stamp().generation
           || !nlr_external_csr_has_valid_device_backing(ec)
           || ec->device_active_indices != ec->device->d_active || !exact_order
           || !nlr_spec_search_radius_is_kernel_radius_v<Spec> || radii != ec->device->d_radii
           || (wider_ok ? ec->neighbor_radius_scale < 1.0 : ec->neighbor_radius_scale != 1.0)) {
            *code = 7302; return "invalid device CSR query view";
        }
        if(NTask > 1 && ec->pool_epoch != ghost_provenance_epoch()) {
            *code = 7313; return "built against another ghost import";
        }
        return nullptr;
    }
    if(ec->device && !ec->device->host_count_ready) {
        *code = 7304; return "device count requires explicit host materialization";
    }
    if(!ec->active_indices || (n > 0 && !rows))        {*code = 7302; return "null active_indices";}
    if(!ec->query_radii)                              {*code = 7302; return "null query_radii";}
    if(!ec->offsets)                                  {*code = 7303; return "null offsets";}
    if(ec->total_pairs < 0)                           {*code = 7304; return "negative total_pairs";}
    if(ec->total_pairs > 0 && !ec->neighbors && !nlr_external_csr_has_valid_device_backing(ec)) {*code = 7305; return "null neighbors with total_pairs>0";}
    if(n > 0 && ec->offsets[0] != 0)                  {*code = 7306; return "offsets[0]!=0";}
    if(n > 0 && ec->offsets[n] != ec->total_pairs)    {*code = 7307; return "offsets[N]!=total_pairs";}
    int mismatch_any = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:mismatch_any) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n))
#endif
    for(int aa = 0; aa < n; aa++) {
        if(ec->active_indices[aa] != rows[aa] ||
           ec->offsets[aa+1] < ec->offsets[aa] ||
           (wider_ok ? !(radii[aa] <= ec->query_radii[aa])
                     : !(radii[aa] == ec->query_radii[aa]))) {
            mismatch_any |= 1;
        }
    }
    if(mismatch_any) {
        for(int aa = 0; aa < n; aa++) {
            if(ec->active_indices[aa] != rows[aa])        {*code = 7308; return "row order != active_list";}
            if(ec->offsets[aa+1] < ec->offsets[aa])       {*code = 7309; return "non-monotonic offsets";}
            if(wider_ok ? !(radii[aa] <= ec->query_radii[aa])
                        : !(radii[aa] == ec->query_radii[aa])) {*code = 7300; return "a row was searched with another radius";}
        }
    }
    if(NTask > 1 && ec->pool_epoch != ghost_provenance_epoch()) {*code = 7313; return "built against another ghost import";}
    return nullptr;
}

static inline bool
nlr_stage_external_csr_into_gnl(const nlr_external_csr *ext,
                                gpu_neighbor_list_t *gnl,
                                const char *loop_name)
{
    /* zero-init everything; we touch only what we own */
    *gnl = {};

    gnl->num_active  = ext->num_active;
    gnl->total_pairs = ext->total_pairs;

    const size_t off_bytes = (size_t)(ext->num_active + 1) * sizeof(int64_t);
    const size_t act_bytes = (size_t)(ext->num_active > 0 ? ext->num_active : 1)
                             * sizeof(int);
    const int64_t pairs = ext->total_pairs;
    const size_t nbr_bytes = (size_t)(pairs > 0 ? pairs : 1) * sizeof(int);

    /* offsets and d_active in SharedSpace (UVM) — host memcpy is fine */
    gnl->offsets  = (int64_t *) nlr_shared_alloc_bytes(off_bytes, "modea_csr_offsets");
    gnl->d_active = (int *)     nlr_shared_alloc_bytes(act_bytes, "modea_active");
    /* neighbors in DeviceSpace (GPU HBM) — must deep_copy from host view */
    gnl->neighbors = (int *) gizmo_gpu_alloc_device(nbr_bytes, "modea_csr_neighbors");
    /* Report the refusal rather than staging into null: the memcpy below writes
     * the caller's whole CSR, and the pair kernel reads all three. The caller
     * releases what did land and stops. */
    if(!gnl->offsets || !gnl->d_active || !gnl->neighbors) {
        nlr_stop_no_staging_memory(loop_name, "the injected neighbour list",
                                   off_bytes + act_bytes + nbr_bytes);
        return false;
    }
    memcpy(gnl->offsets,  ext->offsets,          off_bytes);
    memcpy(gnl->d_active, ext->active_indices,   act_bytes);

    if(pairs > 0) {
        /* Ordered on Kokkos::DefaultExecutionSpace (all Mode-A kernels consume gnl on the default stream). */
        Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            d_n(gnl->neighbors, (size_t)pairs);
        Kokkos::DefaultExecutionSpace exec;
        if(ext->neighbors != nullptr) {
            Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                h_n(ext->neighbors, (size_t)pairs);
            Kokkos::deep_copy(exec, d_n, h_n);
            exec.fence("modea_ext_csr_h2d");
        } else if(nlr_external_csr_has_valid_device_backing(ext)) {
            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                src_d(ext->device->neighbors, (size_t)pairs);
            Kokkos::deep_copy(exec, d_n, src_d);
            exec.fence("modea_ext_csr_d2d");
        } else {
            return false;
        }
    }
    return true;
}

/* ============================================================================
 * run_mode_a<Spec> — generic Mode A path through the GPU NGL pipeline.
 *
 * Three-epoch staging contract (see neighbor_loop_runner.h doc):
 *   (1) host pre-arena: Spec::search_radius  → radii_uvm[num_active]
 *   (2) host pre-arena: Spec::populate_call_scalars → CallScalars cs
 *   (3) device post-NGL-build: Spec::load_active → d_actives[num_active]
 *
 * Both Kokkos launches go through gizmo_gpu_kernel_launch which wraps
 * parallel_for + fence + check_last_error (declarations/gpu_dispatch_templates.h).
 * No additional explicit fence is needed before host-side d_accums readback
 * — the launch helper already fenced.
 *
 * Caller-built list (args.external_csr != nullptr): a corridor has already
 * built the list; once nlr_external_csr_mismatch() finds it answers this
 * loop's search, it is staged into the gnl shape via
 * nlr_stage_external_csr_into_gnl() instead of calling gpu_ngb_list_build.
 * ========================================================================== */

/* Per-active Mode-A staging can be CHUNKED so the PER-ACTIVE arrays
 * (d_actives + d_accums) stay bounded regardless of the rank-active count. This
 * cap bounds ONLY those two arrays: radii_uvm and the gnl CSR (offsets/neighbors)
 * are built ONCE over all N and stay full-N, so a loop whose CSR dominates its
 * per-active PODs is not helped by this cap (for the gradient loop the fat
 * accumulator dominates the CSR, which is why it is the useful customer). The
 * bound is an internal per-rank byte target (not a user knob, not a live
 * free-memory query), sized conservatively so ranks_per_node * cap stays under a
 * node's transient headroom for the target rank counts; it is NOT derived from
 * the live rank count, so a very dense packing may need a lower value -- a
 * rank-count-aware node budget is the eventual fix.
 *
 * SAFETY: the Mode-A arena ALIASES the host P/CellP (gpu_particles_arena_acquire
 * sets arena_P = P_host; there is no snapshot), so a per-chunk writeback IS
 * visible to later chunks' stage/pair reads. The unchunked path ran every pair
 * kernel BEFORE any writeback; chunking interleaves them. It is therefore
 * bitwise-safe ONLY when a Spec's apply_active_writeback writes no field that
 * any pair_kernel reads. That is a per-Spec AND per-config property, NOT implied
 * by "i-side" or "no ghost writeback" -- so it is an explicit opt-in trait
 * (Spec::mode_a_chunked_active_staging) the Spec author sets after auditing it.
 * Absent -> the Spec always stages the full set (K == N). */
static constexpr size_t NLR_MODE_A_STAGING_BYTES_CAP = (size_t)128 * 1024 * 1024;

/* Opt-in Spec trait gating the staging chunker above. Absent -> false. */
template <typename Spec, typename = void>
struct nlr_has_mode_a_chunked_active_staging : std::false_type {};
template <typename Spec>
struct nlr_has_mode_a_chunked_active_staging<Spec, decltype((void)Spec::mode_a_chunked_active_staging)>
    : std::true_type {};
template <typename Spec> static constexpr bool nlr_mode_a_chunked_active_staging_v() {
    if constexpr (nlr_has_mode_a_chunked_active_staging<Spec>::value) {
        return Spec::mode_a_chunked_active_staging;
    } else { return false; }
}

/* Defined below with the other lifecycle-trait helpers; forward-declared here as
 * a defensive backstop so a mis-set opt-in on a ghost-writeback Spec cannot chunk. */
template <typename Spec> static constexpr bool nlr_uses_ghost_writeback_v();

/* The staged i-side ActiveData array is written by the staging kernel and read
 * by the pair kernel, both on the device; no host code reads it. Keeping it in
 * device memory therefore costs nothing in reachability and keeps the staging
 * kernel's writes off the migratable shared path, which on a discrete-memory
 * device is where that kernel's cost lives.
 *
 * The accumulator array is NOT eligible and must stay shared: the host reads it
 * directly, in apply_active_writeback on the single-pass path and in the scatter
 * back into the driver's per-slot accumulators on the iterative path.
 *
 * On a host-only backend the two spaces are the same type, so this is a no-op
 * there by construction -- a local run can show that nothing regressed, it
 * cannot exercise the separation. Same non-throwing contract as above. */
static void *nlr_active_stage_alloc_bytes(size_t bytes, const char *label)
{
    if(bytes == 0) { return NULL; }
    return gizmo_gpu_alloc_device(bytes, label);
}

static void nlr_active_stage_free(void *p)
{
    if(p == NULL) { return; }
    gizmo_gpu_free_device(p);
}

static void nlr_active_stage_free_unfenced(void *p)
{
    if(p == NULL) { return; }
    gizmo_gpu_free_device_unfenced(p);
}

/* Retained Mode-A host/shared staging pools to avoid per-call hipMallocManaged/hipFree
 * and discrete-GPU XNACK accumulator page-migration storms (released by
 * nlr_mode_a_staging_release() before Kokkos::finalize()). */
static constexpr size_t NLR_MODE_A_PINNED_ACCUM_CAP_BYTES = NLR_MODE_A_STAGING_BYTES_CAP;
static constexpr size_t NLR_MODE_A_RADII_POOL_CAP_BYTES   = (size_t)16 * 1024 * 1024;
static void   *g_nlr_modea_accum_host   = nullptr;
static size_t  g_nlr_modea_accum_bytes  = 0;
static bool    g_nlr_modea_accum_in_use = false;
static double *g_nlr_modea_radii_uvm    = nullptr;
static size_t  g_nlr_modea_radii_bytes  = 0;
static bool    g_nlr_modea_radii_in_use = false;

static void *nlr_modea_acquire_pinned_accum(size_t bytes)
{
    if(bytes == 0 || bytes > NLR_MODE_A_PINNED_ACCUM_CAP_BYTES || g_nlr_modea_accum_in_use) {
        return nullptr;
    }
    if(g_nlr_modea_accum_host && g_nlr_modea_accum_bytes >= bytes) {
        g_nlr_modea_accum_in_use = true;
        return g_nlr_modea_accum_host;
    }
    size_t alloc_bytes = (g_nlr_modea_accum_bytes > 0) ? g_nlr_modea_accum_bytes : ((size_t)1 << 20);
    while(alloc_bytes < bytes && alloc_bytes < NLR_MODE_A_PINNED_ACCUM_CAP_BYTES) {
        alloc_bytes = (alloc_bytes <= NLR_MODE_A_PINNED_ACCUM_CAP_BYTES / 2)
                      ? (alloc_bytes * 2) : NLR_MODE_A_PINNED_ACCUM_CAP_BYTES;
    }
    if(alloc_bytes < bytes) { alloc_bytes = bytes; }
    if(alloc_bytes > NLR_MODE_A_PINNED_ACCUM_CAP_BYTES) { alloc_bytes = NLR_MODE_A_PINNED_ACCUM_CAP_BYTES; }
    if(g_nlr_modea_accum_host) {
        gizmo_gpu_free_pinned_host(g_nlr_modea_accum_host);
        gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)g_nlr_modea_accum_bytes);
        g_nlr_modea_accum_host  = nullptr;
        g_nlr_modea_accum_bytes = 0;
    }
    void *p = gizmo_gpu_alloc_pinned_host(alloc_bytes, "modea_accum_pinned_host");
    if(!p && alloc_bytes > bytes) {
        alloc_bytes = bytes;
        p = gizmo_gpu_alloc_pinned_host(alloc_bytes, "modea_accum_pinned_host");
    }
    if(!p) { return nullptr; }
    g_nlr_modea_accum_host   = p;
    g_nlr_modea_accum_bytes  = alloc_bytes;
    gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, (long long)g_nlr_modea_accum_bytes);
    g_nlr_modea_accum_in_use = true;
    return g_nlr_modea_accum_host;
}

static void nlr_modea_release_pinned_accum(void *p)
{
    if(p != nullptr && p == g_nlr_modea_accum_host) {
        g_nlr_modea_accum_in_use = false;
    }
}

static double *nlr_modea_acquire_radii_uvm(size_t bytes, bool *pooled_out)
{
    *pooled_out = false;
    if(bytes > 0 && bytes <= NLR_MODE_A_RADII_POOL_CAP_BYTES && !g_nlr_modea_radii_in_use) {
        if(g_nlr_modea_radii_uvm && g_nlr_modea_radii_bytes >= bytes) {
            g_nlr_modea_radii_in_use = true;
            *pooled_out = true;
            return g_nlr_modea_radii_uvm;
        }
        if(g_nlr_modea_radii_uvm) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_nlr_modea_radii_uvm);
            g_nlr_modea_radii_uvm   = nullptr;
            g_nlr_modea_radii_bytes = 0;
        }
        size_t alloc_bytes = bytes;
        if(alloc_bytes < ((size_t)64 << 10)) { alloc_bytes = (size_t)64 << 10; }
        if(alloc_bytes > NLR_MODE_A_RADII_POOL_CAP_BYTES) { alloc_bytes = NLR_MODE_A_RADII_POOL_CAP_BYTES; }
        double *p = (double *) nlr_shared_alloc_bytes(alloc_bytes, "modea_radii_pool");
        if(p) {
            g_nlr_modea_radii_uvm    = p;
            g_nlr_modea_radii_bytes  = alloc_bytes;
            g_nlr_modea_radii_in_use = true;
            *pooled_out = true;
            return g_nlr_modea_radii_uvm;
        }
    }
    return (double *) nlr_shared_alloc_bytes(bytes, "modea_radii");
}

static void nlr_modea_release_radii_uvm(double *p, bool pooled)
{
    if(!p) { return; }
    if(pooled) {
        if(p == g_nlr_modea_radii_uvm) { g_nlr_modea_radii_in_use = false; }
    } else {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(p);
    }
}

static struct particle_data *g_nlr_hbm_mirror_p      = nullptr;
static struct gas_cell_data *g_nlr_hbm_mirror_c      = nullptr;
static size_t                g_nlr_hbm_mirror_cap_p  = 0;
static size_t                g_nlr_hbm_mirror_cap_c  = 0;
static int                   g_nlr_hbm_mirror_in_use = 0;

static struct NlrHbmMirrorMeta {
    bool                        valid             = false;
    unsigned long long          provenance_epoch  = 0;
    uint64_t                    drift_counter     = 0;
    int                         num_local         = 0;
    int                         n_local_gas       = 0;
    int                         num_total         = 0;
    const struct particle_data *host_p            = nullptr;
    const struct gas_cell_data *host_c            = nullptr;
    bool                        copied_contiguous = false;
} g_nlr_hbm_mirror_meta;

#ifdef MHD_CONSTRAINED_GRADIENT
struct NlrHbmPatchMhdCgIterFunctor {
    struct gas_cell_data       *dst;
    const struct gas_cell_data *src;
    int                         n_local_gas;
    int                         num_local;
    KOKKOS_INLINE_FUNCTION void operator()(const int k) const {
        const int idx = (k < n_local_gas) ? k : (num_local + (k - n_local_gas));
        dst[idx].Gradients.B = src[idx].Gradients.B;
        dst[idx].FlagForConstrainedGradients = src[idx].FlagForConstrainedGradients;
#if defined(DIVBCLEANING_DEDNER) && defined(MHD_CONSTRAINED_GRADIENT_MIDPOINT)
        dst[idx].Gradients.Phi = src[idx].Gradients.Phi;
#endif
    }
};
#endif

template <size_t ChunkBytes>
struct NlrHbmStreamCopyFunctor {
    unsigned char       *dst;
    const unsigned char *src;
    KOKKOS_INLINE_FUNCTION void operator()(const size_t i) const
    {
        alignas(ChunkBytes) unsigned char tmp[ChunkBytes];
#if defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__) || defined(__HIP__)
        const void *s = __builtin_assume_aligned(src + i * ChunkBytes, ChunkBytes);
        void       *d = __builtin_assume_aligned(dst + i * ChunkBytes, ChunkBytes);
#else
        const void *s = src + i * ChunkBytes;
        void       *d = dst + i * ChunkBytes;
#endif
        memcpy(tmp, s, ChunkBytes);
        memcpy(d, tmp, ChunkBytes);
    }
};

/* Stream live slices directly on the default execution space via 16-byte object-representation
 * copies (valid byte-pointer memcpy, no unrelated-type aliasing) so coherent host-memory GPUs
 * (CUDA system memory / NVLink-C2C) saturate interconnect bandwidth while staying stream-ordered
 * before the pair kernel with zero host fences. */
static inline void nlr_stream_copy_hbm(void *dst, const void *src, size_t nbytes)
{
    if(nbytes == 0) {return;}
    unsigned char *dst_b = static_cast<unsigned char *>(dst);
    const unsigned char *src_b = static_cast<const unsigned char *>(src);
    const uintptr_t align_mask =
        (reinterpret_cast<uintptr_t>(dst) |
         reinterpret_cast<uintptr_t>(src) |
         static_cast<uintptr_t>(nbytes));
    if((align_mask & 15u) == 0u) {
        Kokkos::parallel_for("nlr_hbm_mirror_copy16",
            Kokkos::RangePolicy<size_t>(0, nbytes >> 4),
            NlrHbmStreamCopyFunctor<16>{dst_b, src_b});
    } else if((align_mask & 7u) == 0u) {
        Kokkos::parallel_for("nlr_hbm_mirror_copy8",
            Kokkos::RangePolicy<size_t>(0, nbytes >> 3),
            NlrHbmStreamCopyFunctor<8>{dst_b, src_b});
    } else {
        Kokkos::parallel_for("nlr_hbm_mirror_copy1",
            Kokkos::RangePolicy<size_t>(0, nbytes),
            NlrHbmStreamCopyFunctor<1>{dst_b, src_b});
    }
}

/* Routine corridor teardown owns only the Mode-A mirror. Mode-B owners retain
 * bounded capacity after their row leases end; pressure trim and shutdown still
 * reclaim those buffers through the full idle-trim entry point below. */
static int nlr_mode_a_hbm_mirror_only_trim_if_idle()
{
    if(g_nlr_hbm_mirror_in_use > 0) {return 0;}
    if(g_nlr_hbm_mirror_c == nullptr && g_nlr_hbm_mirror_p == nullptr) {return 0;}
    Kokkos::fence("nlr_mode_a_hbm_mirror_trim");
    if(g_nlr_hbm_mirror_c != nullptr) {gizmo_gpu_free_device(g_nlr_hbm_mirror_c); g_nlr_hbm_mirror_c = nullptr;}
    if(g_nlr_hbm_mirror_p != nullptr) {gizmo_gpu_free_device(g_nlr_hbm_mirror_p); g_nlr_hbm_mirror_p = nullptr;}
    g_nlr_hbm_mirror_cap_p = 0;
    g_nlr_hbm_mirror_cap_c = 0;
    g_nlr_hbm_mirror_meta  = NlrHbmMirrorMeta{};
    return 1;
}

extern "C" int nlr_mode_a_hbm_mirror_trim_if_idle(void)
{
    int trimmed = g_mode_b_eval_pool.trim_if_idle();
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    trimmed |= nlr_trim_mode_b_cache_for<DensitySpec>();
#ifdef SINK_PARTICLES
    trimmed |= nlr_trim_mode_b_cache_for<SinkEnv1Spec>();
#if defined(SINK_GRAVACCRETION) && (SINK_GRAVACCRETION == 0)
    trimmed |= nlr_trim_mode_b_cache_for<SinkEnv2Spec>();
#endif
#endif
#endif
    trimmed |= nlr_mode_a_hbm_mirror_only_trim_if_idle();
    return trimmed;
}

void nlr_mode_a_hbm_mirror_release(void)
{
    (void) nlr_mode_a_hbm_mirror_only_trim_if_idle();
}

#if defined(KOKKOS_ENABLE_HIP)
static void  *g_nlr_edge_partials     = nullptr;
static size_t g_nlr_edge_partials_cap = 0;
#endif

void nlr_mode_a_staging_release(void)
{
    if(g_nlr_modea_accum_host) {
        Kokkos::fence("nlr_mode_a_staging_release");
        gizmo_gpu_free_pinned_host(g_nlr_modea_accum_host);
        gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)g_nlr_modea_accum_bytes);
        g_nlr_modea_accum_host   = nullptr;
        g_nlr_modea_accum_bytes  = 0;
        g_nlr_modea_accum_in_use = false;
    }
    if(g_nlr_modea_radii_uvm) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_nlr_modea_radii_uvm);
        g_nlr_modea_radii_uvm    = nullptr;
        g_nlr_modea_radii_bytes  = 0;
        g_nlr_modea_radii_in_use = false;
    }
#if defined(KOKKOS_ENABLE_HIP)
    if(g_nlr_edge_partials) {
        Kokkos::fence("nlr_edge_partials_release");
        gizmo_gpu_free_device_unfenced(g_nlr_edge_partials);
        g_nlr_edge_partials     = nullptr;
        g_nlr_edge_partials_cap = 0;
    }
#endif
}

/* ============================================================================
 * TeamRowReduce support: combining lanes' partial accumulators.
 *
 * A Kokkos reducer over Spec::AccumData. Its join IS Spec::merge_accum and its
 * init IS Spec::zero_accum, so the lane combination and the cross-rank Mode-B
 * reply merge are the same algebra by construction rather than by agreement --
 * there is no second copy of the merge rules to drift.
 *
 * This rests on zero_accum being the identity element of merge_accum, which is
 * already required and already holds: Mode-B starts each peer's accumulator from
 * zero_accum before merging, so the pair is a monoid tree-wide. The two cases
 * that could have failed both check out -- DensitySpec::zero_accum sets its
 * sink fields to explicit MIN-reduction sentinels rather than zero, and
 * GradientsSpec byte-zeroes where 0 is a true identity because its Maxima and
 * Minima range over signed deltas, a set that contains the self-delta.
 *
 * join takes the whole accumulator. Decomposing it field-wise would be wrong,
 * not merely slower: SinkFeedSpec merges a coupled minimum-with-payload, taking
 * the peer's position only when the peer's potential is lower, and independent
 * per-field reduction would pair a winning value with a losing payload.
 * ========================================================================== */
template <typename Spec>
struct NlrAccumReducer {
    using reducer          = NlrAccumReducer<Spec>;
    using value_type       = typename Spec::AccumData;
    using result_view_type = Kokkos::View<value_type, Kokkos::AnonymousSpace,
                                          Kokkos::MemoryUnmanaged>;

    /* The lane combination moves an accumulator between threads with a shuffle,
     * and a shuffle of anything larger than one machine word is performed as a
     * whole number of INT-SIZED PIECES: the backends compute that count as
     * sizeof(T) / sizeof(int), truncating. An accumulator whose size is not a
     * whole number of those pieces therefore loses its trailing bytes in the
     * reduction -- silently, with no diagnostic, and only on the device, where
     * whichever field happens to sit last would come back holding whatever the
     * receiving lane had there before.
     *
     * That is a bad failure to leave discoverable only by a wrong answer, so it
     * is a build error instead. If a new accumulator trips this, pad it to a
     * multiple of sizeof(int) rather than reordering its fields to hide the
     * tail -- the next field added would put it back. An accumulator with no
     * members at all is exempt because it carries nothing to lose. */
    static_assert(std::is_empty<value_type>::value ||
                  (sizeof(value_type) % sizeof(int)) == 0,
                  "Spec::AccumData must be a whole number of int-sized pieces: the device lane "
                  "reduction shuffles it as sizeof(AccumData)/sizeof(int) words and would drop "
                  "the remainder. Pad the struct to a multiple of sizeof(int).");

    KOKKOS_INLINE_FUNCTION explicit NlrAccumReducer(value_type& v) : m_value(v) {}

    KOKKOS_INLINE_FUNCTION void join(value_type& dst, const value_type& src) const {
        Spec::merge_accum(dst, src);
    }
    KOKKOS_INLINE_FUNCTION void init(value_type& v) const { Spec::zero_accum(v); }
    KOKKOS_INLINE_FUNCTION value_type&       reference()         const { return m_value; }
    KOKKOS_INLINE_FUNCTION result_view_type  view()              const { return result_view_type(&m_value); }
    KOKKOS_INLINE_FUNCTION bool              references_scalar() const { return true; }

private:
    value_type& m_value;
};

/* The TeamRowReduce pair kernel, shared by both Mode-A dispatch sites.
 *
 * A named functor rather than a lambda for two reasons. It can be instantiated
 * once up front to size the team and again per chunk to run, which keeps the
 * occupancy query out of the chunk loop; and nvcc forbids defining an extended
 * device lambda inside another lambda, which a per-chunk lambda factory would
 * require.
 *
 * The two sites differ only in how a work item reaches its CSR row. The
 * single-pass site walks the active list directly, so row = chunk_base + i. The
 * iterative site walks a compacted active set into a build-time row index, so
 * row = csr_lookup[active_set[i]]. Passing active_set == nullptr selects the
 * former. Both index the staged actives and accumulators by i.
 */
#if defined(__HIP_DEVICE_COMPILE__)
/* Shared HIP zero-LDS register-shuffle row reducer for HydroForceSpec, used by both
 * NlrModeATeamPairKernel (width = team_size) and NlrModeAPackedTeamPairKernel
 * (width = blockDim.x, contiguous power-of-2 sub-wavefront <= warpSize). */
template <typename Spec, typename DeviceCtx>
KOKKOS_INLINE_FUNCTION
static void nlr_hip_hydro_reduce_row(const DeviceCtx& ctx,
                                     const typename Spec::ActiveData& a,
                                     const int *neighbors, int64_t start, int row_len,
                                     typename Spec::AccumData& out,
                                     const typename Spec::CallScalars& cs,
                                     const struct GxMotionTargetSet& motion_targets,
                                     int lane, int width)
{
    typename Spec::AccumData lane_accum;
    Spec::zero_accum(lane_accum);
    for(int nn = lane; nn < row_len; nn += width) {
        typename Spec::ScatterData s{};
        IdentitySidecar id{};
        if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {
            gx_motion_target_mark(motion_targets, neighbors[start + nn]);
        }
        typename Spec::NeighborData nb = Spec::load_neighbor(ctx, neighbors[start + nn], id, a);
        Spec::pair_kernel(a, nb, lane_accum, s, cs);
    }
    for(int stride = width >> 1; stride > 0; stride >>= 1) {
        Spec::shuffle_merge_accum(lane_accum, stride, width, lane < stride);
    }
    if(lane == 0) { out = lane_accum; }
}
#endif

template <typename Spec, typename DeviceCtx>
struct NlrModeATeamPairKernel {
    using ActiveData   = typename Spec::ActiveData;
    using AccumData    = typename Spec::AccumData;
    using ScatterData  = typename Spec::ScatterData;
    using NeighborData = typename Spec::NeighborData;
    using TeamMember   = typename Kokkos::TeamPolicy<>::member_type;

    DeviceCtx      ctx;
    ActiveData    *d_actives;
    AccumData     *d_accums;
    const int64_t *offsets;
    const int     *neighbors;
    const int     *active_set;   /* nullptr on the single-pass site */
    const int     *csr_lookup;   /* used only when active_set != nullptr */
    int            chunk_base;   /* used only when active_set == nullptr */
    /* One snapshot for the whole call, held by value so the device functor
     * carries it without reaching for a global. */
    typename Spec::CallScalars cs;
    struct GxMotionTargetSet   motion_targets;   /* for a loop that writes neighbour motion */
    const int    *stage_ids = nullptr;
    const double *stage_radii = nullptr;

    KOKKOS_INLINE_FUNCTION void operator()(const TeamMember& team) const {
        const int i   = team.league_rank();
        const int out_idx = (active_set != nullptr) ? active_set[i] : i;
        const int row = (active_set != nullptr) ? csr_lookup[out_idx]
                                                : chunk_base + i;
        if constexpr (nlr_spec_mode_a_stage_pair_inputs_stable_v<Spec>) {
            if(stage_ids != nullptr) {
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if constexpr (nlr_spec_has_load_active_into_v<Spec>) {
                        Spec::load_active_into(d_actives[i], ctx, row, stage_ids[row], stage_radii[row], cs);
                    } else {
                        d_actives[i] = Spec::load_active(ctx, row, stage_ids[row], stage_radii[row], cs);
                    }
                });
                /* Publish the existing row buffer before any pair read. There is
                 * no additional scratch capacity or per-row allocation. */
                team.team_barrier();
            }
        }
        const ActiveData& a = d_actives[i];
        const int64_t start = offsets[row], end = offsets[row + 1];

        /* An empty or malformed row must produce the zero accumulator and
         * nothing else. The serial walk got this for free -- `for(nn = start;
         * nn < end; ...)` simply runs zero times when end <= start -- but a
         * team range takes a COUNT, and a non-positive one is not something to
         * hand it. Restoring the property explicitly keeps the two assignments
         * equivalent on degenerate rows as well as ordinary ones. */
        const int row_len = (end > start) ? (int)(end - start) : 0;
        if(row_len == 0) {
            Kokkos::single(Kokkos::PerTeam(team), [&]() { Spec::zero_accum(d_accums[out_idx]); });
            return;
        }

#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (std::is_same_v<Spec, GradientsSpec>) {
            Spec::template reduce_row<false>(a, ctx, neighbors + start, row_len,
                                              d_accums[out_idx], team.team_rank(), team.team_size());
        } else if constexpr (std::is_same_v<Spec, HydroForceSpec>) {
            nlr_hip_hydro_reduce_row<Spec>(ctx, a, neighbors, start, row_len, d_accums[out_idx],
                                           cs, motion_targets, team.team_rank(), team.team_size());
        } else
#endif
        {
            AccumData row_accum;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, row_len),
                [&](int nn, AccumData& lane_accum) {
                    ScatterData     s{};
                    IdentitySidecar id{};
                    if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {gx_motion_target_mark(motion_targets, neighbors[start + nn]);}
                    NeighborData    nb = Spec::load_neighbor(ctx, neighbors[start + nn], id, a);
                    Spec::pair_kernel(a, nb, lane_accum, s, cs);
                },
                NlrAccumReducer<Spec>(row_accum));

            /* Every lane leaves the reduction holding the combined value; one
             * publishes it. */
            Kokkos::single(Kokkos::PerTeam(team), [&]() { d_accums[out_idx] = row_accum; });
        }
    }
};

/* Launch and size query of the Mode-A team pair kernel.  On HIP the kernel is compiled for workgroups of at
 * most the widest Mode-A team (one team per workgroup) rather than for the backend's largest workgroup (1024
 * threads), which caps a thread at 128 vector registers: a pair body with a large accumulator then gets the
 * registers it needs instead of spilling to scratch (measured on MI250X: gradients and hydro-force spills to
 * none, the Mode-A pair kernels 17-20 % faster on two FIRE problems).  The team width chosen below came out the
 * same with and without the bound in every loop checked on MI250X (the backend reported 1024 lanes unbounded and
 * 64 bounded, both at or above every target, for accumulators from 1 to 760 bytes), so there the compiled code
 * changed and the order of no sum did.  Note that for `run_mode_a` SYMMETRIC dispatches on HIP
 * (64-lane wavefronts), `nlr_mode_a_team_width` below may select a narrower team width (16 or 32)
 * from the CSR's mean row degree to pack 2-4 rows per wavefront (changing reduction order within
 * floating-point associativity), while iterative Mode-A dispatches retain the fixed target width.  The price is occupancy: a kernel that did not spill can use more
 * registers than it needs (the sink swallow kernel goes from 111 to 152 vector registers, occupancy 4 -> 1 on
 * MI250X; measured on a STARFORGE run with 761 sinks, its device time was unchanged).  CUDA keeps the unbounded
 * launch: on GB200 the bound removed no spill and gave no measured gain. */
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
#if defined(KOKKOS_ENABLE_HIP)
static constexpr int nlr_mode_a_team_max_lanes = NLR_TEAM_WIDTH_SYMMETRIC;
static constexpr int nlr_mode_a_warp_lanes     = NLR_TEAM_WIDTH_SYMMETRIC;
static_assert(NLR_TEAM_WIDTH_ONEWAY <= nlr_mode_a_team_max_lanes && NLR_TEAM_WIDTH_FAT_ACCUM <= nlr_mode_a_team_max_lanes &&
              NLR_TEAM_WIDTH_LOWDIM <= nlr_mode_a_team_max_lanes, "a Mode-A team width exceeds the declared launch bound");
template <typename F> static inline int nlr_mode_a_team_size_max(const F& f) {return gizmo_gpu_bounded_team_size_max<nlr_mode_a_team_max_lanes>(f);}
template <typename F> static inline void nlr_mode_a_team_launch(const char *tag, int league, int width, F&& f, bool defer_fence = false)
{
    if(defer_fence) {
        Kokkos::TeamPolicy<Kokkos::LaunchBounds<nlr_mode_a_team_max_lanes, 1>> policy(league, width, 1);
        Kokkos::parallel_for(tag, policy, std::forward<F>(f));
        gizmo_gpu_check_launch_error(tag, league);
    } else {gizmo_gpu_bounded_team_kernel_launch<nlr_mode_a_team_max_lanes>(tag, league, width, std::forward<F>(f));}
}
using NlrModeAPackedTeamPolicy = Kokkos::TeamPolicy<Kokkos::LaunchBounds<nlr_mode_a_team_max_lanes, 1>>;
template <typename F> static inline int nlr_mode_a_packed_vec_size_max(const F& f, int vec_len)
    {return gizmo_gpu_bounded_team_vec_size_max<nlr_mode_a_team_max_lanes>(f, vec_len);}
template <typename F> static inline void nlr_mode_a_packed_vec_launch(const char *tag, int league, int team_size, int vec_len, F&& f, bool defer_fence = false)
{
    if(defer_fence) {
        NlrModeAPackedTeamPolicy policy(league, team_size, vec_len);
        Kokkos::parallel_for(tag, policy, std::forward<F>(f));
        gizmo_gpu_check_launch_error(tag, league);
    } else {gizmo_gpu_bounded_team_vec_kernel_launch<nlr_mode_a_team_max_lanes>(tag, league, team_size, vec_len, std::forward<F>(f));}
}
#else
/* CUDA (32-lane warps): keep unbounded TeamPolicy (no artificial LaunchBounds cap that could
 * force register spills) while packing rows_per_wg = 32 / team_width independent rows per warp
 * whenever team_width < 32 (e.g. team_width = 16 for fat-accum GradientsSpec, 8 for LOWDIM). */
static constexpr int nlr_mode_a_warp_lanes = 32;
template <typename F> static inline int nlr_mode_a_team_size_max(const F& f) {return gizmo_gpu_team_size_max(f);}
template <typename F> static inline void nlr_mode_a_team_launch(const char *tag, int league, int width, F&& f, bool defer_fence = false)
{
    if(defer_fence) {
        Kokkos::TeamPolicy<> policy(league, width, 1);
        Kokkos::parallel_for(tag, policy, std::forward<F>(f));
        gizmo_gpu_check_launch_error(tag, league);
    } else {gizmo_gpu_team_kernel_launch(tag, league, width, std::forward<F>(f));}
}
using NlrModeAPackedTeamPolicy = Kokkos::TeamPolicy<>;
template <typename F> static inline int nlr_mode_a_packed_vec_size_max(const F& f, int vec_len)
    {return gizmo_gpu_team_vec_size_max(f, vec_len);}
template <typename F> static inline void nlr_mode_a_packed_vec_launch(const char *tag, int league, int team_size, int vec_len, F&& f, bool defer_fence = false)
{
    if(defer_fence) {
        NlrModeAPackedTeamPolicy policy(league, team_size, vec_len);
        Kokkos::parallel_for(tag, policy, std::forward<F>(f));
        gizmo_gpu_check_launch_error(tag, league);
    } else {gizmo_gpu_team_vec_kernel_launch(tag, league, team_size, vec_len, std::forward<F>(f));}
}
#endif

/* Multi-row warp/wavefront-packed Mode-A pair kernel (64-lane wavefronts on HIP,
 * 32-lane warps on CUDA): when a Spec selects team_width < warp_lanes (e.g. 16 lanes
 * for fat-accum GradientsSpec, 32 lanes on HIP ONEWAY), launching one team per warp
 * leaves 50-75% of SIMD lanes masked off. Packing rows_per_wg = warp_lanes / team_width
 * independent rows via TeamPolicy(league, rows_per_wg, team_width) fills the entire warp
 * while keeping each row's reduction inside its own team_width contiguous vector lanes. */
template <typename Spec, typename DeviceCtx>
struct NlrModeAPackedTeamPairKernel {
    using ActiveData   = typename Spec::ActiveData;
    using AccumData    = typename Spec::AccumData;
    using ScatterData  = typename Spec::ScatterData;
    using NeighborData = typename Spec::NeighborData;
    using TeamMember   = typename NlrModeAPackedTeamPolicy::member_type;

    DeviceCtx      ctx;
    ActiveData    *d_actives;
    AccumData     *d_accums;
    const int64_t *offsets;
    const int     *neighbors;
    const int     *active_set;
    const int     *csr_lookup;
    int            chunk_base;
    int            n_items;
    int            rows_per_wg;
    typename Spec::CallScalars cs;
    struct GxMotionTargetSet   motion_targets;
    const int    *stage_ids = nullptr;
    const double *stage_radii = nullptr;

    KOKKOS_INLINE_FUNCTION void operator()(const TeamMember& team) const {
        const int base_i = team.league_rank() * rows_per_wg;
        if constexpr (nlr_spec_mode_a_stage_pair_inputs_stable_v<Spec>) {
            if(stage_ids != nullptr) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, rows_per_wg), [&](int r) {
                    const int i = base_i + r;
                    if(i < n_items) {
                        const int out_idx = (active_set != nullptr) ? active_set[i] : i;
                        const int row = (active_set != nullptr) ? csr_lookup[out_idx] : chunk_base + i;
                        Kokkos::single(Kokkos::PerThread(team), [&]() {
                            if constexpr (nlr_spec_has_load_active_into_v<Spec>) {
                                Spec::load_active_into(d_actives[i], ctx, row, stage_ids[row], stage_radii[row], cs);
                            } else {
                                d_actives[i] = Spec::load_active(ctx, row, stage_ids[row], stage_radii[row], cs);
                            }
                        });
                    }
                });
                /* Tail rows also participate before any lane starts pairing. */
                team.team_barrier();
            }
        }
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, rows_per_wg), [&](int r) {
            const int i = base_i + r;
            if(i >= n_items) {return;}
            const int out_idx = (active_set != nullptr) ? active_set[i] : i;
            const int row = (active_set != nullptr) ? csr_lookup[out_idx] : chunk_base + i;
            const ActiveData& a = d_actives[i];
            const int64_t start = offsets[row], end = offsets[row + 1];
            const int row_len = (end > start) ? (int)(end - start) : 0;
            if(row_len == 0) {
                Kokkos::single(Kokkos::PerThread(team), [&]() { Spec::zero_accum(d_accums[out_idx]); });
                return;
            }
#if defined(__HIP_DEVICE_COMPILE__)
            if constexpr (std::is_same_v<Spec, GradientsSpec>) {
                Spec::template reduce_row<true>(a, ctx, neighbors + start, row_len,
                                                  d_accums[out_idx], threadIdx.x, blockDim.x);
            } else if constexpr (std::is_same_v<Spec, HydroForceSpec>) {
                nlr_hip_hydro_reduce_row<Spec>(ctx, a, neighbors, start, row_len, d_accums[out_idx],
                                               cs, motion_targets, threadIdx.x, blockDim.x);
            } else
#endif
            {
                AccumData row_accum;
                Kokkos::parallel_reduce(
                    Kokkos::ThreadVectorRange(team, row_len),
                    [&](int nn, AccumData& lane_accum) {
                        ScatterData     s{};
                        IdentitySidecar id{};
                        if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {gx_motion_target_mark(motion_targets, neighbors[start + nn]);}
                        NeighborData    nb = Spec::load_neighbor(ctx, neighbors[start + nn], id, a);
                        Spec::pair_kernel(a, nb, lane_accum, s, cs);
                    },
                    NlrAccumReducer<Spec>(row_accum));
                Kokkos::single(Kokkos::PerThread(team), [&]() { d_accums[out_idx] = row_accum; });
            }
        });
    }
};

template <typename Spec, typename DeviceCtx>
static int nlr_mode_a_packed_rows_per_wg(const NlrModeAPackedTeamPairKernel<Spec, DeviceCtx>& probe, int team_width)
{
    if(team_width <= 1 || team_width >= nlr_mode_a_warp_lanes || (nlr_mode_a_warp_lanes % team_width) != 0) {
        return 1;
    }
    const int target_rows = nlr_mode_a_warp_lanes / team_width;
    /* Cache occupancy check per power-of-2 width (8, 16, 32) so per-dispatch width changes never reuse a stale rpw. */
    int slot = -1;
    if(team_width == 8)       {slot = 0;}
    else if(team_width == 16) {slot = 1;}
    else if(team_width == 32) {slot = 2;}
    if(slot < 0) {
        const int hw = nlr_mode_a_packed_vec_size_max(probe, team_width);
        return (hw >= target_rows) ? target_rows : 1;
    }
    static int cached[3] = {0, 0, 0};
    if(cached[slot] == 0) {
        const int hw = nlr_mode_a_packed_vec_size_max(probe, team_width);
        cached[slot] = (hw >= target_rows) ? target_rows : 1;
    }
    return cached[slot];
}

#if defined(KOKKOS_ENABLE_HIP)
constexpr int nlr_edge_wave = 64;
constexpr int64_t nlr_edge_min_edges = 256;
constexpr size_t nlr_edge_partial_cap = 45 * 1024 * 1024;
/* Each team launches one wave. For larger accumulators (>280 B, e.g. M13
 * 648 B HydroForceSpec and TransportGradientsSpec), LaunchBounds<64, 1>
 * unlocks the full gfx90a VGPR+AGPR file (zero VGPR spills; 0 B private for
 * TransportGradientsSpec and 2056->872 B for M13 HydroForceSpec) while
 * keeping LaunchBounds<64, 2> for <=280 B accumulators (CAAR). */
template <typename AccumData>
using NlrModeAEdgePolicy = Kokkos::TeamPolicy<
    Kokkos::LaunchBounds<nlr_edge_wave, (sizeof(AccumData) > 280 ? 1 : 2)>>;

/* Bound the resident shuffle state by the hydro accumulators in the CAAR
 * (280 B) and M13 (648 B) configurations. GradientsSpec (760 B on M13) uses
 * its own zero-LDS grouped shuffle reducer (reduce_row) on HIP. */
template <typename Spec>
constexpr bool nlr_mode_a_edge_pack_v =
    NUMDIMS == 3 && Spec::search_mode == MODE_B_SEARCH_SYMMETRIC &&
    nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::TeamRowReduce &&
    Spec::sidx_cache_kind == SidxCacheKind::GasOnly &&
    std::is_same_v<typename Spec::ScatterData, NoScatter> &&
    !nlr_spec_writes_neighbour_motion_v<Spec> &&
    !std::is_same_v<Spec, GradientsSpec> &&
    sizeof(typename Spec::AccumData) <= 648 &&
    sizeof(typename Spec::AccumData) % sizeof(uint32_t) == 0 &&
    std::is_trivially_copyable_v<typename Spec::AccumData>;

long long nlr_reverse_skip_hits();
static long long nlr_edge_calls = 0, nlr_edge_edges = 0, nlr_edge_waves = 0;

KOKKOS_INLINE_FUNCTION int nlr_edge_row(const int64_t *offsets, int lo, int hi, int64_t edge)
{
    while(lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if(offsets[mid + 1] <= edge) {lo = mid + 1;} else {hi = mid;}
    }
    return lo;
}

template <typename Spec, typename DeviceCtx>
struct NlrModeAEdgePackedPairKernel {
    using AccumData = typename Spec::AccumData;
    using TeamMember = typename NlrModeAEdgePolicy<AccumData>::member_type;

    DeviceCtx ctx;
    const typename Spec::ActiveData *actives;
    AccumData *accums, *partials;
    const int64_t *offsets;
    const int *neighbors;
    int64_t slice_base_edge;
    int rows, slice_edges;
    typename Spec::CallScalars cs;

    KOKKOS_INLINE_FUNCTION void operator()(const TeamMember &team) const
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const int wave = team.league_rank(), lane = team.team_rank();
        const int local_wave_start = wave * nlr_edge_wave;
        const int local_edge = local_wave_start + lane;
        const bool valid = local_edge < slice_edges;
        const int64_t wave_start = slice_base_edge + (int64_t)local_wave_start;
        const int64_t slice_end  = slice_base_edge + (int64_t)slice_edges;
        const int64_t edge = valid ? (slice_base_edge + (int64_t)local_edge) : wave_start;
        const int first_row = nlr_edge_row(offsets, 0, rows, wave_start);
        const int row = (valid && edge >= offsets[first_row + 1])
                      ? nlr_edge_row(offsets, first_row + 1, rows, edge) : first_row;
        AccumData accum;
        Spec::zero_accum(accum);
        if(valid) {
            const auto &active = actives[row];
            typename Spec::ScatterData scatter{};
            IdentitySidecar id{};
            const auto neighbor = Spec::load_neighbor(ctx, neighbors[edge], id, active);
            Spec::pair_kernel(active, neighbor, accum, scatter, cs);
        }

        /* Each segment uses a left-to-right binary tree rooted at its first lane.
         * All lanes participate in each shuffle, including padding in the last wave.
         * Keep segment indices strictly 32-bit after subtracting wave/slice bounds. */
        const int64_t row_start = offsets[row];
        const int64_t row_end   = offsets[row + 1];
        const int64_t seg_start = (row_start > wave_start) ? row_start : wave_start;
        const int64_t seg_end   = (row_end < slice_end) ? row_end : slice_end;
        const int lane_in_segment = valid ? (int)(edge - seg_start) : 0;
        const int64_t avail64 = valid ? (seg_end - edge) : 0;
        const int available = (avail64 > nlr_edge_wave) ? nlr_edge_wave : (int)avail64;
        for(int stride = 1; stride < nlr_edge_wave; stride *= 2) {
            const bool merge = valid && (lane_in_segment & (2 * stride - 1)) == 0 &&
                               stride < available && lane + stride < nlr_edge_wave;
            if(!__any(merge)) {break;}
            if constexpr(std::is_same_v<Spec, HydroForceSpec>) {
                Spec::shuffle_merge_accum(accum, stride, nlr_edge_wave, merge);
            } else {
                AccumData rhs;
                const auto *src = reinterpret_cast<const char *>(&accum);
                auto *dst = reinterpret_cast<char *>(&rhs);
#pragma unroll
                for(size_t byte = 0; byte < sizeof(AccumData); byte += sizeof(uint32_t)) {
                    uint32_t word;
                    __builtin_memcpy(&word, src + byte, sizeof(word));
                    word = __shfl_down(word, stride, nlr_edge_wave);
                    __builtin_memcpy(dst + byte, &word, sizeof(word));
                }
                if(merge) {Spec::merge_accum(accum, rhs);}
            }
        }
        if(valid && lane_in_segment == 0) {
            if(row_start < wave_start) {partials[wave] = accum;}
            else {accums[row] = accum;}
        }
#else
        (void)team;
#endif
    }
};

template <typename Spec>
struct NlrModeAEdgeFixup {
    typename Spec::AccumData *accums;
    const typename Spec::AccumData *partials;
    const int64_t *offsets;
    int64_t slice_base_edge;
    int64_t slice_end_edge;
    bool is_first_slice;

    KOKKOS_INLINE_FUNCTION int operator()(int row) const
    {
        const int64_t start = offsets[row], end = offsets[row + 1];
        if(start >= end) {
            if(is_first_slice) {Spec::zero_accum(accums[row]);}
            return 0;
        }
        if(end <= slice_base_edge || start >= slice_end_edge) {return 0;}
        const int64_t s_beg = (start > slice_base_edge) ? start : slice_base_edge;
        const int64_t s_end = (end < slice_end_edge) ? end : slice_end_edge;
        const int first = (int)((s_beg - slice_base_edge) / nlr_edge_wave);
        const int last  = (int)((s_end - 1 - slice_base_edge) / nlr_edge_wave);
        /* Case 1 (start >= slice_base_edge): row began in wave `first` (wrote accums[row]);
         * merge partials[first+1..last]. Case 2 (start < slice_base_edge): row began in an
         * earlier slice; every intersecting wave [first..last] wrote partials[wave]. */
        const int merge_start = (start < slice_base_edge) ? first : (first + 1);
        if(merge_start > last) {return 0;}
        /* Merge directly into the row record to avoid a second large private
         * accumulator in the fix-up kernel. Each row has a single writer. */
        for(int wave = merge_start; wave <= last; ++wave) {
            Spec::merge_accum(accums[row], partials[wave]);
        }
        return 1;
    }
};

template <typename Spec, typename DeviceCtx>
static bool nlr_mode_a_launch_edge_packed(const DeviceCtx &ctx, const typename Spec::ActiveData *actives,
    typename Spec::AccumData *accums, const int64_t *offsets, const int *neighbors,
    int rows, int64_t base_edge, int64_t edges, const typename Spec::CallScalars &cs,
    bool defer_fence = false, bool *fence_deferred_out = nullptr)
{
    if(fence_deferred_out) {*fence_deferred_out = false;}
    using AccumData = typename Spec::AccumData;
    if(rows < 1 || edges < nlr_edge_min_edges) {return false;}
    if(Kokkos::HIP::hip_device_prop().warpSize != nlr_edge_wave) {return false;}
    const int max_slice_waves = (int)(nlr_edge_partial_cap / sizeof(AccumData));
    if(max_slice_waves < 1) {return false;}
    const int64_t max_slice_edges = (int64_t)max_slice_waves * nlr_edge_wave;
    const int64_t total_waves = (edges + nlr_edge_wave - 1) / nlr_edge_wave;
    const int alloc_waves = (total_waves < (int64_t)max_slice_waves) ? (int)total_waves : max_slice_waves;
    const size_t need_bytes = (size_t)alloc_waves * sizeof(AccumData);
    if(need_bytes > g_nlr_edge_partials_cap) {
        size_t alloc_bytes = need_bytes + (need_bytes >> 2);
        if(alloc_bytes > nlr_edge_partial_cap) {alloc_bytes = nlr_edge_partial_cap;}
        if(alloc_bytes < need_bytes) {return false;}
        if(g_nlr_edge_partials) {
            Kokkos::fence("nlr_edge_partials_grow");
            gizmo_gpu_free_device_unfenced(g_nlr_edge_partials);
            g_nlr_edge_partials = nullptr;
            g_nlr_edge_partials_cap = 0;
        }
        g_nlr_edge_partials = gizmo_gpu_alloc_device(alloc_bytes, "nlr_edge_partials");
        if(!g_nlr_edge_partials) {return false;}
        g_nlr_edge_partials_cap = alloc_bytes;
    }
    auto *partials = static_cast<AccumData *>(g_nlr_edge_partials);
    Kokkos::DefaultExecutionSpace exec;
    try {
        const bool single_slice = (edges <= max_slice_edges);
        const bool report = ThisTask == 0 && (++nlr_edge_calls % 128 == 1);
        int split_rows = -1;
        int launch_err = 0;
        int64_t edge_off = 0;
        for(int slice_idx = 0; edge_off < edges; ++slice_idx) {
            const int64_t rem = edges - edge_off;
            const int slice_edges = (rem < max_slice_edges) ? (int)rem : (int)max_slice_edges;
            const int slice_waves = (slice_edges + nlr_edge_wave - 1) / nlr_edge_wave;
            const int64_t slice_base = base_edge + edge_off;
            const int64_t slice_end  = slice_base + (int64_t)slice_edges;
            const auto policy = NlrModeAEdgePolicy<AccumData>(exec, slice_waves, nlr_edge_wave, 1);
            Kokkos::parallel_for("nlr_edge_pair", policy, NlrModeAEdgePackedPairKernel<Spec, DeviceCtx>{
                ctx, actives, accums, partials, offsets, neighbors, slice_base, rows, slice_edges, cs});
            if(gizmo_gpu_check_launch_error("nlr_edge_pair", slice_waves)) {
                launch_err = 1;
                break;
            }
            const NlrModeAEdgeFixup<Spec> fixup{accums, partials, offsets, slice_base, slice_end, slice_idx == 0};
            const auto fixup_policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                                                          Kokkos::LaunchBounds<nlr_edge_wave, 2>>(exec, 0, rows);
            if(report && single_slice) {
                split_rows = 0;
                Kokkos::parallel_reduce("nlr_edge_fixup_count", fixup_policy,
                    KOKKOS_LAMBDA(int row, int &count) {count += fixup(row);}, split_rows);
            } else {
                Kokkos::parallel_for("nlr_edge_fixup", fixup_policy, fixup);
            }
            if(gizmo_gpu_check_launch_error("nlr_edge_fixup", rows)) {
                launch_err = 1;
                break;
            }
            edge_off += (int64_t)slice_edges;
        }
        const bool do_defer = defer_fence && single_slice && !(report && single_slice);
        if(launch_err || !do_defer) {
            exec.fence("nlr_edge_pack");
            if(!launch_err) {
                gizmo_gpu_check_last_error("nlr_edge_pair", (int)std::min<int64_t>(total_waves, (int64_t)INT_MAX), -1);
            }
        } else if(fence_deferred_out) {
            *fence_deferred_out = true;
        }
        if(!launch_err && ThisTask == 0) {
            nlr_edge_edges += edges;
            nlr_edge_waves += total_waves;
            if(report) {
                if(split_rows >= 0) {
                    printf("..nlr_edge_pack rank0 calls=%lld edges=%lld waves=%lld split_rows=%d (sampled call) rev_skip_hits=%lld\n",
                           nlr_edge_calls, nlr_edge_edges, nlr_edge_waves, split_rows, nlr_reverse_skip_hits());
                } else {
                    printf("..nlr_edge_pack rank0 calls=%lld edges=%lld waves=%lld split_rows=n/a (sampled call) rev_skip_hits=%lld\n",
                           nlr_edge_calls, nlr_edge_edges, nlr_edge_waves, nlr_reverse_skip_hits());
                }
            }
        }
    } catch(...) {
        exec.fence("nlr_edge_pack recovery");
        throw;
    }
    return true;
}
#endif
#else
template <typename F> static inline int nlr_mode_a_team_size_max(const F& f) {return gizmo_gpu_team_size_max(f);}
template <typename F> static inline void nlr_mode_a_team_launch(const char *tag, int league, int width, F&& f, bool = false)
    {gizmo_gpu_team_kernel_launch(tag, league, width, std::forward<F>(f));}
#endif

/* Lanes per row for a TeamRowReduce Spec, or 1 to select the flat kernel.
 *
 * Keyed on structural properties -- execution space, the Spec's assignment
 * policy, its search_mode, and sizeof(AccumData) -- plus optional mean row degree
 * (total_pairs / num_active) for HIP run_mode_a SYMMETRIC wavefront packing. No
 * caller name appears here, so width selection stays resolved in one place.
 *
 * The Kokkos bound is applied last and is a LEGALITY clamp: it reports the
 * largest team the backend can launch for this functor, and does not shrink as
 * the reduction value grows. The accumulator size is handled separately, and
 * deliberately bluntly, by the fat-accumulator cap. */
template <typename Spec, typename Functor>
static int nlr_mode_a_team_width(const Functor& f, int num_active = 0, int64_t total_pairs = -1)
{
    if constexpr (gizmo_gpu_default_space_is_host()) {
        return 1;
    } else if constexpr (nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::RowSerial) {
        return 1;
    } else {
        /* Cache the hardware legality clamp once per (Spec, kernel). When the caller
         * supplies CSR counts (run_mode_a on HIP), narrow SYMMETRIC team widths by mean
         * row degree so moderate-degree loops pack 2-4 rows per 64-lane wavefront while
         * high-degree SPH/Wendland loops and iterative Mode-A dispatches keep width 64. */
        static const int hw_max = nlr_mode_a_team_size_max(f);
        if(hw_max <= 0) { return 1; }
        int target;
        if(NUMDIMS < 3) {
            target = NLR_TEAM_WIDTH_LOWDIM;
        } else {
            target = (Spec::search_mode == MODE_B_SEARCH_ONEWAY)
                     ? NLR_TEAM_WIDTH_ONEWAY : NLR_TEAM_WIDTH_SYMMETRIC;
#if defined(KOKKOS_ENABLE_HIP)
            /* On HIP, GradientsSpec (reduce_row) and HydroForceSpec (shuffle_merge_accum)
             * use register-shuffle reductions with zero accumulator LDS. When the caller
             * supplies CSR counts (run_mode_a), exempt them from the LDS fat-accumulator
             * clamp so they follow degree-adaptive width selection. */
            const bool fat_accum_uses_lds = !((std::is_same_v<Spec, GradientsSpec> || std::is_same_v<Spec, HydroForceSpec>)
                                              && num_active > 0 && total_pairs >= 0);
#else
            constexpr bool fat_accum_uses_lds = true;
#endif
            if(fat_accum_uses_lds && sizeof(typename Spec::AccumData) > NLR_TEAM_FAT_ACCUM_BYTES) {
                target = NLR_TEAM_WIDTH_FAT_ACCUM;
            }
#if defined(KOKKOS_ENABLE_HIP)
            /* Degree-adaptive narrowing for HIP 64-lane wavefronts (CUDA narrows SYMMETRIC
             * loops to 32 lanes below, and packs team_width < 32 specs via NlrModeAPackedTeamPairKernel).
             * Narrow SYMMETRIC team width by mean row degree so 2-4 rows pack per wavefront
             * instead of leaving >50% of lanes idle:
             *   - avg_deg <= 18 and small accum (<= 64 B):                width 16 (4 rows/wf)
             *   - avg_deg <= 36 (e.g. 3D MFM hydro degree ~28-32):        width 32 (2 rows/wf)
             *   - avg_deg >  36 (high-degree SPH / Wendland / M13):       full width 64. */
            else if(Spec::search_mode != MODE_B_SEARCH_ONEWAY && target > 32 && num_active > 0 && total_pairs >= 0) {
                const int64_t avg_deg = total_pairs / num_active;
                if(avg_deg <= 18 && sizeof(typename Spec::AccumData) <= 64) {
                    target = 16;
                } else if(avg_deg <= 36) {
                    target = 32;
                }
            }
#elif defined(KOKKOS_ENABLE_CUDA)
            /* CUDA warp-width adaptation with lane-saturation guard: narrow SYMMETRIC
             * 3D loops with avg_deg <= 36 to 1 warp (32 lanes) when active count is large
             * enough to saturate SMs, keeping full width 64 for small active counts or
             * high-degree kernels. */
            else if(Spec::search_mode != MODE_B_SEARCH_ONEWAY && target > 32 &&
                    num_active >= 2048 && total_pairs >= 0) {
                const int64_t avg_deg = total_pairs / num_active;
                if(avg_deg <= 36) {
                    target = 32;
                }
            }
#else
            (void)num_active; (void)total_pairs;
#endif
        }
#if defined(KOKKOS_ENABLE_HIP)
        if constexpr (std::is_same_v<Spec, GradientsSpec> || std::is_same_v<Spec, HydroForceSpec>) {
            target = std::min(target, Kokkos::HIP::hip_device_prop().warpSize);
        }
#endif
        if(hw_max < target) { target = hw_max; }
        int w = 1;
        while((w << 1) <= target) { w <<= 1; }
        return w;
    }
}

/* Own one compact publication for the whole synchronous noniterative call.
 * The caller retains the original host order and sidecars for writeback. */
struct NlrOrderedSourceRows {
    double *radii = nullptr;
    int *ids = nullptr;
    int count = 0;
    particle_arena::LayoutStamp layout{};

    NlrOrderedSourceRows() = default;
    NlrOrderedSourceRows(const NlrOrderedSourceRows &) = delete;
    NlrOrderedSourceRows &operator=(const NlrOrderedSourceRows &) = delete;
    ~NlrOrderedSourceRows() {release();}

    void release()
    {
        if(radii) {gizmo_gpu_free_device_unfenced(radii);}
        radii = nullptr;
        ids = nullptr;
        count = 0;
    }

    void publish(const neighbor_loop_args &args, const double *host_radii)
    {
        if(usable(args)) {return;}
        release();
        if(!args.active_list || !host_radii || args.num_active <= 0
           || gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_device_reads_in_place()
           || gizmo_controlled_stop_local_reason()) {return;}
        const size_t n = (size_t)args.num_active;
        const size_t bytes = n * (sizeof(double) + sizeof(int));
        if(bytes > NLR_MODE_A_STAGING_BYTES_CAP || !gizmo_device_has_room(bytes, 0.5)) {return;}
        layout = particle_arena::layout_stamp();
        radii = static_cast<double *>(gizmo_gpu_alloc_device(bytes, "nlr_ordered_source_rows"));
        if(!radii) {return;}
        ids = reinterpret_cast<int *>(radii + n);
        const gizmo_gpu_copy_region buffers[] = {
            {radii, host_radii, n * sizeof(double)},
            {ids, args.active_list, n * sizeof(int)},
        };
        if(gizmo_gpu_copy_to_device_staged_batch(buffers, 2)) {count = args.num_active;}
    }

    bool usable(const neighbor_loop_args &args) const
    {
        return count > 0 && count == args.num_active
            && layout.generation == particle_arena::layout_stamp().generation
            && gizmo_particle_storage_device_reads_in_place();
    }
};

#ifdef SINK_PARTICLES
template <typename Spec>
constexpr bool nlr_sink_ordered_import_v = std::is_same_v<Spec, SinkEnv1Spec> ||
    std::is_same_v<Spec, SinkFeedSpec> || std::is_same_v<Spec, SinkSwkSpec>;

struct NlrPreparedImport {
    const neighbor_loop_args &args;
    const double *radii;
    NlrOrderedSourceRows &rows;
    bool device_path;
};

static bool nlr_try_prepared_import(const ghost_exchange_spec_t &spec, void *context)
{
    auto &prep = *static_cast<NlrPreparedImport *>(context);
    const int count = prep.args.num_active;
    const gx_query_t *queries = nullptr;
    const double begin = my_second();
    if(count > 0 && prep.device_path) {
        prep.rows.publish(prep.args, prep.radii);
        if(prep.rows.usable(prep.args)) {
            queries = gx_sender_build_ordered_queries(prep.rows.ids, prep.rows.radii, count,
                                                       spec.safety_factor, prep.rows.layout.generation);
        }
    }
    const double build_seconds = timediff(begin, my_second());
    const long long local[3] = {
        count,
        count > 0 && !gx_sender_ordered_queries_current(queries, count),
        gizmo_controlled_stop_local_reason() != nullptr
    };
    long long agreed[3] = {};
    MPI_Allreduce(local, agreed, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(agreed[2]) {
        gizmo_exit_bad_stop_if_requested("nlr_prepared_import");
        return true;
    }
    if(agreed[1]) {return false;}

    ghost_exchange_nlr_prepared(&spec, nullptr, queries, count, agreed[0], build_seconds);
#ifdef OTH_W43B2_PREPARED_TRACE
    if(ThisTask == 0) {
        printf("[NLR_PREPARED_GHOST] caller=%s local=%d global=%lld\n", spec.caller_name, count, agreed[0]);
    }
#endif
    return true;
}
#endif

template <typename Spec>
static void run_mode_a(neighbor_loop_args& args, const double *radii, const NlrOrderedSourceRows &source_rows)
{
    using ActiveData   = typename Spec::ActiveData;
    using AccumData    = typename Spec::AccumData;
    using ScatterData  = typename Spec::ScatterData;
    using NeighborData = typename Spec::NeighborData;
    using CallScalars  = typename Spec::CallScalars;
    using DeviceCtx    = typename Spec::DeviceContext;

    const int N = args.num_active;
    if(N <= 0 || gizmo_controlled_stop_local_reason() != NULL) {
        /* Defensive: caller already early-outs in collective dispatch when
         * global_num_active == 0, but local-zero with global-positive is
         * legitimate (peer rank with no actives still must enter the
         * collective in Mode B; Mode A has no collective work, just no-op).
         * Likewise skip local GPU staging/launches when a controlled stop is
         * already pending on this rank so the collective sequence around
         * run_mode_a completes without re-entering a failed device. */
        return;
    }

    /* (1) Host, pre-arena: stage caller-supplied radii into UVM for the
     * device-visible NGL build. Source `radii` is runner-staged on host
     * (call-lifetime only); we copy into shared/UVM so gpu_ngb_list_build
     * and the device pair kernel can read the per-active values. */
    const size_t radii_uvm_bytes = (size_t) N * sizeof(double);
    const auto *external = args.external_csr;
    const bool borrow_radii = external && nlr_external_csr_has_valid_device_backing(external)
                            && external->device->d_radii && radii == external->device->d_radii;
    const bool use_published_rows = !external && source_rows.usable(args);
    bool radii_uvm_pooled = false;
    double *radii_uvm = borrow_radii ? external->device->d_radii
                         : use_published_rows ? source_rows.radii
                         : nlr_modea_acquire_radii_uvm(radii_uvm_bytes, &radii_uvm_pooled);
    if(!radii_uvm) {
        nlr_stop_no_staging_memory(Spec::loop_name, "the per-active search radii", radii_uvm_bytes);
        return;
    }
    if(!borrow_radii && !use_published_rows) {memcpy(radii_uvm, radii, radii_uvm_bytes);}
    const auto release_radii = [&]() {
        if(!borrow_radii && !use_published_rows) {nlr_modea_release_radii_uvm(radii_uvm, radii_uvm_pooled);}
    };

    /* (2) Host, pre-arena: capture per-call scalar globals into a POD. */
    CallScalars cs = Spec::populate_call_scalars(args);

    /* Arena + freshness (matches sinks/sink_environment_gpu.cc:76,86). The
     * caller is responsible for the args.CellP=NULL-when-no-gas decision;
     * runner does not read All.TotN_gas. */
    GIZMO_GPU_ENSURE_ALL_FRESH();
    gpu_particles_arena_set_site(Spec::loop_name);
    gpu_particles_arena_acquire(args.num_total, args.P, args.CellP);
    struct particle_data *P_gpu    = gpu_particles_arena_P();
    struct gas_cell_data *CellP_gpu = (args.CellP != nullptr)
                                        ? gpu_particles_arena_CellP() : nullptr;

    /* NGL build using pre-arena radii. SIDX cache resolved from spec.
     * Caller-built list (args.external_csr non-null): stage it into gnl shape
     * and skip the build, once it is shown to answer this loop's search. */
    gpu_neighbor_list_t gnl;
    bool gnl_borrowed = false;   /* the caller's device list, read in place: never freed here */
    gpu_spatial_index_t *sidx = nlr_resolve_sidx_cache(Spec::sidx_cache_kind,
                                                       Spec::loop_name);
    if(args.external_csr != nullptr) {
        /* Checked at run time, every call, never diagnostic-gated: a list built
         * for another search hands the kernel a wrong neighbour set, and a row
         * order other than args.active_list applies one particle's sums to
         * another.  On a mismatch: soft bad-stop, release the arena and the
         * staged radii, return before staging or walking.  run_mode_a issues no
         * MPI, so the return cannot desync a peer; the next phase poll drains. */
        const nlr_external_csr *ec = args.external_csr;
        int         csr_code = 0;
        const char *csr_err  = nlr_external_csr_mismatch<Spec>(
            ec, args.active_list, N, radii,
            nlr_effective_neighbor_type_mask(args, Spec::neighbor_type_mask), &csr_code,
            args.active_row_order, args.device_active_list);
        if(csr_err != nullptr) {
            fprintf(stderr, "[neighbor_loop_runner rank=%d caller=%s] external-CSR contract violation: %s\n",
                    ThisTask, Spec::loop_name, csr_err);
            fflush(stderr);
            endrun(csr_code);
            gpu_particles_arena_release();
            release_radii();
            return;
        }
        if(nlr_external_csr_has_valid_device_backing(ec)) {
            gnl = *(ec->device);
            gnl_borrowed = true;
        } else if(!nlr_stage_external_csr_into_gnl(ec, &gnl, Spec::loop_name)) {
            gpu_ngb_list_free(&gnl);
            release_radii();
            gpu_particles_arena_release();
            return;
        }
    } else if(use_published_rows) {
        gpu_ngb_list_build_device_rows(P_gpu, args.num_total, source_rows.ids, source_rows.radii, N,
                                       Spec::search_mode,
                                       (int)nlr_effective_neighbor_type_mask(args, Spec::neighbor_type_mask),
                                       &gnl, sidx, Spec::loop_name, Spec::radius_policy,
                                       nlr_spec_symmetric_j_radius_scale<Spec>());
    } else {
        gpu_ngb_list_build(P_gpu, args.num_total,
                           args.active_list, N,
                           Spec::search_mode,
                           (int)nlr_effective_neighbor_type_mask(args, Spec::neighbor_type_mask),
                           &gnl, sidx,
                           1.0, radii_uvm, nullptr, Spec::loop_name,
                           nlr_spec_symmetric_j_radius_scale<Spec>(),
                           Spec::radius_policy);
    }

    /* A build that ran out of memory or refused its index hands back the empty list,
     * without the row index the kernel reads first, and has already asked for the stop. Release
     * this call's own buffers and return; no MPI has been issued here. */
    if(gnl.d_active == nullptr) {
        release_radii();
        if(!gnl_borrowed) {gpu_ngb_list_free(&gnl);}
        gpu_particles_arena_release();
        return;
    }

    /* Chunk the fat per-active staging so its transient footprint is bounded.
     * K stays at the full N unless (a) the Spec opts into chunked staging (its
     * writeback is disjoint from every pair read -- see the trait contract) AND
     * (b) staging all N rows would exceed the internal per-rank byte cap. The
     * NoScatter / !uses_ghost_writeback conjuncts are defensive backstops (every
     * current Spec is NoScatter; the opt-in trait is the real contract). K
     * degrades to 1 if a single record exceeds the cap. K == N reproduces the
     * unchunked path exactly. */
    const bool chunk_ok =
        nlr_mode_a_chunked_active_staging_v<Spec>()
        && std::is_same<typename Spec::ScatterData, NoScatter>::value
        && !nlr_uses_ghost_writeback_v<Spec>();
    const size_t rec_bytes = sizeof(ActiveData) + sizeof(AccumData);
    int K = N;
    if(chunk_ok && (size_t)N * rec_bytes > NLR_MODE_A_STAGING_BYTES_CAP) {
        size_t k = NLR_MODE_A_STAGING_BYTES_CAP / rec_bytes;
        if(k < 1) { k = 1; }
        if(k < (size_t)N) { K = (int)k; }
    }

    /* Allocate chunk-sized ActiveData[] and AccumData[] arrays, both through
     * non-throwing allocators. On discrete GPUs where SharedSpace migrates via
     * XNACK page faults (e.g. Frontier MI250X), keep d_accums in Device HBM and
     * DMA it into a retained pinned host staging buffer after the pair kernel,
     * avoiding per-call SharedSpace alloc/free and tens of thousands of 4 KB
     * device->host page migrations during OpenMP writeback. Coherent APU/unified
     * hosts (Horizon GB200) and CPU backends keep zero-copy SharedSpace directly. */
    const size_t accum_bytes = (size_t)K * sizeof(AccumData);
    ActiveData *d_actives = (ActiveData *) nlr_active_stage_alloc_bytes((size_t)K * sizeof(ActiveData), "modea_active_data");
    AccumData  *d_accums  = NULL;
    AccumData  *h_accums  = NULL;
    bool use_device_writeback = false;
    bool accum_in_device_hbm = false;
    bool accum_streamed_hbm  = false;
    void *stream_pin_slots[2] = {nullptr, nullptr};
    size_t stream_pin_slot_bytes = 0;
    if constexpr (nlr_spec_has_device_writeback_v<Spec>) {
        static_assert(nlr_spec_writeback_writes_only_own_particle_v<Spec>,
                      "Spec::apply_active_writeback_device requires writeback_writes_only_own_particle = true");
        if(!gizmo_gpu_default_space_is_host() && Spec::device_writeback_enabled(args, N)) {
            use_device_writeback = true;
        }
    }
    if(d_actives != NULL && use_device_writeback) {
        d_accums = (AccumData *) gizmo_gpu_alloc_device(accum_bytes, "modea_accum_data");
        if(d_accums == NULL) {
            /* DeviceSpace HBM pressure: fall back cleanly to host-writeback ladder before stopping. */
            use_device_writeback = false;
        }
    }
    if(d_actives != NULL
       && d_accums == NULL
       && !use_device_writeback
       && !gizmo_gpu_default_space_is_host()
       && !gizmo_gpu_memory_is_host_coherent()) {
        if(accum_bytes <= NLR_MODE_A_PINNED_ACCUM_CAP_BYTES) {
            void *h_pin = nlr_modea_acquire_pinned_accum(accum_bytes);
            if(h_pin != nullptr) {
                AccumData *d_dev = (AccumData *) gizmo_gpu_alloc_device(accum_bytes, "modea_accum_data");
                if(d_dev != nullptr) {
                    d_accums = d_dev;
                    h_accums = (AccumData *) h_pin;
                    accum_in_device_hbm = true;
                } else {
                    nlr_modea_release_pinned_accum(h_pin);
                }
            }
        } else if(gizmo_device_has_room(accum_bytes, 0.75)
                  && gizmo_gpu_copy_staging_get_slots(&stream_pin_slots[0], &stream_pin_slots[1], &stream_pin_slot_bytes)
                  && stream_pin_slot_bytes >= sizeof(AccumData)) {
            /* Large unchunkable active sets (e.g. GradientsSpec under MHD-CG,
             * HydroForceSpec with ghost writeback): keep d_accums in Device HBM
             * and stream D2H via double-buffered 32 MiB pinned staging slots
             * overlapped with OpenMP apply_active_writeback, avoiding SharedSpace
             * XNACK page-migration storms without pinning a full-size host mirror. */
            AccumData *d_dev = (AccumData *) gizmo_gpu_alloc_device(accum_bytes, "modea_accum_data");
            if(d_dev != nullptr) {
                d_accums = d_dev;
                accum_streamed_hbm = true;
            }
        }
    }
    if(d_actives != NULL && !use_device_writeback && !accum_in_device_hbm && !accum_streamed_hbm) {
        d_accums = (AccumData *) nlr_shared_alloc_bytes(accum_bytes, "modea_accum_data");
        h_accums = d_accums;
    }
    if(d_actives == NULL || d_accums == NULL) {
        if(nlr_mode_a_hbm_mirror_trim_if_idle()) {
            if(d_actives == NULL) {
                d_actives = (ActiveData *) nlr_active_stage_alloc_bytes((size_t)K * sizeof(ActiveData), "modea_active_data");
            }
            if(d_actives != NULL && d_accums == NULL) {
                if(use_device_writeback) {
                    d_accums = (AccumData *) gizmo_gpu_alloc_device(accum_bytes, "modea_accum_data");
                } else {
                    d_accums = (AccumData *) nlr_shared_alloc_bytes(accum_bytes, "modea_accum_data");
                    h_accums = d_accums;
                }
            }
        }
    }
    const bool need_host_rows = d_actives && d_accums && !use_device_writeback
        && args.active_row_order && !args.active_list;
    if(need_host_rows) {
        args.active_list = gizmo_hydro_corridor_host_rows_for_csr(
            external, args.active_row_order, Spec::loop_name);
    }
    if(d_actives == NULL || d_accums == NULL || (need_host_rows && !args.active_list)) {
        if(d_accums) {
            if(use_device_writeback) {
                gizmo_gpu_free_device_unfenced(d_accums);
            } else if(accum_in_device_hbm) {
                gizmo_gpu_free_device_unfenced(d_accums);
                nlr_modea_release_pinned_accum(h_accums);
            } else if(accum_streamed_hbm) {
                gizmo_gpu_free_device_unfenced(d_accums);
            } else {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_accums);
            }
        }
        nlr_active_stage_free_unfenced(d_actives);
        release_radii();
        if(!gnl_borrowed) {gpu_ngb_list_free(&gnl);}
        gpu_particles_arena_release();
        if(!need_host_rows) {
            gizmo_request_controlled_stop(7710,
                "run_mode_a: Mode-A per-active staging out of memory (modea_active_data is device-resident, "
                "modea_accum_data is host-visible) -- reduce the active set; note that adding ranks per node "
                "does NOT relieve device memory, since the ranks on a node share it",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return;
    }

    /* Build DeviceContext. Specs that extend Spec::DeviceContext beyond
     * NeighborLoopDeviceContextBase get populate_device_context invoked
     * here; base-only Specs skip the call (trait check). */
    DeviceCtx ctx;
    ctx.P         = P_gpu;
    ctx.CellP     = CellP_gpu;
    ctx.P_write   = P_gpu;
    ctx.num_total = args.num_total;
    ctx.host_only = 0;
    static_assert(std::is_base_of<NeighborLoopDeviceContextBase, DeviceCtx>::value,
                  "Spec::DeviceContext must publicly derive from NeighborLoopDeviceContextBase");
    static_assert(std::is_trivially_copyable<DeviceCtx>::value,
                  "Spec::DeviceContext must be trivially copyable; the runner captures it by value into Kokkos device lambdas");
    if constexpr (nlr_spec_has_extended_device_context_v<Spec>) {
        Spec::populate_device_context(args, ctx);
    }
    NlrDeviceContextCleanupGuard<Spec> _nlr_dctx_cleanup_guard(args, ctx);
    /* A hook that could not stage its buffers has already asked for the stop.
     * Same exit as the staging failure above: release everything this call
     * obtained and return — this function issues no MPI, so the request drains
     * at the caller's next phase poll. The guard releases the hook's buffers. */
    if(ctx.populate_failed) {
        if(use_device_writeback) {
            gizmo_gpu_free_device_unfenced(d_accums);
        } else if(accum_in_device_hbm) {
            gizmo_gpu_free_device_unfenced(d_accums);
            nlr_modea_release_pinned_accum(h_accums);
        } else if(accum_streamed_hbm) {
            gizmo_gpu_free_device_unfenced(d_accums);
        } else {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_accums);
        }
        nlr_active_stage_free_unfenced(d_actives);
        release_radii();
        if(!gnl_borrowed) {gpu_ngb_list_free(&gnl);}
        gpu_particles_arena_release();
        return;
    }

    /* (3)-(4) Chunked stage -> pair-kernel -> writeback. Each chunk [c0, c0+n)
     * stages into chunk-local slots [0,n): CSR rows / radii are read at the
     * absolute active index aa = c0 + kk, results land in d_actives[kk] /
     * d_accums[kk], and the writeback re-applies them to args.active_list[aa]
     * before the next chunk reuses the arrays. d_active/offsets/neighbors are
     * gnl-resident (built once over all N). K == N is a single pass identical
     * to the unchunked path. */
    int     *d_active_idx = gnl.d_active;
    int64_t *offsets      = gnl.offsets;
    int     *neighbors    = gnl.neighbors;

    /* Optional HBM read-only gas mirror when P/CellP live in CUDA coherent system
     * memory (GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY, e.g. Grace-Blackwell NVLink-C2C):
     * streams live local gas [0, n_local_gas) and imported ghost [num_local, num_total)
     * slices into device HBM via Kokkos-portable 16-byte coalesced device copy when
     * active density and pair reuse amortize the copy. Inside a hydro corridor, the
     * backing allocation is reused across gradients -> gradients_iter -> hydro_force
     * and released at gizmo_hydro_corridor_end(); outside a corridor it is freed on
     * scope exit. Pinned via g_nlr_hbm_mirror_in_use for the lifetime of this guard so
     * allocator OOM drains never reclaim an in-use mirror. */
    struct NlrModeAHbmGasMirrorGuard {
        DeviceCtx            &ctx;
        struct particle_data *orig_P;
        struct gas_cell_data *orig_CellP;
        struct particle_data *d_P_hbm     = nullptr;
        struct gas_cell_data *d_CellP_hbm = nullptr;
        bool                  owns_alloc  = false;
        bool                  pinned_use  = false;
        NlrModeAHbmGasMirrorGuard(DeviceCtx &c, struct particle_data *p0, struct gas_cell_data *cp0)
            : ctx(c), orig_P(p0), orig_CellP(cp0) {}
        ~NlrModeAHbmGasMirrorGuard() {
            ctx.P       = orig_P;
            ctx.CellP   = orig_CellP;
            ctx.P_write = orig_P;
            if(owns_alloc) {
                if(d_CellP_hbm || d_P_hbm) {Kokkos::fence("nlr_hbm_mirror_guard_free");}
                if(d_CellP_hbm) {gizmo_gpu_free_device(d_CellP_hbm); d_CellP_hbm = nullptr;}
                if(d_P_hbm)     {gizmo_gpu_free_device(d_P_hbm);     d_P_hbm = nullptr;}
            }
            if(pinned_use) {
                g_nlr_hbm_mirror_in_use--;
                pinned_use = false;
            }
        }
    };
    NlrModeAHbmGasMirrorGuard _nlr_hbm_mirror_guard(ctx, P_gpu, CellP_gpu);
    int mirror_exc = 0;
    if constexpr (nlr_spec_mode_a_hbm_ro_mirror_v<Spec>) {
        constexpr int       NLR_HBM_MIRROR_MIN_ACTIVE = 16384;
        constexpr long long NLR_HBM_MIRROR_MAX_COPY_RATIO = 8;
        constexpr int64_t   NLR_HBM_MIRROR_MIN_PAIRS_PER_COPY = 12;
        if(gizmo_particle_storage_is_host_resident() && P_gpu != nullptr && CellP_gpu != nullptr &&
           args.num_total > 0 && N >= NLR_HBM_MIRROR_MIN_ACTIVE) {
            const int g_loc = ghost_get_num_local();
            const int num_local = (g_loc > 0 && g_loc <= args.num_total) ? g_loc : args.num_total;
            const int n_local_gas = (N_gas > 0) ? ((N_gas < num_local) ? N_gas : num_local) : 0;
            const int n_ghost = args.num_total - num_local;
            const long long n_gas_copy = (long long)n_local_gas + (long long)n_ghost;
            const size_t bytes_p = (size_t)args.num_total * sizeof(struct particle_data);
            const size_t bytes_c = (size_t)args.num_total * sizeof(struct gas_cell_data);
            const size_t need_bytes = bytes_p + bytes_c;
            const bool in_corridor = (gizmo_hydro_corridor_get_mode() != GizmoHydroCorridorMode::UNSET);
            const unsigned long long prov_epoch = ghost_provenance_epoch();
            const bool reuse_cached = in_corridor && (g_nlr_hbm_mirror_in_use == 0) &&
                g_nlr_hbm_mirror_p != nullptr && g_nlr_hbm_mirror_c != nullptr &&
                g_nlr_hbm_mirror_cap_p >= bytes_p && g_nlr_hbm_mirror_cap_c >= bytes_c;
            if(n_gas_copy > 0 &&
               (long long)args.num_total <= n_gas_copy * 4LL &&
               n_gas_copy <= (long long)N * NLR_HBM_MIRROR_MAX_COPY_RATIO &&
               gnl.total_pairs >= (int64_t)n_gas_copy * NLR_HBM_MIRROR_MIN_PAIRS_PER_COPY) {
                /* If non-gas hole [n_local_gas, num_local) is <=10% of gas+ghost,
                 * stream [0, num_total) contiguously (skips 2 reductions & avoids
                 * hole aborts); otherwise validate no active/neighbor falls in the hole
                 * unless using the bounds-checked gas-only corridor external CSR. */
                const bool copy_contiguous = (n_local_gas >= num_local) ||
                    ((n_ghost > 0 || args.num_total <= All.MaxPartGas) &&
                     ((long long)(num_local - n_local_gas) * 10LL <= n_gas_copy));
                const bool corridor_gas_csr = in_corridor && gnl_borrowed &&
                    (Spec::neighbor_type_mask == (1u << 0)) &&
                    (args.external_csr != nullptr) &&
                    (args.external_csr == gizmo_hydro_corridor_external_csr(false));
                int hole_hit = 0;
                try {
                    if(!copy_contiguous && !corridor_gas_csr) {
                        const int lo = n_local_gas, hi = num_local, ntot = args.num_total;
                        int act_hit = 0, ngb_hit = 0;
                        Kokkos::parallel_reduce("nlr_hbm_check_act", Kokkos::RangePolicy<>(0, N),
                            KOKKOS_LAMBDA(const int a, int &bad) {
                                const int idx = d_active_idx[a];
                                if(idx < 0 || idx >= ntot || (idx >= lo && idx < hi)) {bad = 1;}
                            }, Kokkos::Max<int>(act_hit));
                        if(act_hit <= 0 && gnl.total_pairs > 0) {
                            Kokkos::parallel_reduce("nlr_hbm_check_ngb", Kokkos::RangePolicy<int64_t>(0, gnl.total_pairs),
                                KOKKOS_LAMBDA(const int64_t nn, int &bad) {
                                    const int idx = neighbors[nn];
                                    if(idx < 0 || idx >= ntot || (idx >= lo && idx < hi)) {bad = 1;}
                                }, Kokkos::Max<int>(ngb_hit));
                        }
                        /* Kokkos::Max<int> initializes the reducer to INT_MIN, so no-hit reads <= 0. */
                        hole_hit = (act_hit > 0 || ngb_hit > 0) ? 1 : 0;
                    }
                    if(!hole_hit) {
                        struct particle_data *p_dev = nullptr;
                        struct gas_cell_data *c_dev = nullptr;
                        bool own_here = false;
                        if(reuse_cached) {
                            p_dev = g_nlr_hbm_mirror_p;
                            c_dev = g_nlr_hbm_mirror_c;
                        } else {
                            if(g_nlr_hbm_mirror_p != nullptr || g_nlr_hbm_mirror_c != nullptr) {
                                (void) nlr_mode_a_hbm_mirror_trim_if_idle();
                            }
                            /* All staging, CSR, tree, and DeviceContext buffers for this call are
                             * already live; allow up to 75% of remaining free device HBM. */
                            if(gizmo_device_has_room(need_bytes, 0.75)) {
                                p_dev = (struct particle_data *) gizmo_gpu_alloc_device(bytes_p, "nlr_modea_p_hbm");
                                c_dev = p_dev ? (struct gas_cell_data *) gizmo_gpu_alloc_device(bytes_c, "nlr_modea_cellp_hbm") : nullptr;
                                if(p_dev != nullptr && c_dev != nullptr) {
                                    if(in_corridor && g_nlr_hbm_mirror_in_use == 0) {
                                        g_nlr_hbm_mirror_p     = p_dev;
                                        g_nlr_hbm_mirror_c     = c_dev;
                                        g_nlr_hbm_mirror_cap_p = bytes_p;
                                        g_nlr_hbm_mirror_cap_c = bytes_c;
                                        g_nlr_hbm_mirror_meta  = NlrHbmMirrorMeta{};
                                    } else {
                                        own_here = true;
                                    }
                                } else {
                                    if(c_dev) {gizmo_gpu_free_device(c_dev); c_dev = nullptr;}
                                    if(p_dev) {gizmo_gpu_free_device(p_dev); p_dev = nullptr;}
                                }
                            }
                        }
                        if(p_dev != nullptr && c_dev != nullptr) {
                            if(!own_here) {
                                g_nlr_hbm_mirror_in_use++;
                                _nlr_hbm_mirror_guard.pinned_use = true;
                            }
                            _nlr_hbm_mirror_guard.d_P_hbm     = p_dev;
                            _nlr_hbm_mirror_guard.d_CellP_hbm = c_dev;
                            _nlr_hbm_mirror_guard.owns_alloc  = own_here;
                            const bool meta_fresh = reuse_cached &&
                                g_nlr_hbm_mirror_meta.valid &&
                                g_nlr_hbm_mirror_meta.provenance_epoch == prov_epoch &&
                                g_nlr_hbm_mirror_meta.drift_counter == g_global_drift_counter &&
                                g_nlr_hbm_mirror_meta.num_local == num_local &&
                                g_nlr_hbm_mirror_meta.n_local_gas == n_local_gas &&
                                g_nlr_hbm_mirror_meta.num_total == args.num_total &&
                                g_nlr_hbm_mirror_meta.host_p == P_gpu &&
                                g_nlr_hbm_mirror_meta.host_c == CellP_gpu &&
                                (!copy_contiguous || g_nlr_hbm_mirror_meta.copied_contiguous);
                            constexpr ModeAHbmMirrorPatch patch_mode = nlr_spec_mode_a_hbm_mirror_patch_v<Spec>;
                            if(meta_fresh && patch_mode == ModeAHbmMirrorPatch::MhdCgIter) {
#ifdef MHD_CONSTRAINED_GRADIENT
                                if(n_gas_copy > 0) {
                                    Kokkos::parallel_for("nlr_hbm_patch_mhd_cg_iter",
                                        Kokkos::RangePolicy<int>(0, (int)n_gas_copy),
                                        NlrHbmPatchMhdCgIterFunctor{c_dev, CellP_gpu, n_local_gas, num_local});
                                }
#endif
                            } else if(meta_fresh && patch_mode == ModeAHbmMirrorPatch::KeepPCopyCellP) {
                                if(copy_contiguous) {
                                    nlr_stream_copy_hbm(c_dev, CellP_gpu, bytes_c);
                                } else {
                                    if(n_local_gas > 0) {
                                        nlr_stream_copy_hbm(c_dev, CellP_gpu, (size_t)n_local_gas * sizeof(struct gas_cell_data));
                                    }
                                    if(n_ghost > 0) {
                                        nlr_stream_copy_hbm(c_dev + num_local, CellP_gpu + num_local, (size_t)n_ghost * sizeof(struct gas_cell_data));
                                    }
                                }
                            } else {
                                if(copy_contiguous) {
                                    nlr_stream_copy_hbm(p_dev, P_gpu, bytes_p);
                                    nlr_stream_copy_hbm(c_dev, CellP_gpu, bytes_c);
                                } else {
                                    if(n_local_gas > 0) {
                                        nlr_stream_copy_hbm(p_dev, P_gpu, (size_t)n_local_gas * sizeof(struct particle_data));
                                        nlr_stream_copy_hbm(c_dev, CellP_gpu, (size_t)n_local_gas * sizeof(struct gas_cell_data));
                                    }
                                    if(n_ghost > 0) {
                                        nlr_stream_copy_hbm(p_dev + num_local, P_gpu + num_local, (size_t)n_ghost * sizeof(struct particle_data));
                                        nlr_stream_copy_hbm(c_dev + num_local, CellP_gpu + num_local, (size_t)n_ghost * sizeof(struct gas_cell_data));
                                    }
                                }
                                if(!own_here) {
                                    g_nlr_hbm_mirror_meta.valid             = true;
                                    g_nlr_hbm_mirror_meta.provenance_epoch  = prov_epoch;
                                    g_nlr_hbm_mirror_meta.drift_counter     = g_global_drift_counter;
                                    g_nlr_hbm_mirror_meta.num_local         = num_local;
                                    g_nlr_hbm_mirror_meta.n_local_gas       = n_local_gas;
                                    g_nlr_hbm_mirror_meta.num_total         = args.num_total;
                                    g_nlr_hbm_mirror_meta.host_p            = P_gpu;
                                    g_nlr_hbm_mirror_meta.host_c            = CellP_gpu;
                                    g_nlr_hbm_mirror_meta.copied_contiguous = copy_contiguous;
                                }
                            }
                            ctx.P       = p_dev;
                            ctx.CellP   = c_dev;
                            ctx.P_write = P_gpu;
                        }
                    }
                } catch(...) {
                    mirror_exc = 1;
                    try { Kokkos::fence("run_mode_a_mirror_err"); }
                    catch(const std::exception &e) {
                        char fmsg[256];
                        snprintf(fmsg, sizeof(fmsg), "run_mode_a: HBM mirror recovery fence failed: %s", e.what());
                        gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
                    } catch(...) {
                        gizmo_fatal_hard_exit_reviewed(7711, "run_mode_a: HBM mirror recovery fence failed",
                                                       __FILE__, __LINE__, __FUNCTION__);
                    }
                    if(_nlr_hbm_mirror_guard.owns_alloc) {
                        if(_nlr_hbm_mirror_guard.d_CellP_hbm) {
                            gizmo_gpu_free_device_unfenced(_nlr_hbm_mirror_guard.d_CellP_hbm);
                            _nlr_hbm_mirror_guard.d_CellP_hbm = nullptr;
                        }
                        if(_nlr_hbm_mirror_guard.d_P_hbm) {
                            gizmo_gpu_free_device_unfenced(_nlr_hbm_mirror_guard.d_P_hbm);
                            _nlr_hbm_mirror_guard.d_P_hbm = nullptr;
                        }
                        _nlr_hbm_mirror_guard.owns_alloc = false;
                    }
                    ctx.P       = P_gpu;
                    ctx.CellP   = CellP_gpu;
                    ctx.P_write = P_gpu;
                    gizmo_request_controlled_stop(7711, "run_mode_a: HBM mirror validation/copy failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
            }
        }
    }

    /* Team width depends on the Spec, kernel legality clamp, and this dispatch's
     * mean row degree (resolved once here rather than per chunk). */
    using TeamKernel = NlrModeATeamPairKernel<Spec, DeviceCtx>;
    int team_width = 1;
    int probe_exc = mirror_exc;
    if constexpr (nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::TeamRowReduce) {
        if(!probe_exc) {
            try {
                TeamKernel probe{ctx, d_actives, d_accums, offsets, neighbors, nullptr, nullptr, 0, cs};
                team_width = nlr_mode_a_team_width<Spec>(probe, N, gnl.host_count_ready ? gnl.total_pairs : -1);
            } catch(const std::exception &) {
                probe_exc = 1;
                gizmo_request_controlled_stop(7711, "run_mode_a: team_width occupancy query failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
    }

    for(int c0 = 0; !probe_exc && c0 < N; c0 += K) {
        const int n = (N - c0 < K) ? (N - c0) : K;
        bool fuse_stage_pair = nlr_spec_mode_a_stage_pair_inputs_stable_v<Spec>
            && use_device_writeback && gnl_borrowed && !gizmo_gpu_memory_is_host_coherent();
#if defined(KOKKOS_ENABLE_HIP)
        if constexpr (nlr_mode_a_edge_pack_v<Spec>) {
            /* Edge waves can span several rows. Keep their separately staged
             * route whenever the existing edge admission could succeed, without
             * adding a host count/offset projection merely to select fusion. */
            if(Kokkos::HIP::hip_device_prop().warpSize == nlr_edge_wave
               && gnl.host_count_ready
               && (c0 != 0 || n != N || gnl.total_pairs >= nlr_edge_min_edges)) {
                fuse_stage_pair = false;
            }
        }
#endif

        /* Stage ActiveData for [c0, c0+n) into chunk-local [0,n) asynchronously on
         * the default in-order stream; the pair kernel runs immediately after on the
         * same stream and owns the fence + device error check. Catch Kokkos launch/fence
         * exceptions so cleanup and caller-side collective ghost hooks always execute. */
        int launch_exc = 0;
        bool pair_fence_pending = false;
        particle_arena::DevicePhase pair_phase{};
        if constexpr (std::is_same_v<Spec, HydroForceSpec> || std::is_same_v<Spec, GradientsSpec>
#ifdef MHD_CONSTRAINED_GRADIENT
                      || std::is_same_v<Spec, GradientsIterSpec>
#endif
                      ) {
            if(ctx.P == P) {
                using namespace particle_arena;
                FieldMask reads = fields(FG_GEOM) | fields(FG_HYDRO_PRIM) | fields(FG_GRAD)
                    | fields(FG_TIMEBIN) | fields(FG_THERM_COOL);
                FieldMask writes = 0;
                if constexpr (std::is_same_v<Spec, HydroForceSpec>) {
                    reads |= fields(FG_HYDRO_ACCUM);
                    writes |= fields(FG_HYDRO_ACCUM) | fields(FG_TIMEBIN);
                }
#ifdef RADTRANSFER
                reads |= fields(FG_RT);
#endif
                pair_phase = device_begin(reads, writes, Spec::loop_name);
            }
        }
        try {
            /* On small/medium batches (<= NLR_STAGE_INPLACE_MAX_N), write ActiveData in-place
             * (0 B private scratch, avoiding gfx90a HSA_SCRATCH_SINGLE_LIMIT reclaim stalls on
             * tiny-N steps like M13). On large batches (> NLR_STAGE_INPLACE_MAX_N, e.g. 16N CAAR),
             * value-return staging emits coalesced 16-byte global_store_dwordx4 bulk copies
             * instead of uncoalesced 4-byte strided field writes (~1.26 s faster on 16N CAAR). */
            if(!fuse_stage_pair) {
                if constexpr (nlr_spec_has_load_active_into_v<Spec>) {
                    if(n <= NLR_STAGE_INPLACE_MAX_N) {
                        Kokkos::parallel_for("nlr_stage_active_inplace", n, KOKKOS_LAMBDA(int kk) {
                            const int aa = c0 + kk;
                            Spec::load_active_into(d_actives[kk], ctx, aa, d_active_idx[aa],
                                                   radii_uvm[aa], cs);
                        });
                    } else {
                        Kokkos::parallel_for("nlr_stage_active", n, KOKKOS_LAMBDA(int kk) {
                            const int aa = c0 + kk;
                            d_actives[kk] = Spec::load_active(ctx, aa, d_active_idx[aa],
                                                              radii_uvm[aa], cs);
                        });
                    }
                } else {
                    Kokkos::parallel_for("nlr_stage_active", n, KOKKOS_LAMBDA(int kk) {
                        const int aa = c0 + kk;
                        d_actives[kk] = Spec::load_active(ctx, aa, d_active_idx[aa],
                                                          radii_uvm[aa], cs);
                    });
                }

            }

            /* pair-kernel over [c0, c0+n) — generic over Spec.
             *
             * The row-wise assignments use the same physics. The flat form gives one work item
             * per active particle, which then walks its whole CSR row in sequence.
             * The team form gives one team per active particle whose lanes stride
             * the row together and combine through Spec::merge_accum. Which one runs
             * is decided by nlr_mode_a_team_width (structural properties, plus mean row
             * degree on HIP for SYMMETRIC wavefront packing); width 1 selects the flat
             * form via if constexpr, so a width-1 Spec compiles to the flat kernel. */
            {
                const double t_pair_kernel_start = my_second();
                const struct GxMotionTargetSet motion_targets = gx_motion_target_view();
                bool edge_packed = false;
#if defined(KOKKOS_ENABLE_HIP)
                if constexpr (nlr_mode_a_edge_pack_v<Spec>) {
                    /* Optional host-sized edge packing never requests a
                     * device-count projection just to choose its assignment. */
                    if(gnl.host_count_ready && n >= 1 && Kokkos::HIP::hip_device_prop().warpSize == nlr_edge_wave) {
                        int64_t chunk_base_edge = 0;
                        int64_t chunk_edges = gnl.total_pairs;
                        bool bounds_ok = true;
                        if(c0 > 0 || n < N) {
                            /* Chunked dispatch (e.g. GradientsIterSpec): read the two chunk
                             * boundary offsets directly if host-coherent, else via deep_copy. */
                            if(gizmo_gpu_memory_is_host_coherent()) {
                                chunk_base_edge = offsets[c0];
                                chunk_edges = offsets[c0 + n] - chunk_base_edge;
                            } else {
                                Kokkos::DefaultExecutionSpace b_exec;
                                int64_t chunk_end_edge = 0;
                                Kokkos::View<int64_t, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                                    h_beg(&chunk_base_edge), h_end(&chunk_end_edge);
                                Kokkos::View<const int64_t, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                                    d_beg(offsets + c0), d_end(offsets + c0 + n);
                                Kokkos::deep_copy(b_exec, h_beg, d_beg);
                                Kokkos::deep_copy(b_exec, h_end, d_end);
                                b_exec.fence("nlr_edge_chunk_bounds");
                                chunk_edges = chunk_end_edge - chunk_base_edge;
                            }
                            bounds_ok = (chunk_base_edge >= 0 && chunk_edges >= 0);
                        }
                        if(bounds_ok) {
                            const bool edge_defer_fence = nlr_spec_has_device_writeback_v<Spec>
                                && use_device_writeback && gnl_borrowed && !gizmo_gpu_memory_is_host_coherent();
                            edge_packed = nlr_mode_a_launch_edge_packed<Spec>(ctx, d_actives, d_accums,
                                offsets + c0, neighbors, n, chunk_base_edge, chunk_edges, cs,
                                edge_defer_fence, &pair_fence_pending);
                        }
                    }
                }
#endif
                auto flat_kernel = KOKKOS_LAMBDA(int kk) {
                    /* Named here, unconditionally, so that the capture happens outside the
                     * `if constexpr` below: a device lambda may not first-capture a variable
                     * inside one, and a Spec that does not write neighbour motion would
                     * otherwise reach the capture only through the discarded branch. */
                    const struct GxMotionTargetSet &targets = motion_targets;
                    const int aa = c0 + kk;
                    if constexpr (nlr_spec_mode_a_stage_pair_inputs_stable_v<Spec>) {
                        if(fuse_stage_pair) {
                            if constexpr (nlr_spec_has_load_active_into_v<Spec>) {
                                Spec::load_active_into(d_actives[kk], ctx, aa, d_active_idx[aa], radii_uvm[aa], cs);
                            } else {
                                d_actives[kk] = Spec::load_active(ctx, aa, d_active_idx[aa], radii_uvm[aa], cs);
                            }
                        }
                    }
                    Spec::zero_accum(d_accums[kk]);
                    const ActiveData& a = d_actives[kk];
                    ScatterData s{};                     /* NoScatter for ActiveReduceOnly */
                    int64_t start = offsets[aa], end = offsets[aa + 1];
                    for(int64_t nn = start; nn < end; nn++) {
                        int j = neighbors[nn];
                        if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {gx_motion_target_mark(targets, j);}
                        IdentitySidecar id{};            /* NoIdentity */
                        NeighborData nb = Spec::load_neighbor(ctx, j, id, a);
                        Spec::pair_kernel(a, nb, d_accums[kk], s, cs);
                    }
                };

                if constexpr (nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::TeamRowReduce) {
                    if(team_width > 1 && !edge_packed) {
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
                        using PackedKernel = NlrModeAPackedTeamPairKernel<Spec, DeviceCtx>;
                        PackedKernel pfn{ctx, d_actives, d_accums, offsets, neighbors, nullptr, nullptr, c0, n, 1, cs, motion_targets};
                        if(fuse_stage_pair) {pfn.stage_ids = d_active_idx; pfn.stage_radii = radii_uvm;}
                        const int rpw = nlr_mode_a_packed_rows_per_wg<Spec, DeviceCtx>(pfn, team_width);
                        if(rpw > 1) {
                            pfn.rows_per_wg = rpw;
                            const int league = (n + rpw - 1) / rpw;
                            if(fuse_stage_pair) {pair_fence_pending = true;}
                            nlr_mode_a_packed_vec_launch(Spec::loop_name, league, rpw, team_width, pfn, fuse_stage_pair);
                        } else {
                            TeamKernel fn{ctx, d_actives, d_accums, offsets, neighbors, nullptr, nullptr, c0, cs, motion_targets};
                            if(fuse_stage_pair) {fn.stage_ids = d_active_idx; fn.stage_radii = radii_uvm;}
                            if(fuse_stage_pair) {pair_fence_pending = true;}
                            nlr_mode_a_team_launch(Spec::loop_name, n, team_width, fn, fuse_stage_pair);
                        }
#else
                        TeamKernel fn{ctx, d_actives, d_accums, offsets, neighbors, nullptr, nullptr, c0, cs, motion_targets};
                        if(fuse_stage_pair) {fn.stage_ids = d_active_idx; fn.stage_radii = radii_uvm;}
                        nlr_mode_a_team_launch(Spec::loop_name, n, team_width, fn, fuse_stage_pair);
#endif
                    } else if(!edge_packed) {
                        if(fuse_stage_pair) {
                            pair_fence_pending = true;
                            Kokkos::parallel_for(Spec::loop_name, n, flat_kernel);
                            gizmo_gpu_check_launch_error(Spec::loop_name, n);
                        } else {gizmo_gpu_kernel_launch(Spec::loop_name, n, flat_kernel);}
                    }
                } else if(use_device_writeback && gnl_borrowed && !gizmo_gpu_memory_is_host_coherent()) {
                    /* The resident writeback consumes these accumulators on the same
                     * execution stream and drains it before either buffer is reused. */
                    Kokkos::parallel_for(Spec::loop_name, n, flat_kernel);
                    if(gizmo_gpu_check_last_error(Spec::loop_name, n, c0)) {
                        Kokkos::DefaultExecutionSpace().fence("modea_pair_launch_error");
                    }
                } else {
                    gizmo_gpu_kernel_launch(Spec::loop_name, n, flat_kernel);
                }
                cpu_charge_child(CPU_PAIR_KERNEL, timediff(t_pair_kernel_start, my_second()));
            }
        } catch(const std::exception &) {
            launch_exc = 1;
            pair_fence_pending = false;
            try { Kokkos::fence("run_mode_a_launch_err"); }
            catch(const std::exception &e) {
                char fmsg[256];
                snprintf(fmsg, sizeof(fmsg), "run_mode_a: launch recovery fence failed: %s", e.what());
                gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(7711, "run_mode_a: device staging or pair kernel launch failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        /* Invariant when pair_fence_pending: no host acquire on pair_phase field groups
         * occurs between device_end(pair_phase) and modea_dev_wb (or the stop fence below). */
        if(pair_phase.p) {particle_arena::device_end(pair_phase);}
        if(launch_exc || gizmo_controlled_stop_local_reason() != NULL) {
            if(pair_fence_pending) {
                try { Kokkos::fence("nlr_mode_a_pair_deferred_stop"); }
                catch(const std::exception &e) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "run_mode_a: deferred pair stop fence failed: %s", e.what());
                    gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
                }
                pair_fence_pending = false;
            }
            break;
        }
        /* Optional device-direct writeback: Spec consumes d_accums directly in
         * Device HBM (zero D2H) and writes either its own HBM buffers or canonical
         * P_gpu/CellP_gpu. Fences before the next chunk reuses d_accums or cleanup
         * frees d_accums unfenced. */
        if constexpr (nlr_spec_has_device_writeback_v<Spec>) {
            if(use_device_writeback) {
                int dwb_err = 0;
                try {
                    Spec::apply_active_writeback_device(args, d_active_idx + c0, c0, n, d_accums, P_gpu, CellP_gpu);
                    Kokkos::fence("modea_dev_wb");
                    pair_fence_pending = false;
                    if(gizmo_gpu_check_last_error(Spec::loop_name, n, c0)) {
                        dwb_err = 1;
                    }
                } catch(const std::exception &) {
                    dwb_err = 1;
                    pair_fence_pending = false;
                    try { Kokkos::fence("modea_dev_wb_err"); }
                    catch(const std::exception &e) {
                        char fmsg[256];
                        snprintf(fmsg, sizeof(fmsg), "run_mode_a: device writeback recovery fence failed: %s", e.what());
                        gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_request_controlled_stop(7711, "run_mode_a: device writeback kernel failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                if(dwb_err) {break;}
                continue;
            }
        }
        /* On discrete GPUs, DMA d_accums -> pinned host staging once per chunk before
         * OpenMP writeback (or double-buffered 32 MiB D2H tiles overlapped with writeback
         * for large unchunkable active sets); on coherent UVM / host-only, h_accums aliases d_accums. */
        if(accum_streamed_hbm) {
            const size_t tile_max_sz = stream_pin_slot_bytes / sizeof(AccumData);
            const int tile_max = (tile_max_sz > (size_t)INT_MAX) ? INT_MAX : (int)tile_max_sz;
            Kokkos::DefaultExecutionSpace exec;
            GizmoGpuEvent ev[2];
            const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
            if(!have_ev) {ev[0].destroy(); ev[1].destroy();}
            int ev_ok[2] = {0, 0};
            int in_flight[2] = {0, 0};
            int sync_err = 0;
            auto launch_tile_d2h = [&](int tile_off, int tile_cnt, int slot) {
                const size_t copy_bytes = (size_t)tile_cnt * sizeof(AccumData);
                try {
                    Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                        h_v((char *)stream_pin_slots[slot], copy_bytes);
                    Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                        d_v((const char *)(d_accums + tile_off), copy_bytes);
                    Kokkos::deep_copy(exec, h_v, d_v);
                } catch(const std::exception &) {
                    sync_err = 1;
                    return;
                }
                ev_ok[slot] = (have_ev && ev[slot].record(exec) == 0) ? 1 : 0;
                if(!ev_ok[slot]) {
                    try { exec.fence("modea_stream_rec_fb"); }
                    catch(const std::exception &) { sync_err = 1; return; }
                }
                in_flight[slot] = 1;
            };
            if(n > 0) {
                const int first_cnt = (n < tile_max) ? n : tile_max;
                launch_tile_d2h(0, first_cnt, 0);
                int slot = 0;
                for(int tile_off = 0; tile_off < n && !sync_err; tile_off += tile_max) {
                    const int tile_cnt = (n - tile_off < tile_max) ? (n - tile_off) : tile_max;
                    const int next_off = tile_off + tile_cnt;
                    const int next_slot = slot ^ 1;
                    if(next_off < n) {
                        const int next_cnt = (n - next_off < tile_max) ? (n - next_off) : tile_max;
                        launch_tile_d2h(next_off, next_cnt, next_slot);
                    }
                    if(sync_err) {break;}
                    if(in_flight[slot]) {
                        if(ev_ok[slot]) {
                            if(ev[slot].synchronize() != 0) {sync_err = 1; break;}
                        } else {
                            try { exec.fence("modea_stream_wait"); }
                            catch(const std::exception &) { sync_err = 1; break; }
                        }
                        in_flight[slot] = 0;
                        ev_ok[slot] = 0;
                    }
                    nlr_apply_active_writebacks<Spec>(args, c0 + tile_off, tile_cnt, (const AccumData *)stream_pin_slots[slot]);
                    slot = next_slot;
                }
            }
            if(have_ev) {
                for(int s = 0; s < 2; s++) {
                    if(!sync_err && in_flight[s] && ev_ok[s] && ev[s].synchronize() != 0) {sync_err = 1;}
                }
                ev[0].destroy(); ev[1].destroy();
            } else if(!sync_err && (in_flight[0] || in_flight[1])) {
                try { exec.fence("modea_stream_done"); }
                catch(const std::exception &) { sync_err = 1; }
            }
            if(sync_err) {
                try { exec.fence("modea_stream_err"); }
                catch(const std::exception &e) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "run_mode_a: streamed D2H recovery fence failed: %s", e.what());
                    gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
                }
                gizmo_request_controlled_stop(7711, "run_mode_a: streamed D2H transfer failed",
                                              __FILE__, __LINE__, __FUNCTION__);
                break;
            }
        } else {
            if(accum_in_device_hbm) {
                const size_t copy_bytes = (size_t)n * sizeof(AccumData);
                Kokkos::DefaultExecutionSpace exec;
                int pin_err = 0;
                try {
                    Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v((char *)h_accums, copy_bytes);
                    Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v((const char *)d_accums, copy_bytes);
                    Kokkos::deep_copy(exec, h_v, d_v);
                    exec.fence("modea_accum_dl");
                } catch(const std::exception &) {
                    pin_err = 1;
                    try { exec.fence("modea_accum_dl_err"); }
                    catch(const std::exception &e) {
                        char fmsg[256];
                        snprintf(fmsg, sizeof(fmsg), "run_mode_a: pinned D2H recovery fence failed: %s", e.what());
                        gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_request_controlled_stop(7711, "run_mode_a: pinned D2H transfer failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                if(pin_err) {break;}
            }

            /* (4) host writeback for [c0, c0+n) before the next chunk reuses arrays. */
            nlr_apply_active_writebacks<Spec>(args, c0, n, h_accums);
        }
    }


    /* Cleanup. Pair kernel, optional accum DMA, and deferred edge-pack device writeback
     * have all fenced on the default execution space (via pair fence, modea_dev_wb, or
     * nlr_edge_pack_deferred_stop), so d_accums / d_actives release unfenced. */
    if(use_device_writeback) {
        gizmo_gpu_free_device_unfenced(d_accums);
    } else if(accum_in_device_hbm) {
        gizmo_gpu_free_device_unfenced(d_accums);
        nlr_modea_release_pinned_accum(h_accums);
    } else if(accum_streamed_hbm) {
        gizmo_gpu_free_device_unfenced(d_accums);
    } else {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_accums);
    }
    nlr_active_stage_free_unfenced(d_actives);
    release_radii();
    if(!gnl_borrowed) {gpu_ngb_list_free(&gnl);}
    gpu_particles_arena_mark_clean_after_scatter(Spec::loop_name);
}

/* ============================================================================
 * SFINAE: detect optional Spec::modeb_threshold_sum / _max constexpr.
 * If absent, fall back to caller-supplied default.
 * ========================================================================== */

template <typename Spec, typename = void>
struct nlr_has_threshold_sum : std::false_type {};
template <typename Spec>
struct nlr_has_threshold_sum<Spec, decltype((void)Spec::modeb_threshold_sum)>
    : std::true_type {};

template <typename Spec, typename = void>
struct nlr_has_threshold_max : std::false_type {};
template <typename Spec>
struct nlr_has_threshold_max<Spec, decltype((void)Spec::modeb_threshold_max)>
    : std::true_type {};

template <typename Spec, typename = void>
struct nlr_has_threshold_discrete_per_rank_avg : std::false_type {};
template <typename Spec>
struct nlr_has_threshold_discrete_per_rank_avg<Spec, decltype((void)Spec::modeb_threshold_discrete_per_rank_avg)>
    : std::true_type {};

template <typename Spec, typename = void>
struct nlr_has_threshold_discrete_per_rank_max : std::false_type {};
template <typename Spec>
struct nlr_has_threshold_discrete_per_rank_max<Spec, decltype((void)Spec::modeb_threshold_discrete_per_rank_max)>
    : std::true_type {};

template <typename Spec>
static int nlr_spec_threshold_sum(int fallback) {
    if constexpr (nlr_has_threshold_sum<Spec>::value) {
        return (int)Spec::modeb_threshold_sum;
    } else if constexpr (nlr_has_threshold_discrete_per_rank_avg<Spec>::value) {
        if(nlr_mode_d_discrete_hbm()) {
            const long long sum = (long long)Spec::modeb_threshold_discrete_per_rank_avg * (long long)NTask;
            return (sum > INT_MAX) ? INT_MAX : (int)sum;
        }
        return fallback;
    } else {
        return fallback;
    }
}
template <typename Spec>
static int nlr_spec_threshold_max(int fallback) {
    if constexpr (nlr_has_threshold_max<Spec>::value) {
        return (int)Spec::modeb_threshold_max;
    } else if constexpr (nlr_has_threshold_discrete_per_rank_max<Spec>::value) {
        if(nlr_mode_d_discrete_hbm()) {
            return (int)Spec::modeb_threshold_discrete_per_rank_max;
        }
        return fallback;
    } else {
        return fallback;
    }
}

/* The adaptive A/B/D rule, one definition.  Mode B by the Mode-B rule
 * (parameterfile NeighborLoopModeBThreshold{Sum,Max}, else the Spec's
 * modeb_threshold_{sum,max}, else the default for its search mode).  Otherwise Mode D when the loop can
 * be answered by the fused device walk, some rank has work, and both counts
 * meet the Mode-D lower bounds; a summed count below its bound gives Mode A.  Collective inputs, so every
 * rank answers alike.  Nothing here touches Mode D's state: a call answered by
 * A or B pays nothing for D.
 *
 * A call that meets the Mode-D summed bound but whose busiest rank has fewer actives than Mode D's per-rank bound
 * (nlr_mode_d_feeds_device) goes to Mode B, unless Mode B is switched off. */
/* Whether the parameter file leaves Mode B on for this loop: a threshold of 0 switches it off. */
template <typename Spec>
static bool nlr_mode_b_switched_on(void)
{
    int default_sum, default_max;
    nlr_default_modeb_thresholds(Spec::search_mode, &default_sum, &default_max);
    return gizmo_nlr_modeb_threshold_sum_for(nullptr, nlr_spec_threshold_sum<Spec>(default_sum)) > 0 &&
           gizmo_nlr_modeb_threshold_max_for(nullptr, nlr_spec_threshold_max<Spec>(default_max)) > 0;
}

/* Treat the entry vote as one MPI element so the reduction callback always
 * receives complete records, even if MPI splits a reduction. */
struct NlrEntryCountReduction {
    MPI_Datatype pair = MPI_DATATYPE_NULL;
    MPI_Op op = MPI_OP_NULL;
};

static void nlr_entry_counts_reduce(void *in, void *inout, int *len, MPI_Datatype *)
{
    const auto *a = static_cast<const long long *>(in);
    auto *b = static_cast<long long *>(inout);
    for(int k = 0; k < *len; k++, a += 4, b += 4) {
        b[0] += a[0];
        for(int f = 1; f < 4; ++f) {b[f] = std::max(b[f], a[f]);}
    }
}

static int nlr_entry_counts_release(MPI_Comm, int, void *value, void *)
{
    auto &r = *static_cast<NlrEntryCountReduction *>(value);
    const int op_status = MPI_Op_free(&r.op);
    const int type_status = MPI_Type_free(&r.pair);
    return op_status == MPI_SUCCESS ? type_status : op_status;
}

static void nlr_entry_counts(int local, long long (&global)[4])
{
    static NlrEntryCountReduction reduction;
    static const bool registered = [] {
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        int key = MPI_KEYVAL_INVALID;
        return initialized && !finalized &&
               MPI_Type_contiguous(4, MPI_LONG_LONG, &reduction.pair) == MPI_SUCCESS &&
               MPI_Type_commit(&reduction.pair) == MPI_SUCCESS &&
               MPI_Op_create(nlr_entry_counts_reduce, 1, &reduction.op) == MPI_SUCCESS &&
               MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, nlr_entry_counts_release, &key, nullptr) == MPI_SUCCESS &&
               MPI_Comm_set_attr(MPI_COMM_SELF, key, &reduction) == MPI_SUCCESS &&
               MPI_Comm_free_keyval(&key) == MPI_SUCCESS;
    }();
    if(!registered || reduction.op == MPI_OP_NULL) {
        gizmo_fatal_hard_exit_reviewed(90002004, "neighbor-loop entry reduction outside its MPI lifetime or registration failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    const bool in_place = gizmo_particle_storage_device_reads_in_place() && !gizmo_gpu_default_space_is_host();
    const long long mine[4] = {local, local, nlr_mode_d_rank_bound(), in_place ? 0 : 1};
    MPI_Allreduce(mine, global, 1, reduction.pair, reduction.op, MPI_COMM_WORLD);
}

/* The one-subgroup iteration vote: sum of remaining slots, maximum of a
 * scheduling value (rank activity or encoded next epoch), maximum stop flag/code. */
static void nlr_count_triple_reduce(void *in, void *inout, int *len, MPI_Datatype *)
{
    const long long *a = (const long long *) in;
    long long *b = (long long *) inout;
    for(int k = 0; k < *len; k++, a += 3, b += 3) {b[0] += a[0]; if(a[1] > b[1]) {b[1] = a[1];} if(a[2] > b[2]) {b[2] = a[2];}}
}
static MPI_Datatype nlr_count_triple_type(void)
{
    static MPI_Datatype t = MPI_DATATYPE_NULL;
    if(t == MPI_DATATYPE_NULL) {MPI_Type_contiguous(3, MPI_LONG_LONG, &t); MPI_Type_commit(&t);}
    return t;
}
static MPI_Op nlr_count_triple_op(void)
{
    static MPI_Op op = MPI_OP_NULL;
    if(op == MPI_OP_NULL) {MPI_Op_create(nlr_count_triple_reduce, 1, &op);}
    return op;
}

/* The local placement-dependent bound, raised to at least one device batch.
 * Dispatch reduces it with MPI_MAX alongside the busiest rank's active count. */
int nlr_mode_d_rank_bound(void)
{
    int threshold_max = 0;
    gizmo_nlr_moded_thresholds(nullptr, &threshold_max);
    const int one_batch = nlr_mode_d_min_actives_per_rank();
    return (threshold_max > one_batch) ? threshold_max : one_batch;
}
static bool nlr_mode_d_feeds_device(int max_active, int agreed_d_rank_bound)
{
    return max_active >= agreed_d_rank_bound;
}
/* Separate continuation floor once Mode D has already paid admission: on discrete HBM GPUs
 * with NeighborLoopModeDThresholdMax unset, keep iter 1..k on GPU down to MODE_D_DEFAULT_CONT_RANK_BOUND
 * before handing off a tiny tail to Mode B. */
static int nlr_mode_d_cont_rank_bound(void)
{
    if(nlr_host_all_ptr()->NeighborLoopModeDThresholdMax == -1 && nlr_mode_d_discrete_hbm()) {
        return std::max(MODE_D_DEFAULT_CONT_RANK_BOUND, nlr_mode_d_min_actives_per_rank());
    }
    return nlr_mode_d_rank_bound();
}

template <typename Spec>
NlrMode nlr_select_mode(long long sum_active, int max_active, int agreed_d_rank_bound)
{
    int default_sum, default_max;
    nlr_default_modeb_thresholds(Spec::search_mode, &default_sum, &default_max);
    if(nlr_mode_b_rule(sum_active, max_active, nlr_spec_threshold_sum<Spec>(default_sum), nlr_spec_threshold_max<Spec>(default_max))) {
        return NlrMode::B;
    }
    if constexpr (nlr_spec_mode_d_eligible_v<Spec>) {
        int TDS = 0;
        gizmo_nlr_moded_thresholds(&TDS, nullptr);
        if(sum_active > 0 && sum_active >= TDS) {
            if(nlr_mode_d_feeds_device(max_active, agreed_d_rank_bound)) {return NlrMode::D;}
            /* Busiest rank below Mode D's per-rank bound: Mode B, unless the parameter file has
             * switched Mode B off, in which case the call keeps its usual path. */
            if(nlr_mode_b_switched_on<Spec>()) {return NlrMode::B;}
        }
    }
    return NlrMode::A;
}

/* ============================================================================
 * SFINAE: detect optional Spec::uses_* lifecycle traits (default false) and
 * dispatch to the corresponding hook methods (default no-op). Two channels:
 *
 *   detector  : audit/debug — catches illegal kernel writes to imported
 *               ghosts. Trait `uses_ghost_write_detector`.
 *   writeback : physics state propagation — pre-kernel ghost-state snapshot
 *               + post-kernel reverse-comm of any j-side writes. Trait
 *               `uses_ghost_writeback`. Spec body is the per-flag #ifdef
 *               union of all enabled physics-flag writebacks.
 *
 * Each hook is gated on (a) the trait being true AND (b) whether the chosen
 * path imports ghosts (per-Spec audit decided imported-ghost-only for these
 * hooks; future Specs may differ).
 * ========================================================================== */

/* Trait detection: Spec::uses_ghost_write_detector / _ghost_writeback.
 * Absent ⇒ false. */
template <typename Spec, typename = void>
struct nlr_has_uses_ghost_write_detector : std::false_type {};
template <typename Spec>
struct nlr_has_uses_ghost_write_detector<Spec, decltype((void)Spec::uses_ghost_write_detector)>
    : std::true_type {};

template <typename Spec, typename = void>
struct nlr_has_uses_ghost_writeback : std::false_type {};
template <typename Spec>
struct nlr_has_uses_ghost_writeback<Spec, decltype((void)Spec::uses_ghost_writeback)>
    : std::true_type {};

template <typename Spec> static constexpr bool nlr_uses_ghost_write_detector_v() {
    if constexpr (nlr_has_uses_ghost_write_detector<Spec>::value) {
        return Spec::uses_ghost_write_detector;
    } else { return false; }
}
template <typename Spec> static constexpr bool nlr_uses_ghost_writeback_v() {
    if constexpr (nlr_has_uses_ghost_writeback<Spec>::value) {
        return Spec::uses_ghost_writeback;
    } else { return false; }
}

/* Hook-method detection: Spec::ghost_write_detector_begin etc. Absent ⇒
 * runner skips the call (compile-time short-circuit; no runtime cost). */
template <typename Spec, typename = void>
struct nlr_has_hook_gwd_begin : std::false_type {};
template <typename Spec>
struct nlr_has_hook_gwd_begin<Spec,
    decltype(Spec::ghost_write_detector_begin(std::declval<const neighbor_loop_args&>(),
                                              std::declval<const NeighborLoopPlan&>()))>
    : std::true_type {};

template <typename Spec, typename = void>
struct nlr_has_hook_gwd_end : std::false_type {};
template <typename Spec>
struct nlr_has_hook_gwd_end<Spec,
    decltype(Spec::ghost_write_detector_end(std::declval<const neighbor_loop_args&>(),
                                             std::declval<const NeighborLoopPlan&>()))>
    : std::true_type {};

template <typename Spec, typename = void>
struct nlr_has_hook_gwb_begin : std::false_type {};
template <typename Spec>
struct nlr_has_hook_gwb_begin<Spec,
    decltype(Spec::ghost_writeback_begin(std::declval<const neighbor_loop_args&>(),
                                         std::declval<const NeighborLoopPlan&>()))>
    : std::true_type {};

template <typename Spec, typename = void>
struct nlr_has_hook_gwb_end : std::false_type {};
template <typename Spec>
struct nlr_has_hook_gwb_end<Spec,
    decltype(Spec::ghost_writeback_end(std::declval<const neighbor_loop_args&>(),
                                       std::declval<const NeighborLoopPlan&>()))>
    : std::true_type {};

/* Optional label override: Spec::ghost_write_detector_name. Absent ⇒ runner
 * default labels the detector with Spec::loop_name. Used for the two
 * sink_env Specs whose detector labels predate the runner-template loop_name
 * convention and need to be preserved. */
template <typename Spec, typename = void>
struct nlr_has_ghost_write_detector_name : std::false_type {};
template <typename Spec>
struct nlr_has_ghost_write_detector_name<Spec, decltype((void)Spec::ghost_write_detector_name)>
    : std::true_type {};

template <typename Spec>
static constexpr const char *nlr_ghost_write_detector_name()
{
    if constexpr (nlr_has_ghost_write_detector_name<Spec>::value) {
        return Spec::ghost_write_detector_name;
    } else {
        return Spec::loop_name;
    }
}

/* Dispatch wrappers. Each gates on:
 *   (a) `uses_*` trait true (Spec opted in)
 *   (b) `nlr_path_uses_imported_ghosts(plan.path)` — for SinkEnv1Spec these
 *        hooks are imported-ghost-only. The path gate
 *        IS the policy; the hook trait is the Spec opt-in.
 *   (c) hook method exists (SFINAE) — present ⇒ Spec custom hook fires;
 *        absent ⇒ runner default fires (::ghost_write_detector_begin(name)
 *        / ::ghost_write_detector_end()). The dispatcher enforces that
 *        begin/end hook presence is symmetric: defining begin without end
 *        (or vice versa) is a compile error, not a half-default. */

template <typename Spec>
static void nlr_dispatch_ghost_write_detector_begin(const neighbor_loop_args& args,
                                                    const NeighborLoopPlan& plan)
{
    if constexpr (nlr_uses_ghost_write_detector_v<Spec>()) {
        static_assert(nlr_has_hook_gwd_begin<Spec>::value == nlr_has_hook_gwd_end<Spec>::value,
                      "Spec must define both ghost_write_detector_begin/end or neither");
        if(nlr_path_uses_imported_ghosts(plan.path)) {
            if constexpr (nlr_has_hook_gwd_begin<Spec>::value) {
                Spec::ghost_write_detector_begin(args, plan);
            } else {
                ::ghost_write_detector_begin(nlr_ghost_write_detector_name<Spec>());
            }
        }
    }
}
template <typename Spec>
static void nlr_dispatch_ghost_write_detector_end(const neighbor_loop_args& args,
                                                  const NeighborLoopPlan& plan)
{
    if constexpr (nlr_uses_ghost_write_detector_v<Spec>()) {
        static_assert(nlr_has_hook_gwd_begin<Spec>::value == nlr_has_hook_gwd_end<Spec>::value,
                      "Spec must define both ghost_write_detector_begin/end or neither");
        if(nlr_path_uses_imported_ghosts(plan.path)) {
            if constexpr (nlr_has_hook_gwd_end<Spec>::value) {
                Spec::ghost_write_detector_end(args, plan);
            } else {
                ::ghost_write_detector_end();
            }
        }
    }
}
template <typename Spec>
static void nlr_dispatch_ghost_writeback_begin(const neighbor_loop_args& args,
                                               const NeighborLoopPlan& plan)
{
    if constexpr (nlr_uses_ghost_writeback_v<Spec>()) {
        if(nlr_path_uses_imported_ghosts(plan.path)) {
            if constexpr (nlr_has_hook_gwb_begin<Spec>::value) {
                Spec::ghost_writeback_begin(args, plan);
            }
        }
    }
}
template <typename Spec>
static void nlr_dispatch_ghost_writeback_end(const neighbor_loop_args& args,
                                             const NeighborLoopPlan& plan)
{
    if constexpr (nlr_uses_ghost_writeback_v<Spec>()) {
        if(nlr_path_uses_imported_ghosts(plan.path)) {
            if constexpr (nlr_has_hook_gwb_end<Spec>::value) {
                gx_motion_target_set_armed(nlr_spec_writes_neighbour_motion_v<Spec> ? 1 : 0);
                Spec::ghost_writeback_end(args, plan);
                gx_motion_target_set_armed(0);
            }
        }
    }
}
/* ============================================================================
 * Public entry: run_neighbor_loop<Spec>
 * ========================================================================== */

/* ============================================================================
 * Mode D call admission: what a device-resident call holds, and the one owner of it.
 *
 * A Mode D call needs storage for its whole pipeline -- the queries it asks, its export decision, the
 * envelopes it packs, the replies it gets back, the messages it receives -- and every piece is sized from
 * quantities known before the call starts: the actives on this rank, the task count, the top-level leaves and
 * the communication chunk.  So it is decided and allocated before any work, and the call either has every
 * piece or is not a Mode D call: nothing on the exchange's path is allocated or declined in the middle of an
 * exchange, where one rank stopping would leave its peers waiting.
 *
 * One piece may grow after admission: the round arena, which holds what one round sends.  Admission gives it
 * room for one worst-case active; once a call has counted what its actives actually send, it tries to grow
 * the arena to that.  A growth refused keeps the arena as it was and the call simply runs more rounds --
 * every rank reconciles round counts at the round's end anyway -- so it changes neither the answer nor any
 * rank's path.
 *
 * Allocating is the test.  The device storage a call gives back is kept, at its high water, for the next call
 * (allocating and freeing it every call cost ~1 ms of a ~30 ms density call) and released with the tree, which
 * bounds what is kept to one tree's calls; the page-locked host staging is one fixed ring held for the run,
 * because pinning costs far too much to repeat per call (gx_mode_d_staging_acquire).  One task holds none of it:
 * the single-rank path keeps its own.
 * ========================================================================== */

/* The share of the device's free memory a lease may take: the rest stays for what the call
 * still allocates while it runs, so admission can never leave the call's own later
 * allocations to fail in the middle of an exchange. */
static constexpr double MODE_D_DEVICE_FREE_FRACTION = 0.8;

/* The sizes a Mode D call's storage is built from.  Every product is checked in 64-bit arithmetic before it is
 * used. */
struct ModeDWorkspacePlan {
    long long envelopes_per_round;           /* E: query envelopes one round may carry, the chunk / (query + reply) */
    long long worst_envelopes_per_active;    /* the most one active can need: a run per peer plus its node lists */
    long long arena_capacity_limit;          /* the most envelopes the round arena may ever hold: E, within the index range */
    long long arena_min_envelopes;           /* the arena at admission: room for one worst-case active */
    long long segment_records;               /* S: records of one staging message, either kind */
    long long device_bytes;                  /* device bytes required for the lease */
    long long iteration_actives;             /* actives whose iteration state the call keeps on the device (0: the host keeps it) */
    long long scratch_bytes;                 /* one active's iteration scratch */
    long long iteration_subgroups;           /* the subgroups of a call iterating on the device (one live count each) */
};

/* a * b, or -1 when either is negative or the product leaves 64 bits. */
static long long mode_d_checked_product(long long a, long long b)
{
    if(a < 0 || b < 0) {return -1;}
    if(a != 0 && b > LLONG_MAX / a) {return -1;}
    return a * b;
}
/* a + b, or -1 when either is negative or the sum leaves 64 bits. */
static long long mode_d_checked_sum(long long a, long long b)
{
    if(a < 0 || b < 0 || b > LLONG_MAX - a) {return -1;}
    return a + b;
}

/* The most envelopes one active can need: it can open every remote top leaf, and each peer's
 * leaves go out in node lists of NODELISTLENGTH -- so the sum over the other tasks of their top
 * leaves, chunked.  Local top leaves send nothing, so on one task this is zero.  O(NTopleaves),
 * paid only by a call that reaches Mode D's admission.  -1 when its O(NTask) tally cannot be had. */
static long long mode_d_worst_envelopes_per_active(void)
{
    if(NTask <= 1 || NTopleaves <= 0) {return 0;}
    static int s_cached_ntask = -1, s_cached_ntopleaves = -1;
    static uint64_t s_cached_dt_epoch = 0;
    static long long s_cached_worst = -1;
    const uint64_t dt_epoch = gpu_peano_walk_domain_task_epoch();
    if(s_cached_worst >= 0 && s_cached_ntask == NTask && s_cached_ntopleaves == NTopleaves && s_cached_dt_epoch == dt_epoch) {
        return s_cached_worst;
    }
    std::vector<long long> leaves_of_task;
    try {leaves_of_task.assign((size_t) NTask, 0);} catch(const std::bad_alloc &) {return -1;}
    for(int i = 0; i < NTopleaves; i++) {
        const int t = DomainTask[i];
        if(t >= 0 && t < NTask && t != ThisTask) {leaves_of_task[(size_t) t]++;}
    }
    long long worst = 0;
    for(int t = 0; t < NTask; t++) {worst += (leaves_of_task[(size_t) t] + NODELISTLENGTH - 1) / NODELISTLENGTH;}
    s_cached_ntask = NTask; s_cached_ntopleaves = NTopleaves; s_cached_dt_epoch = dt_epoch; s_cached_worst = worst;
    return worst;
}

/* Every message a Mode D call posts is one staging message at most, so MPI's int byte count always holds it. */
static_assert(GX_MODE_D_STAGING_SLAB_BYTES_COHERENT / 4 <= (size_t) INT_MAX,
              "a Mode D staging message must fit one MPI byte count");

/* The round arena: what one round holds per envelope or per record, carved out of one allocation for a capacity of
 * C envelopes.  A round's records number at most NODELISTLENGTH per envelope it may send, since an active's envelope
 * bound is never below its node count over NODELISTLENGTH.  What a round holds per ACTIVE (its run list) is a lease
 * row sized by the call's actives: a round may hold many actives that export nothing. */
static constexpr int MODE_D_ARENA_ROWS = 7;
struct ModeDRoundArena {
    long long          capacity = 0;   /* C */
    char              *base = nullptr;
    long long          bytes = 0;
    ModeDExportRecord *records = nullptr, *records_spare = nullptr;   /* [NODELISTLENGTH C]: the round's records and the sort's other half */
    int               *scan = nullptr;                                /* [NODELISTLENGTH C]: the sort's scan, and each record's run start */
    int               *first_record = nullptr;                        /* [C]: where each envelope's records start */
    void              *envelopes = nullptr;                           /* [C]: the queries this round sends, in send order */
    int               *envelope_of = nullptr;                         /* [NODELISTLENGTH C]: the envelope each sorted record goes in */
    void              *replies = nullptr;                             /* [C]: the answers to this round's queries, in send order */
};
/* The arena's row offsets for capacity c, and its total; -1 when a size leaves 64 bits. */
static long long mode_d_arena_layout(long long c, size_t query_bytes, size_t reply_bytes, long long offset[MODE_D_ARENA_ROWS])
{
    const long long rec = mode_d_checked_product(NODELISTLENGTH, c);
    const long long size[MODE_D_ARENA_ROWS] = {
        mode_d_checked_product(rec, (long long) sizeof(ModeDExportRecord)), mode_d_checked_product(rec, (long long) sizeof(ModeDExportRecord)),
        mode_d_checked_product(rec, (long long) sizeof(int)), mode_d_checked_product(c, (long long) sizeof(int)),
        mode_d_checked_product(c, (long long) query_bytes),
        mode_d_checked_product(rec, (long long) sizeof(int)),
        mode_d_checked_product(c, (long long) reply_bytes)};
    long long total = 0;
    for(int k = 0; k < MODE_D_ARENA_ROWS; k++) {
        if(size[k] < 0) {return -1;}
        total = ((total + 63) / 64) * 64;
        offset[k] = total;
        total = mode_d_checked_sum(total, size[k]);
        if(total < 0) {return -1;}
    }
    return total;
}

/* One device buffer of a lease: where it is kept, how many bytes, and its memory-ledger label. */
struct ModeDLeaseBuffer { void **slot; long long bytes; const char *label; };
static constexpr int MODE_D_LEASE_BUFFERS = 23;
static constexpr int MODE_D_LEASE_GROUP_ROW = 19;   /* the first of the received batches' rows: queries 0, replies 0, queries 1, replies 1 */
/* The round's small device record: [0] range end, [1] [2] its record span, then two ints the sort and the cut keep on
 * the device -- a radix pass's split point and the envelope count -- each in one long long slot. */
enum {MODE_D_ROUND_END = 0, MODE_D_ROUND_FIRST_RECORD, MODE_D_ROUND_LAST_RECORD, MODE_D_ROUND_SPLIT, MODE_D_ROUND_ENVELOPES,
      MODE_D_ROUND_TOTAL_BOUND, MODE_D_ROUND_TOTAL_RECORDS, MODE_D_ROUND_INFO};   /* the last two: the export count's totals, read together */
/* The flags a call raises on the device and reads once per round. */
enum {MODE_D_FLAG_WALK = 0, MODE_D_FLAG_FILL, MODE_D_FLAG_MERGE, MODE_D_FLAGS};
static constexpr int MODE_D_ROUND_HOST_INTS = 1 + MODE_D_FLAGS; /* peer counts plus flags */

/* The device storage the last calls gave back, kept for the next: each lease buffer by its row in the lease's table,
 * and the round arena as raw bytes (its rows are laid out again for the call that takes it, whose record sizes may
 * differ).  Released with the tree and at shutdown (nlr_mode_d_packet_workspace_release). */
struct ModeDLeasePool {
    void      *row[MODE_D_LEASE_BUFFERS] = {nullptr};
    long long  row_bytes[MODE_D_LEASE_BUFFERS] = {0};
    char      *arena = nullptr;
    long long  arena_bytes = 0;
};
static ModeDLeasePool g_mode_d_lease_pool;
/* The LET windows and Mode D exchanges are used serially. Retain the control
 * buffers across leases as well, so a dispatch only clears counts/requests. */
static ModeDWindowExchange g_mode_d_window_exchange;

/* Keep the drained MPI ring at a stable device address between leases for GTL's IPC registrations. */
struct ModeDDeviceRingCache {
    char *base = nullptr;
    size_t bytes = 0;
    bool in_use = false;
};
static ModeDDeviceRingCache g_mode_d_device_ring;

/* One pinned round metadata record per rank. A lease borrows it until
 * its producer and copy queues have drained. */
static void *g_mode_d_round_metadata = nullptr;
static size_t g_mode_d_round_metadata_bytes = 0;
static bool g_mode_d_round_metadata_in_use = false;

/* Fixed-address pinned staging for intra-node Mode-D window slices on Cray MPICH discrete GPUs
 * (assumes MPICH_GPU_IPC_ENABLED=0, matching try_device() below). Two GIZMO_LET_WINDOW_BYTES
 * buffers (send/recv, 128 MiB/rank) retain stable virtual addresses for Cray MPICH XPMEM
 * registration caches until shutdown; query and reply traffic never overlap within a slice. */
struct ModeDPinnedWindowCache {
    char *send = nullptr;
    char *recv = nullptr;
    size_t slot_bytes = 0;
    bool in_use = false;
    bool init_tried = false;
};
static ModeDPinnedWindowCache g_mode_d_pin_windows;

static bool mode_d_use_intranode_pin(void)
{
#if defined(CRAY_MPICH_VERSION)
    return !gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent()
        && GizmoNodeComm != MPI_COMM_NULL && GizmoRanksThisNode > 1;
#else
    return false;
#endif
}

static bool mode_d_pin_windows_ensure(void)
{
    ModeDPinnedWindowCache &c = g_mode_d_pin_windows;
    if(c.slot_bytes > 0) {return true;}
    if(c.init_tried) {return false;}
    c.init_tried = true;
    const size_t bytes = (size_t) GIZMO_LET_WINDOW_BYTES;
    char *sb = static_cast<char *>(gizmo_gpu_alloc_pinned_host(bytes, "mode_d_pin_win_send"));
    char *rb = sb ? static_cast<char *>(gizmo_gpu_alloc_pinned_host(bytes, "mode_d_pin_win_recv")) : nullptr;
    if(!rb) {
        if(sb) {gizmo_gpu_free_pinned_host(sb);}
        return false;
    }
    c.send = sb; c.recv = rb;
    c.slot_bytes = bytes;
    return true;
}

static int mode_d_pin_windows_trim_if_idle(void)
{
    ModeDPinnedWindowCache &c = g_mode_d_pin_windows;
    if(!c.slot_bytes || c.in_use) {return 0;}
    Kokkos::fence("mode_d_pin_windows_release");
    gizmo_gpu_free_pinned_host(c.send);
    gizmo_gpu_free_pinned_host(c.recv);
    c = ModeDPinnedWindowCache{};
    return 1;
}

static int mode_d_round_metadata_trim_if_idle()
{
    if(!g_mode_d_round_metadata || g_mode_d_round_metadata_in_use) {return 0;}
    gizmo_gpu_free_pinned_host(g_mode_d_round_metadata);
    g_mode_d_round_metadata = nullptr;
    g_mode_d_round_metadata_bytes = 0;
    return 1;
}

int mode_d_gpudirect_ring_trim_if_idle(void)
{
    int trimmed = mode_d_round_metadata_trim_if_idle();
    trimmed |= mode_d_pin_windows_trim_if_idle();
    ModeDDeviceRingCache &ring = g_mode_d_device_ring;
    if(ring.base && !ring.in_use) {
        /* Detach follows the drain of all MPI requests and device accesses. */
        gizmo_gpu_free_mpi_direct(ring.base);
        ring = ModeDDeviceRingCache{};
        trimmed = 1;
    }
    return trimmed;
}

/* Give a buffer to the pool's row k; whichever of it and what the row held is smaller is freed. */
static void mode_d_pool_keep(int k, void *ptr, long long bytes)
{
    ModeDLeasePool &pool = g_mode_d_lease_pool;
    if(!ptr) {return;}
    if(pool.row[k] && pool.row_bytes[k] >= bytes) {gizmo_gpu_free_device_unfenced(ptr); return;}
    gizmo_gpu_free_device_unfenced(pool.row[k]);
    pool.row[k] = ptr; pool.row_bytes[k] = bytes;
}
/* A buffer of at least `bytes` for row k: the pool's when it is large enough, else a new one (the pool's smaller
 * one is freed).  Null when the device refuses; *got is its size. */
static void *mode_d_pool_take(int k, long long bytes, const char *label, long long *got)
{
    ModeDLeasePool &pool = g_mode_d_lease_pool;
    if(pool.row[k] && pool.row_bytes[k] >= bytes) {
        void *p = pool.row[k]; *got = pool.row_bytes[k];
        pool.row[k] = nullptr; pool.row_bytes[k] = 0;
        return p;
    }
    gizmo_gpu_free_device(pool.row[k]); pool.row[k] = nullptr; pool.row_bytes[k] = 0;
    void *p = gizmo_gpu_alloc_device((size_t) bytes, label);
    *got = p ? bytes : 0;
    return p;
}
/* Device bytes a call must newly allocate beyond what the pool can hand it. */
static long long mode_d_pool_shortfall(const long long *row_bytes, long long arena_bytes)
{
    const ModeDLeasePool &pool = g_mode_d_lease_pool;
    long long fresh = 0;
    for(int k = 0; k < MODE_D_LEASE_BUFFERS; k++) {if(row_bytes[k] > pool.row_bytes[k]) {fresh = mode_d_checked_sum(fresh, row_bytes[k]);}}
    if(arena_bytes > pool.arena_bytes) {fresh = mode_d_checked_sum(fresh, arena_bytes);}
    return fresh;
}
static void mode_d_lease_pool_release(void)
{
    ModeDLeasePool &pool = g_mode_d_lease_pool;
    int any = (pool.arena != nullptr);
    for(int k = 0; k < MODE_D_LEASE_BUFFERS; k++) {any |= (pool.row[k] != nullptr);}
    if(!any) {return;}
    Kokkos::fence("mode_d_lease_pool_release");
    for(int k = 0; k < MODE_D_LEASE_BUFFERS; k++) {gizmo_gpu_free_device_unfenced(pool.row[k]);}
    gizmo_gpu_free_device_unfenced(pool.arena);
    pool = ModeDLeasePool{};
}

static void mode_d_copy_async_to_host(const Kokkos::DefaultExecutionSpace &space, void *host_dst, const void *device_src, size_t bytes);
static void mode_d_copy_async_to_device(const Kokkos::DefaultExecutionSpace &space, void *device_dst, const void *host_src, size_t bytes);

static void mode_d_record_copy(GizmoGpuEvent &event, const Kokkos::DefaultExecutionSpace &space)
{
    if(event.record(space) != 0) {
        gizmo_fatal_hard_exit_reviewed(90009003, "REVIEWED_HARD_MID_PROTOCOL: a Mode D copy completion event could not be recorded",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
}

static int mode_d_query_event(const GizmoGpuEvent &event)
{
    const int status = event.query();
    if(status == GIZMO_GPU_EVENT_ERROR) {
        gizmo_fatal_hard_exit_reviewed(90009003, "REVIEWED_HARD_MID_PROTOCOL: the device failed during a Mode D copy or evaluation",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    return status;
}

static void mode_d_wait_for_copy(const GizmoGpuEvent &event)
{
    while(mode_d_query_event(event) != GIZMO_GPU_EVENT_COMPLETE) {}
    OTH_GPU_DEP();
}

/* A metadata producer normally runs on Kokkos's default instance while the
 * DMA runs on the dedicated copy instance.  On device backends, order those
 * streams with the same runtime event used by the Mode-D copy ring.  Host
 * backends complete the producer synchronously, so the guarded fallback is
 * intentionally a no-op. */
static void mode_d_record_metadata_producer(GizmoGpuEvent &event)
{
    Kokkos::DefaultExecutionSpace producer;
    if(event.record(producer) != 0) {
        gizmo_fatal_hard_exit_reviewed(90009003, "REVIEWED_HARD_MID_PROTOCOL: a Mode D metadata producer event could not be recorded",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
}

static int mode_d_copy_wait_for_metadata(const GizmoGpuEvent &event,
                                         const Kokkos::DefaultExecutionSpace &copy_space)
{
#if defined(KOKKOS_ENABLE_CUDA)
    return (cudaStreamWaitEvent(copy_space.cuda_stream(), event.event, 0) == cudaSuccess) ? 0 : 1;
#elif defined(KOKKOS_ENABLE_HIP)
    return (hipStreamWaitEvent(copy_space.hip_stream(), event.event, 0) == hipSuccess) ? 0 : 1;
#else
    (void) event; (void) copy_space;
    return 0;
#endif
}

struct NlrSplitCumulative {
    long long d_calls = 0, b_calls = 0, total_rounds = 0;
    long long d_win_ok = 0, d_win_rounds = 0, d_win_fb = 0;
    unsigned long long d_win_bytes = 0, d_win_pin_bytes = 0;
    double exchange_copy_book_s = 0, exchange_gpu_wait_s = 0;
    double d_total_s = 0, b_total_s = 0;
    double admit_s = 0, after_iter_s = 0, writeback_s = 0, exchange_other_s = 0;
    double admit_vote_s = 0, admit_lease_s = 0, admit_prep_s = 0, admit_mirror_s = 0, admit_setup_s = 0;
    double dev_wb_s = 0, handoff_s = 0, host_wb_s = 0, release_s = 0;
    double eval_walk_s = 0, meta_d2h_s = 0, progress_s = 0, q_wait_s = 0, r_wait_s = 0, round_vote_s = 0, alltoall_s = 0, merge_s = 0;
};
static NlrSplitCumulative g_nlr_split;
static double g_nlr_admit_tree_s = 0, g_nlr_admit_map_s = 0;
void gx_device_fused_walk_prep_geometry_times(double &repair_s, double &sweep_s);

/* Outside the existing dispatch bracket: call setup, iteration/consensus,
 * and finalization (including any device-to-host handoff). */
struct NlrSplitPhase {
    double *total;
    double started;
    explicit NlrSplitPhase(double &seconds, bool measure, double start = 0.0)
        : total(measure ? &seconds : nullptr), started(measure ? (start > 0.0 ? start : MPI_Wtime()) : 0.0) {}
    void finish() {
        if(total) {*total += MPI_Wtime() - started; total = nullptr;}
    }
    ~NlrSplitPhase() {finish();}
};

/* Rank-zero dispatch wall time. Iterative calls contribute once per active
 * subgroup dispatch, including Mode B work after a Mode D handoff. */
static void nlr_split_record_dispatch(bool mode_b, double started)
{
    const double elapsed = MPI_Wtime() - started;
    NlrSplitCumulative &s = g_nlr_split;
    if(mode_b) {s.b_calls++; s.b_total_s += elapsed;}
    else {s.d_calls++; s.d_total_s += elapsed;}
    if((s.b_calls + s.d_calls) % 100 == 0) {
        double repair_s, sweep_s;
        gx_device_fused_walk_prep_geometry_times(repair_s, sweep_s);
        long long dirty_calls, dirty_nodes, dirty_scatter_calls;
        double dirty_fence_s, dirty_drift_s, dirty_pub_s, dirty_modeb_s;
        gpu_node_dirty_repair_diag(&dirty_calls, &dirty_nodes, &dirty_fence_s, &dirty_drift_s,
                                   &dirty_pub_s, &dirty_modeb_s, &dirty_scatter_calls);
        printf("..nlr_split (rank0, cumulative dispatch): "
               "Mode-D calls=%lld total_s=%.6f total_rounds=%lld eval_walk_s=%.6f meta_d2h_s=%.6f "
               "progress_s=%.6f q_wait_s=%.6f r_wait_s=%.6f round_vote_s=%.6f alltoall_s=%.6f merge_s=%.6f exchange_other_s=%.6f "
               "exchange_copy_book_s=%.6f exchange_gpu_wait_s=%.6f "
               "d_win_ok=%lld d_win_rounds=%lld d_win_GB=%.6f d_win_pin_GB=%.6f d_win_fb=%lld "
               "admit_s=%.6f admit_vote_s=%.6f admit_lease_s=%.6f admit_prep_s=%.6f admit_tree_s=%.6f admit_map_s=%.6f admit_repair_s=%.6f admit_sweep_s=%.6f admit_mirror_s=%.6f admit_setup_s=%.6f "
               "after_iter_s=%.6f writeback_s=%.6f dev_wb_s=%.6f handoff_s=%.6f host_wb_s=%.6f release_s=%.6f | "
               "Mode-B calls=%lld total_s=%.6f | D_entry=%d D_cont=%d"
               " | dirty_rep calls=%lld nodes=%lld fence=%.3f drift=%.3f pub=%.3f modeb=%.3f scat=%lld\n",
               s.d_calls, s.d_total_s, s.total_rounds, s.eval_walk_s, s.meta_d2h_s, s.progress_s,
               s.q_wait_s, s.r_wait_s, s.round_vote_s, s.alltoall_s, s.merge_s, s.exchange_other_s,
               s.exchange_copy_book_s, s.exchange_gpu_wait_s,
               s.d_win_ok, s.d_win_rounds, 1e-9 * s.d_win_bytes, 1e-9 * s.d_win_pin_bytes, s.d_win_fb,
               s.admit_s, s.admit_vote_s, s.admit_lease_s, s.admit_prep_s, g_nlr_admit_tree_s, g_nlr_admit_map_s, repair_s, sweep_s, s.admit_mirror_s, s.admit_setup_s,
               s.after_iter_s, s.writeback_s, s.dev_wb_s, s.handoff_s, s.host_wb_s, s.release_s, s.b_calls, s.b_total_s,
               nlr_mode_d_rank_bound(), nlr_mode_d_cont_rank_bound(),
               dirty_calls, dirty_nodes, dirty_fence_s, dirty_drift_s, dirty_pub_s, dirty_modeb_s, dirty_scatter_calls);
        fflush(stdout);
    }
}

/* ModeDSegmentStream's host implementation constructs and inspects the wire header on
 * the CPU. The device variant uses the same count exchange, ring sizes, tags and wire
 * records. Only the received header is copied to the existing pinned slab for validation. */
class ModeDExchangeStream {
    using HostStream = ModeDSegmentStream;
public:
    using Segment = HostStream::Segment;
    enum { SLOTS = HostStream::SLOTS, ROLES = HostStream::ROLES, QUERIES_OUT = HostStream::QUERIES_OUT,
           QUERIES_IN = HostStream::QUERIES_IN, REPLIES_OUT = HostStream::REPLIES_OUT, REPLIES_IN = HostStream::REPLIES_IN };

    int reserve(int ntask) {return host.reserve(ntask);}
    void attach(char *const base[ROLES], size_t slot_bytes) {host.attach(base, slot_bytes);}

    static size_t retained_bytes()
    {
        size_t bytes = 0;
        for(int role = 0; role < ROLES; role++) {
            bytes += retained_cursor_[role].capacity() * sizeof(int);
#if !defined(CRAY_MPICH_VERSION)
            bytes += retained_receiving_[role].capacity() * sizeof(int);
#endif
        }
        return bytes;
    }

    static size_t device_bytes(size_t q, size_t r, int segment_records)
    {
        if(gizmo_gpu_default_space_is_host() || gizmo_gpu_memory_is_host_coherent()) {return 0;}
        return 2 * SLOTS * (slot_stride(q, segment_records) + slot_stride(r, segment_records));
    }

    bool device_direct() const {return device_ != nullptr;}
    bool try_device(size_t query_bytes, size_t reply_bytes, int segment_records)
    {
#if defined(CRAY_MPICH_VERSION)
        /* Cray MPICH requires MPI_ANY_SOURCE for Mode-D rendezvous progress (MPI_Improbe deadlocks),
         * while slot reuse on raw hipMalloc rings triggers Cray GTL IPC=1 faults on full-domain steps
         * (re-confirmed on Climb A2 S331 job 6185773) and adds +3,865 per-segment pack launches for
         * ~0.2 s. Use the rock-solid pinned host ModeDSegmentStream on Cray MPICH. */
        (void)query_bytes; (void)reply_bytes; (void)segment_records;
        return false;
#endif
        if(device_) {return true;}
        ModeDDeviceRingCache &cache = g_mode_d_device_ring;
        const size_t bytes = device_bytes(query_bytes, reply_bytes, segment_records);
        if(!bytes || cache.in_use || core_.reserve(NTask)) {return false;}
        try {
            for(Ring &ring : rings_) {
                ring.cursor.swap(retained_cursor_[&ring - rings_]);
                ring.cursor.reserve(NTask);
#if !defined(CRAY_MPICH_VERSION)
                ring.receiving.swap(retained_receiving_[&ring - rings_]);
                ring.receiving.reserve(NTask);
#endif
            }
        } catch(const std::bad_alloc &) {return false;}
        cache.in_use = true;
        if(cache.bytes < bytes
           && (!gizmo_device_has_room(bytes, MODE_D_DEVICE_FREE_FRACTION)
               || !gizmo_gpu_grow_mpi_direct(cache.base, cache.bytes, bytes, "ngl_moded_mpi_segments"))) {
            cache.in_use = false;
            return false;
        }
        size_t offset = 0;
        for(int role = 0; role < ROLES; role++) {
            Ring &ring = rings_[role];
            ring.record_bytes = role <= QUERIES_IN ? query_bytes : reply_bytes;
            ring.stride = slot_stride(ring.record_bytes, segment_records);
            ring.offset = offset;
            offset += SLOTS * ring.stride;
        }
        segment_records_ = segment_records;
        device_ = cache.base;
        return true;
    }

    void release_device()
    {
        if(round_open_) {broken("REVIEWED_HARD_MID_PROTOCOL: device segment storage retired during a Mode D round");}
        if(device_) {
            device_ = nullptr;
            g_mode_d_device_ring.in_use = false;
        }
    }

    void release_storage()
    {
        release_device();
        host.release_storage();
        core_.release_storage();
        for(int role = 0; role < ROLES; role++) {
            Ring &ring = rings_[role];
            retained_cursor_[role].swap(ring.cursor);
#if !defined(CRAY_MPICH_VERSION)
            retained_receiving_[role].swap(ring.receiving);
#endif
        }
    }

    int begin_round(int round, const int *counts, int segment_records, size_t q, size_t r, int flags, int *all_flags)
    {
        if(!device_direct()) {return host.begin_round(round, counts, segment_records, q, r, flags, all_flags);}
        if(round_open_) {broken("REVIEWED_HARD_MID_PROTOCOL: a Mode D device segment round opened before its predecessor drained");}
        if(q != rings_[QUERIES_OUT].record_bytes || r != rings_[REPLIES_OUT].record_bytes || segment_records != segment_records_) {
            broken("REVIEWED_HARD_MID_PROTOCOL: a Mode D device segment round differs from its admitted geometry");
        }
        round_ = round; errors_ = 0;
        core_.exchange_counts(counts, nullptr, flags, all_flags);
        if(*all_flags & MODE_D_STOP) {return 1;}
        for(int peer = 0; peer < NTask; peer++) {
            if(sent_count(peer) < 0 || recv_count(peer) < 0) {return 1;}
        }
        long long outbound = 0, inbound = 0;
        for(int peer = 0; peer < NTask; peer++) {outbound += segments_to(peer); inbound += segments_from(peer);}
        for(int role = 0; role < ROLES; role++) {
            Ring &ring = rings_[role];
            ring.expected = (role == QUERIES_OUT || role == REPLIES_IN) ? outbound : inbound;
            ring.posted = 0;
            ring.cursor.assign(NTask, 0);
#if !defined(CRAY_MPICH_VERSION)
            if(is_inbound(role)) {
                ring.receiving.assign(NTask, 0);
                ring.probe_start = (ThisTask + 1) % NTask;
            }
#endif
        }
        round_open_ = true;
        post_receives(QUERIES_IN);
        post_receives(REPLIES_IN);
        return 0;
    }

    int sent_count(int p) const {return device_direct() ? core_.sent_counts[p] : host.sent_count(p);}
    int recv_count(int p) const {return device_direct() ? core_.recv_counts[p] : host.recv_count(p);}
    int segments_to(int p) const {return device_direct() ? segments(sent_count(p)) : host.segments_to(p);}
    int segments_from(int p) const {return device_direct() ? segments(recv_count(p)) : host.segments_from(p);}
    int records_in_segment(int count, int index) const
    {
        return device_direct() ? std::min(segment_records_, count - index * segment_records_) : host.records_in_segment(count, index);
    }

    bool has_pending_mpi() const
    {
        return device_direct() ? (n_posted_requests_ != 0 ||
                                  rings_[QUERIES_IN].posted < rings_[QUERIES_IN].expected ||
                                  rings_[REPLIES_IN].posted < rings_[REPLIES_IN].expected)
                               : host.has_pending_mpi();
    }

    void progress()
    {
        if(!device_direct()) {host.progress(); return;}
        const auto &space = gx_mode_d_copy_space();
        for(int role = 0; role < ROLES; role++) {
            for(int k = 0; k < SLOTS; k++) {
                Slot &slot = rings_[role].slots[k];
                if(slot.state != Posted) {continue;}
                int done = 0;
                MPI_Status status;
                if(MPI_Test(&slot.request, &done, &status) != MPI_SUCCESS) {
                    broken("Mode D GPU-direct MPI completion failed");
                }
                if(!done) {continue;}
#ifdef CRAY_MPICH_VERSION
                if(!is_inbound(role)) {
                    int notice_done = 0;
                    if(MPI_Test(&slot.notice, &notice_done, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
                        broken("Mode D GPU-direct ready notice failed");
                    }
                    if(!notice_done) {continue;}
                } else if(status.MPI_SOURCE != slot.source || status.MPI_TAG != tag(role)) {
                    broken("Mode D GPU-direct receive returned the wrong peer or tag");
                }
#endif
                n_posted_requests_--;
                if(!is_inbound(role)) {slot.state = Free; continue;}
                slot.source = status.MPI_SOURCE;
                MPI_Get_count(&status, MPI_BYTE, &slot.bytes);
                mode_d_copy_async_to_host(space, header_host(role, k), message(role, k), sizeof(ModeDSegmentHeader));
                mode_d_record_copy(gx_mode_d_copy_event(role, k), space);
                slot.state = ReadingHeader;
            }
        }
        post_receives(QUERIES_IN);
        post_receives(REPLIES_IN);
    }

    int free_slots(int role, int *out)
    {
        if(!device_direct()) {return host.free_slots(role, out);}
        int n = 0;
        for(int k = 0; k < SLOTS; k++) {if(rings_[role].slots[k].state == Free) {out[n++] = k;}}
        return n;
    }

    char *payload(int role, int slot) const
    {
        return device_direct() ? message(role, slot) + sizeof(ModeDSegmentHeader) : host.payload(role, slot);
    }

    template<typename Record, typename Pack>
    void pack_device(int role, int slot, int index, int records, int status, const Pack &pack)
    {
        char *dst = message(role, slot);
        Record *payload_dst = reinterpret_cast<Record *>(dst + sizeof(ModeDSegmentHeader));
        const ModeDSegmentHeader header{round_, ThisTask, index, records, status};
        gizmo_gpu_kernel_launch_async(gx_mode_d_copy_space(), "mode_d_pack_mpi_segment", records, KOKKOS_LAMBDA(int k) {
            if(k == 0) {memcpy(dst, &header, sizeof(header));}
            pack(payload_dst + k, k);
        }, __FILE__, __LINE__);
    }

    void copy_received(int role, int slot, void *dst, size_t bytes) const
    {
        const auto &space = gx_mode_d_copy_space();
        char *src = payload(role, slot);
        if(device_direct()) {Kokkos::deep_copy(space, ModeDDeviceBytes((char *) dst, bytes), ModeDDeviceBytes(src, bytes));}
        else {mode_d_copy_async_to_device(space, dst, src, bytes);}
    }

    void send_query_segment(int slot, int dest, int index, int records)
    {
        if(device_direct()) {send(QUERIES_OUT, slot, dest, index, records, sent_count(dest));}
        else {host.send_query_segment(slot, dest, index, records);}
    }
    void send_reply_segment(int slot, int dest, int index, int records, int status)
    {
        if(device_direct()) {send(REPLIES_OUT, slot, dest, index, records, recv_count(dest));}
        else {host.send_reply_segment(slot, dest, index, records, status);}
    }
    bool next_query_segment(Segment &seg) {return device_direct() ? next_ready(QUERIES_IN, seg) : host.next_query_segment(seg);}
    bool next_reply_segment(Segment &seg) {return device_direct() ? next_ready(REPLIES_IN, seg) : host.next_reply_segment(seg);}

    void release(int role, int slot)
    {
        if(device_direct()) {rings_[role].slots[slot].state = Free;}
        else {host.release(role, slot);}
    }

    bool round_complete()
    {
        if(!device_direct()) {return host.round_complete();}
        for(const Ring &ring : rings_) {
            if(ring.posted != ring.expected) {return false;}
            for(const Slot &slot : ring.slots) {if(slot.state != Free) {return false;}}
        }
        round_open_ = false;
        return true;
    }
    int errors_seen() const {return device_direct() ? errors_ : host.errors_seen();}

private:
    enum State {Free, Posted, ReadingHeader, Ready, Held};
    struct Slot {
        MPI_Request request = MPI_REQUEST_NULL;
#ifdef CRAY_MPICH_VERSION
        MPI_Request notice = MPI_REQUEST_NULL;
#endif
        State state = Free;
        int source = -1, bytes = 0;
    };
    struct Ring {
        Slot slots[SLOTS];
        std::vector<int> cursor;
        size_t stride = 0, offset = 0, record_bytes = 0;
        long long expected = 0, posted = 0;
#if !defined(CRAY_MPICH_VERSION)
        std::vector<int> receiving;
        int probe_start = 0;
#endif
    };
    HostStream host;
    Ring rings_[ROLES];
    static std::vector<int> retained_cursor_[ROLES];
#if !defined(CRAY_MPICH_VERSION)
    static std::vector<int> retained_receiving_[ROLES];
#endif
    BoundedPeerExchangeCore core_;
    char *device_ = nullptr;
    int round_ = 0, segment_records_ = 0, errors_ = 0;
    bool round_open_ = false;
    int n_posted_requests_ = 0;

    static bool is_inbound(int role) {return role == QUERIES_IN || role == REPLIES_IN;}
    static int tag(int role) {return role <= QUERIES_IN ? TAG_MODE_D_QUERY_SEGMENT : TAG_MODE_D_REPLY_SEGMENT;}
#ifdef CRAY_MPICH_VERSION
    static int notice_tag(int role) {return role <= QUERIES_IN ? TAG_MODE_D_QUERY_READY : TAG_MODE_D_REPLY_READY;}
#endif
    static size_t slot_stride(size_t record_bytes, int segment_records)
    {
        const size_t message_bytes = sizeof(ModeDSegmentHeader) + (size_t) segment_records * record_bytes;
        const size_t alignment = alignof(ModeDSegmentHeader);
        return ((message_bytes + alignment - 1) / alignment) * alignment;
    }
    int segments(int count) const {return count > 0 ? 1 + (count - 1) / segment_records_ : 0;}
    char *message(int role, int slot) const {return device_ + rings_[role].offset + (size_t) slot * rings_[role].stride;}
    static char *header_host(int role, int slot) {return gx_mode_d_staging_slab(role, 0) + (size_t) slot * sizeof(ModeDSegmentHeader);}

    [[noreturn]] static void broken(const char *reason)
    {
        gizmo_fatal_hard_exit_reviewed(90002004, reason, __FILE__, __LINE__, __FUNCTION__);
    }

    void post_receives(int role)
    {
        Ring &ring = rings_[role];
#if !defined(CRAY_MPICH_VERSION)
        int steps = 0, visits = 0;
#endif
        for(int k = 0; k < SLOTS && ring.posted < ring.expected; k++) {
            Slot &slot = ring.slots[k];
            if(slot.state != Free) {continue;}
#if defined(CRAY_MPICH_VERSION)
            // Probe only the eager host notice. The GTL payload is posted
            // with the exact announced source, without probing device data.
            MPI_Status notice;
            int found = 0;
            if(MPI_Iprobe(MPI_ANY_SOURCE, notice_tag(role), MPI_COMM_WORLD, &found, &notice) != MPI_SUCCESS) {
                broken("Mode D GPU-direct ready probe failed");
            }
            if(!found) {break;}
            slot.source = notice.MPI_SOURCE;
            char empty = 0;
            if(MPI_Recv(&empty, 0, MPI_BYTE, slot.source, notice_tag(role), MPI_COMM_WORLD, MPI_STATUS_IGNORE) != MPI_SUCCESS
               || MPI_Irecv(message(role, k), (int)ring.stride, MPI_BYTE, slot.source, tag(role),
                            MPI_COMM_WORLD, &slot.request) != MPI_SUCCESS) {
                broken("Mode D GPU-direct exact receive could not be posted");
            }
#else
            MPI_Message matched;
            int found = 0;
            while(steps < NTask && visits < SLOTS && !found) {
                steps++;
                const int peer = ring.probe_start;
                ring.probe_start = (peer + 1) % NTask;
                const int owed = role == QUERIES_IN ? segments_from(peer) : segments_to(peer);
                if(ring.receiving[peer] >= owed) {continue;}
                visits++;
                MPI_Improbe(peer, tag(role), MPI_COMM_WORLD, &found, &matched, MPI_STATUS_IGNORE);
                if(found) {ring.receiving[peer]++; ring.probe_start = peer;}
            }
            if(!found) {break;}
            MPI_Imrecv(message(role, k), (int) ring.stride, MPI_BYTE, &matched, &slot.request);
#endif
            slot.state = Posted;
            ring.posted++; n_posted_requests_++;
        }
    }

    void send(int role, int k, int dest, int index, int records, int count)
    {
        Ring &ring = rings_[role];
        Slot &slot = ring.slots[k];
        const size_t bytes = sizeof(ModeDSegmentHeader) + (size_t) records * ring.record_bytes;
        if(slot.state != Free || index != ring.cursor[dest] || index >= segments(count) ||
           records != records_in_segment(count, index) || bytes > ring.stride) {
            broken("REVIEWED_HARD_MID_PROTOCOL: an outgoing Mode D device segment has the wrong order or size");
        }
        /* The progress loop has observed the pack event on copy_space before posting here. */
        if(MPI_Isend(message(role, k), (int)bytes, MPI_BYTE, dest, tag(role), MPI_COMM_WORLD, &slot.request) != MPI_SUCCESS) {
            broken("Mode D GPU-direct send could not be posted");
        }
#ifdef CRAY_MPICH_VERSION
        static const char empty = 0;
        if(MPI_Isend(&empty, 0, MPI_BYTE, dest, notice_tag(role), MPI_COMM_WORLD, &slot.notice) != MPI_SUCCESS) {
            broken("Mode D GPU-direct ready send could not be posted");
        }
#endif
        slot.state = Posted; ring.posted++; n_posted_requests_++; ring.cursor[dest]++;
    }

    bool next_ready(int role, Segment &out)
    {
        Ring &ring = rings_[role];
        for(int k = 0; k < SLOTS; k++) {
            Slot &slot = ring.slots[k];
            if(slot.state == ReadingHeader && mode_d_query_event(gx_mode_d_copy_event(role, k)) == GIZMO_GPU_EVENT_COMPLETE) {
                slot.state = Ready;
            }
            if(slot.state != Ready) {continue;}
            const long long body = (long long) slot.bytes - (long long) sizeof(ModeDSegmentHeader);
            const int record_bytes = (int) ring.record_bytes;
            if(body <= 0 || body % record_bytes != 0 || body / record_bytes > segment_records_) {
                broken("REVIEWED_HARD_MID_PROTOCOL: a Mode D device segment is not a header plus whole records");
            }
            const int src = slot.source, got = body / record_bytes;
            const int count = role == QUERIES_IN ? recv_count(src) : sent_count(src);
            const int nseg = segments(count), cursor = ring.cursor[src];
            if(cursor >= nseg) {broken("REVIEWED_HARD_MID_PROTOCOL: a sender sent more Mode D device segments than it counted");}
            ModeDSegmentHeader h;
            memcpy(&h, header_host(role, k), sizeof(h));
            const int want = records_in_segment(count, cursor);
            const bool legal_status = h.status == 0 || (role == REPLIES_IN && h.status == 1);
            const bool consistent = h.source == src && h.round == round_ && h.records == got && legal_status;
            if(consistent && h.index > cursor && h.index < nseg) {continue;}
            out = {k, src, cursor, want, (consistent && h.index == cursor && got == want) ? h.status : 1};
            if(out.status) {errors_++;}
            ring.cursor[src]++;
            slot.state = Held;
            return true;
        }
        return false;
    }
};

std::vector<int> ModeDExchangeStream::retained_cursor_[ModeDExchangeStream::ROLES];
#if !defined(CRAY_MPICH_VERSION)
std::vector<int> ModeDExchangeStream::retained_receiving_[ModeDExchangeStream::ROLES];
#endif

/* The destructor gives back a Mode D call's storage and retires the touched-set epoch opened by walk preparation,
 * including on admission refusal and early return. A held recorder would refuse later epochs and pin the fused
 * walk to its fallback. The top-leaf map belongs to the tree (gx_top_leaf_map_*). */
struct ModeDCallLease;
static void mode_d_host_cache_retain(ModeDCallLease *lease);

struct ModeDCallLease {
    struct HostRoundMetadata {
        long long round_info[3];

        int *peer_counts() {return (int *) (this + 1);}
        int *flags(int nt) {return peer_counts() + nt + 1;}
    };
    GxDeviceTreeView   tree{};
    GxTopLeafMapView   map{};
    int                epoch_held = 0;
    int                stopped = 0;   /* every rank agreed on a stop in an exchange of this call: no exchange follows */
    ModeDWorkspacePlan plan{};
    GizmoLetMpiWindows windows{};
    int window_records = 0;
    bool window_declined = false;
    int exchange_stop_code = 0;   /* single-subgroup device density hands this to its iteration vote */
    bool iter_merge_pending = false;   /* terminal merge status is consumed by the continuation token */
    bool iteration_only = false;
    bool local_device_walk = false;

    /* Device, per active of the call. */
    void      *query_snapshot       = nullptr;   /* [n] ActiveData: the query each active asks, frozen once per iteration */
    int       *active_index         = nullptr;   /* [n] the particle */
    int       *active_slot          = nullptr;   /* [n] its slot in the call's staging */
    double    *active_radius        = nullptr;   /* [n] its search radius */
    int       *active_nodes         = nullptr;   /* [n] remote top leaves it reaches */
    long long *active_node_scan     = nullptr;   /* [n + 1] where its export records start */
    long long *active_envelope_scan = nullptr;   /* [n + 1] its envelope bound, then the scan of the bounds */
    void      *active_accums        = nullptr;   /* [n] AccumData: its own result, then every reply merged in */
    int       *run_offsets          = nullptr;   /* [2 (n + 1)] a round's run list per query: offsets, then the placement's
                                                    cursors (a round holds at most every active, however few it exports) */
    /* Device, fixed. */
    int       *per_peer             = nullptr;   /* [NTask + 1] envelopes per peer this round */
    long long *round_info           = nullptr;   /* fixed round fields, totals, and the packed per-peer metadata tail */
    int       *flags                = nullptr;   /* [MODE_D_FLAGS]: the tail of per_peer's buffer, read with the counts */
    void      *group_queries[2]     = {nullptr, nullptr};   /* [batch_capacity[m]] received queries, two batches in flight */
    void      *group_replies[2]     = {nullptr, nullptr};   /* [batch_capacity[m]] their answers */
    long long  batch_capacity[2]    = {0, 0};               /* S at admission; grown per round to what arrives (mode_d_batch_grow) */
    long long  row_bytes[MODE_D_LEASE_BUFFERS] = {0};       /* each buffer's size as held, for the pool on release */
    ModeDRoundArena arena;

    /* Device, per active of the call, when the call iterates on the device (plan.iteration_actives): each active's
     * particle, search radius, iteration scratch and latest result, by its slot in the call; the slots still iterating,
     * twice (this iteration's list and the next one's), each subgroup's entries from its first call slot; a keep flag
     * per listed slot; each subgroup's stop code and next length. */
    int       *iter_slot_index      = nullptr;
    double    *iter_slot_radius     = nullptr;
    void      *iter_slot_scratch    = nullptr;
    void      *iter_slot_accum      = nullptr;
    int       *iter_live[2]         = {nullptr, nullptr};
    int       *iter_keep            = nullptr;
    int       *iter_count           = nullptr;   /* [2 * subgroups]: each subgroup's stop code and next length */
    int        iter_on = 0, iter_which = 0;      /* host: whether the device holds the state, which list is current */
    std::vector<int> iter_counts_host;           /* host: iter_count read back (reserved at admission) */
    std::vector<unsigned char> iter_keep_flag;   /* host: reusable host after_iter keep flags */
    std::vector<int> iter_bad_status;            /* host: reusable host after_iter status codes */

    ModeDExchangeStream stream;   /* the exchange, reused for every round of the call */
    /* Host, reserved at admission so the exchange allocates nothing: per-peer counts and offsets of a round, and
     * the segments each of the two received batches holds. */
    struct BatchSegment {int source, index, records, offset, status;};
    int                       *peer_counts = nullptr;  /* alias into host_round_metadata's one pinned record */
    std::vector<int>           peer_offsets;
    std::vector<BatchSegment> batch_segments[2];
    HostRoundMetadata        *host_round_metadata = nullptr;  /* retained pinned D2H destination */

    ModeDCallLease() = default;
    ModeDCallLease(const ModeDCallLease&) = delete;
    ModeDCallLease& operator=(const ModeDCallLease&) = delete;
    ~ModeDCallLease() {release();}

    void release_host_round_metadata()
    {
        if(host_round_metadata) {g_mode_d_round_metadata_in_use = false; host_round_metadata = nullptr;}
        peer_counts = nullptr;
    }

    /* The device buffers, once: the plan sums them, the allocation and the release walk them.  Sizes come from the
     * plan and the record sizes (a negative size means a product left 64 bits); the release needs only the slots. */
    void buffers(ModeDLeaseBuffer rows[MODE_D_LEASE_BUFFERS], long long num_active, size_t active_bytes, size_t accum_bytes,
                 size_t query_bytes, size_t reply_bytes)
    {
        /* One task exchanges nothing and holds none of this. */
        const long long nt = (NTask > 1 && !iteration_only) ? NTask : 0;
        const long long n = (nt || iteration_only) ? num_active : 0, s = plan.segment_records;
        auto bytes = [](long long count, long long each) {return mode_d_checked_product(count, each);};
        const long long n1 = (nt && n > 0) ? n + 1 : 0;
        int k = 0;
        rows[k++] = {&query_snapshot,                  bytes(n, (long long) active_bytes),        "ngl_moded_query_snapshot"};
        rows[k++] = {(void **) &active_index,          bytes(n, (long long) sizeof(int)),         "ngl_moded_active_index"};
        rows[k++] = {(void **) &active_slot,           bytes(n, (long long) sizeof(int)),         "ngl_moded_active_slot"};
        rows[k++] = {(void **) &active_radius,         bytes(n, (long long) sizeof(double)),      "ngl_moded_active_radius"};
        rows[k++] = {(void **) &active_nodes,          bytes(nt ? n : 0, (long long) sizeof(int)), "ngl_moded_active_nodes"};
        rows[k++] = {(void **) &active_node_scan,      bytes(n1, (long long) sizeof(long long)),  "ngl_moded_active_node_scan"};
        rows[k++] = {(void **) &active_envelope_scan,  bytes(n1, (long long) sizeof(long long)),  "ngl_moded_active_envelope_scan"};
        rows[k++] = {&active_accums,                   bytes((nt || local_device_walk) ? n : 0, (long long) accum_bytes), "ngl_moded_active_accums"};
        rows[k++] = {(void **) &run_offsets,           bytes(2 * n1, (long long) sizeof(int)),    "ngl_moded_run_offsets"};
        rows[k++] = {(void **) &per_peer,              bytes(nt ? nt + 1 + MODE_D_FLAGS : 0, (long long) sizeof(int)), "ngl_moded_per_peer"};
        const long long metadata_words = (long long) MODE_D_ROUND_INFO + (long long) (nt ? nt + MODE_D_ROUND_HOST_INTS : 0);
        rows[k++] = {(void **) &round_info,            bytes(nt ? metadata_words : 0, (long long) sizeof(long long)), "ngl_moded_round_info"};
        const long long ni = (nt || iteration_only) ? plan.iteration_actives : 0;
        rows[k++] = {(void **) &iter_slot_index,       bytes(ni, (long long) sizeof(int)),        "ngl_moded_iter_index"};
        rows[k++] = {(void **) &iter_slot_radius,      bytes(ni, (long long) sizeof(double)),     "ngl_moded_iter_radius"};
        rows[k++] = {&iter_slot_scratch,               bytes(ni, plan.scratch_bytes),             "ngl_moded_iter_scratch"};
        rows[k++] = {&iter_slot_accum,                 bytes(ni, (long long) accum_bytes),        "ngl_moded_iter_accum"};
        rows[k++] = {(void **) &iter_live[0],          bytes(ni, (long long) sizeof(int)),        "ngl_moded_iter_live"};
        rows[k++] = {(void **) &iter_live[1],          bytes(ni, (long long) sizeof(int)),        "ngl_moded_iter_live"};
        rows[k++] = {(void **) &iter_keep,             bytes(ni, (long long) sizeof(int)),        "ngl_moded_iter_keep"};
        rows[k++] = {(void **) &iter_count,            bytes(ni > 0 ? 2LL * plan.iteration_subgroups : 0, (long long) sizeof(int)), "ngl_moded_iter_count"};
        for(int m = 0; m < 2; m++) {
            rows[k++] = {&group_queries[m],            bytes(s, (long long) query_bytes),         "ngl_moded_group_queries"};
            rows[k++] = {&group_replies[m],            bytes(s, (long long) reply_bytes),         "ngl_moded_group_replies"};
        }
        static_assert(MODE_D_LEASE_GROUP_ROW + 4 == MODE_D_LEASE_BUFFERS, "the received batches are the table's last four rows");
    }

    /* The arena back to the pool (the larger of it and what the pool holds is kept). */
    void release_arena(bool already_fenced = false)
    {
        ModeDLeasePool &pool = g_mode_d_lease_pool;
        if(arena.base) {
            if(!already_fenced) {Kokkos::fence("mode_d_arena_release");}
            if(pool.arena && pool.arena_bytes >= arena.bytes) {gizmo_gpu_free_device_unfenced(arena.base);}
            else {gizmo_gpu_free_device_unfenced(pool.arena); pool.arena = arena.base; pool.arena_bytes = arena.bytes;}
        }
        arena = ModeDRoundArena{};
    }

    /* Release exchange/arena/epoch storage at Mode-D -> Mode-B tail handover while keeping
     * ONLY {iter_slot_index, iter_slot_radius, iter_slot_scratch, iter_slot_accum, iter_keep}
     * live on device so deferred device finalize can publish the already-converged slots once
     * Mode B finishes (zero mutation during Mode B; no held touched-set epoch during Mode B). */
    void release_exchange_keep_iter_slots()
    {
        stream.release_storage();
        ModeDLeaseBuffer rows[MODE_D_LEASE_BUFFERS];
        buffers(rows, 0, 0, 0, 0, 0);
        auto is_kept_iter_row = [&](void **slot) -> bool {
            return slot == (void **) &iter_slot_index
                || slot == (void **) &iter_slot_radius
                || slot == &iter_slot_scratch
                || slot == &iter_slot_accum
                || slot == (void **) &iter_keep;
        };
        int any = 0;
        for(const ModeDLeaseBuffer &row : rows) {
            if(!is_kept_iter_row(row.slot) && *row.slot != nullptr) { any = 1; }
        }
        if(any) {Kokkos::fence("mode_d_exchange_release");}
        for(int k = 0; k < MODE_D_LEASE_BUFFERS; k++) {
            if(is_kept_iter_row(rows[k].slot)) { continue; }
            mode_d_pool_keep(k, *rows[k].slot, row_bytes[k]);
            *rows[k].slot = nullptr;
            row_bytes[k] = 0;
        }
        batch_capacity[0] = batch_capacity[1] = 0;
        iter_on = 0; iter_which = 0;
        flags = nullptr;
        release_arena(/*already_fenced=*/any != 0);
        mode_d_host_cache_retain(this);
        release_host_round_metadata();
        if(epoch_held) {gx_touched_set_retire(GX_TOUCHED_OWNER_FUSED_WALK); epoch_held = 0;}
    }

    void release()
    {
        stream.release_storage();
        ModeDLeaseBuffer rows[MODE_D_LEASE_BUFFERS];
        buffers(rows, 0, 0, 0, 0, 0);
        int any = (arena.base != nullptr) ? 1 : 0;
        for(const ModeDLeaseBuffer &row : rows) {any |= (*row.slot != nullptr);}
        any |= (arena.base != nullptr);
        /* Kernels and copies that use this storage are enqueued, not finished: wait for them. */
        if(any) {Kokkos::fence("mode_d_call_lease_release");}
        for(int k = 0; k < MODE_D_LEASE_BUFFERS; k++) {mode_d_pool_keep(k, *rows[k].slot, row_bytes[k]); *rows[k].slot = nullptr; row_bytes[k] = 0;}
        batch_capacity[0] = batch_capacity[1] = 0;
        iter_on = 0; iter_which = 0;
        flags = nullptr;
        release_arena(/*already_fenced=*/any != 0);
        mode_d_host_cache_retain(this);
        release_host_round_metadata();
        if(epoch_held) {gx_touched_set_retire(GX_TOUCHED_OWNER_FUSED_WALK); epoch_held = 0;}
    }
};

/* Mode-D calls are sequential, but their host-side round vectors used to be
 * discarded at every lease boundary.  Retain only capacity, with a bounded
 * aggregate so a large call cannot permanently consume host memory. */
static constexpr size_t MODE_D_HOST_CACHE_CAP = 64u * 1024u * 1024u;
struct ModeDHostMetadataCache {
    std::vector<int> peer_offsets;
    std::vector<ModeDCallLease::BatchSegment> batch_segments[2];
    std::vector<int> iter_counts_host;
    std::vector<unsigned char> iter_keep_flag;
    std::vector<int> iter_bad_status;
};
static ModeDHostMetadataCache g_mode_d_host_cache;

static size_t mode_d_host_cache_bytes(const ModeDHostMetadataCache &c)
{
    return c.peer_offsets.capacity() * sizeof(int)
         + (c.batch_segments[0].capacity() + c.batch_segments[1].capacity()) * sizeof(ModeDCallLease::BatchSegment)
         + c.iter_counts_host.capacity() * sizeof(int)
         + c.iter_keep_flag.capacity() * sizeof(unsigned char)
         + c.iter_bad_status.capacity() * sizeof(int);
}

static void mode_d_host_cache_take(ModeDCallLease *lease)
{
    lease->peer_offsets.swap(g_mode_d_host_cache.peer_offsets);
    for(int m = 0; m < 2; m++) {lease->batch_segments[m].swap(g_mode_d_host_cache.batch_segments[m]);}
    lease->iter_counts_host.swap(g_mode_d_host_cache.iter_counts_host);
    lease->iter_keep_flag.swap(g_mode_d_host_cache.iter_keep_flag);
    lease->iter_bad_status.swap(g_mode_d_host_cache.iter_bad_status);
}

static void mode_d_host_cache_retain(ModeDCallLease *lease)
{
    if(!lease->peer_offsets.capacity() && !lease->batch_segments[0].capacity()
       && !lease->batch_segments[1].capacity() && !lease->iter_counts_host.capacity()
       && !lease->iter_keep_flag.capacity() && !lease->iter_bad_status.capacity()) {
        return;
    }
    /* The cache is empty while a lease owns its vectors.  If a future caller
     * violates that sequencing, discard the stale generation first. */
    if(g_mode_d_host_cache.peer_offsets.capacity() || g_mode_d_host_cache.batch_segments[0].capacity()
       || g_mode_d_host_cache.batch_segments[1].capacity()) {
        ModeDHostMetadataCache empty;
        g_mode_d_host_cache = std::move(empty);
    }
    g_mode_d_host_cache.peer_offsets.swap(lease->peer_offsets);
    for(int m = 0; m < 2; m++) {g_mode_d_host_cache.batch_segments[m].swap(lease->batch_segments[m]);}
    g_mode_d_host_cache.iter_counts_host.swap(lease->iter_counts_host);
    g_mode_d_host_cache.iter_keep_flag.swap(lease->iter_keep_flag);
    g_mode_d_host_cache.iter_bad_status.swap(lease->iter_bad_status);
    const size_t stream_bytes = ModeDExchangeStream::retained_bytes();
    const size_t host_cap = (stream_bytes < MODE_D_HOST_CACHE_CAP) ? MODE_D_HOST_CACHE_CAP - stream_bytes : 0;
    if(mode_d_host_cache_bytes(g_mode_d_host_cache) > host_cap) {
        ModeDHostMetadataCache empty;
        g_mode_d_host_cache = std::move(empty);
    }
}

/* Give the round arena room for c envelopes (never less than it has).  The old arena is kept until the new one is
 * granted, so a refusal leaves the call exactly as it was.  Returns 0 when the arena holds c. */
static int mode_d_arena_grow(ModeDCallLease *lease, long long c, size_t query_bytes, size_t reply_bytes)
{
    ModeDRoundArena &a = lease->arena;
    if(c <= a.capacity) {return 0;}
    long long offset[MODE_D_ARENA_ROWS];
    const long long bytes = mode_d_arena_layout(c, query_bytes, reply_bytes, offset);
    if(bytes <= 0) {return 1;}
    ModeDLeasePool &pool = g_mode_d_lease_pool;
    char *base = nullptr; long long held = bytes;
    if(pool.arena && pool.arena_bytes >= bytes) {
        base = pool.arena; held = pool.arena_bytes; pool.arena = nullptr; pool.arena_bytes = 0;
        /* a pooled arena holds as many envelopes as its bytes lay out for this call's record sizes, within its limit */
        long long lo = c, hi = lease->plan.arena_capacity_limit;
        while(lo < hi) {
            const long long mid = lo + (hi - lo + 1) / 2;
            const long long need = mode_d_arena_layout(mid, query_bytes, reply_bytes, offset);
            if(need > 0 && need <= held) {lo = mid;} else {hi = mid - 1;}
        }
        c = lo;
        (void) mode_d_arena_layout(c, query_bytes, reply_bytes, offset);
    }
    else {
        if(lease->window_records && !gizmo_device_has_room((size_t) bytes, MODE_D_DEVICE_FREE_FRACTION)) {return 1;}
        base = (char *) gizmo_gpu_alloc_device((size_t) bytes, "ngl_moded_round_arena");
    }
    if(!base) {return 1;}
    if(a.base) {Kokkos::fence("mode_d_arena_grow"); gizmo_gpu_free_device_unfenced(a.base);}
    a.capacity = c; a.base = base; a.bytes = held;
    a.records = (ModeDExportRecord *) (base + offset[0]); a.records_spare = (ModeDExportRecord *) (base + offset[1]);
    a.scan = (int *) (base + offset[2]); a.first_record = (int *) (base + offset[3]);
    a.envelopes = base + offset[4];
    a.envelope_of = (int *) (base + offset[5]);
    a.replies = base + offset[6];
    return 0;
}

/* Give received-query batch m room for c queries (never less than it has).  The old buffers are kept until both new
 * ones are granted, so a refusal leaves the batch as it was and the round runs in more, smaller batches; rank-local,
 * so it is never a routing change.  Called between rounds, when nothing reads or writes the batch.  Returns 0 when
 * batch m holds c. */
static int mode_d_batch_grow(ModeDCallLease *lease, int m, long long c, size_t query_bytes, size_t reply_bytes)
{
    if(c <= lease->batch_capacity[m]) {return 0;}
    const long long query_total = mode_d_checked_product(c, (long long) query_bytes);
    const long long reply_total = mode_d_checked_product(c, (long long) reply_bytes);
    if(query_total <= 0 || reply_total <= 0) {return 1;}
    void *queries = gizmo_gpu_alloc_device((size_t) query_total, "ngl_moded_group_queries");
    void *replies = queries ? gizmo_gpu_alloc_device((size_t) reply_total, "ngl_moded_group_replies") : nullptr;
    if(!queries || !replies) {gizmo_gpu_free_device_unfenced(queries); return 1;}
    Kokkos::fence("mode_d_batch_grow");
    gizmo_gpu_free_device_unfenced(lease->group_queries[m]); gizmo_gpu_free_device_unfenced(lease->group_replies[m]);
    lease->group_queries[m] = queries; lease->group_replies[m] = replies; lease->batch_capacity[m] = c;
    lease->row_bytes[MODE_D_LEASE_GROUP_ROW + 2 * m] = query_total; lease->row_bytes[MODE_D_LEASE_GROUP_ROW + 2 * m + 1] = reply_total;
    return 0;
}

/* Size a Mode D call.  Returns 0 and fills *plan, or names (in *why) the first bound the call does not meet.
 * Rank-local: the active count differs between ranks, so the verdict is voted.  One task sizes nothing. */
static int mode_d_workspace_plan(long long num_active, size_t query_bytes, size_t reply_bytes,
                                 ModeDWorkspacePlan *plan, const char **why)
{
    *plan = ModeDWorkspacePlan{};
    if(NTask <= 1) {return 0;}
    /* Payloads move through the staging in messages of at most gx_mode_d_staging_max_message_bytes(), a header
     * and whole records: one record must fit in one. */
    const size_t room = gx_mode_d_staging_max_message_bytes() - sizeof(ModeDSegmentHeader);
    if(query_bytes > room || reply_bytes > room) {*why = "one query or reply record is larger than a staging message"; return 1;}
    const long long pair_bytes  = (long long) query_bytes + (long long) reply_bytes;
    const long long chunk_bytes = (long long) comm_chunk_bytes();
    plan->envelopes_per_round = chunk_bytes / pair_bytes;
    plan->worst_envelopes_per_active = mode_d_worst_envelopes_per_active();
    if(plan->worst_envelopes_per_active < 0) {*why = "its per-peer top-leaf tally could not be allocated"; return 1;}
    /* the arena's records are indexed by int */
    const long long index_limit = (long long) INT_MAX / NODELISTLENGTH;
    plan->arena_capacity_limit = (plan->envelopes_per_round < index_limit) ? plan->envelopes_per_round : index_limit;
    if(plan->arena_capacity_limit < plan->worst_envelopes_per_active) {
        *why = "one active's worst-case export does not fit in a communication chunk"; return 1;}
    plan->arena_min_envelopes = (num_active > 0) ? plan->worst_envelopes_per_active : 0;
    const size_t larger = (query_bytes > reply_bytes) ? query_bytes : reply_bytes;
    plan->segment_records = (long long) (room / larger);
    return 0;
}

/* The lease's device total at admission, from its one buffer table and the minimum arena; -1 when a size leaves
 * 64 bits. */
static long long mode_d_lease_device_bytes(ModeDCallLease *lease, long long num_active, size_t active_bytes, size_t accum_bytes,
                                           size_t query_bytes, size_t reply_bytes)
{
    ModeDLeaseBuffer rows[MODE_D_LEASE_BUFFERS];
    lease->buffers(rows, num_active, active_bytes, accum_bytes, query_bytes, reply_bytes);
    long long device = 0;
    for(const ModeDLeaseBuffer &row : rows) {device = (device < 0) ? -1 : mode_d_checked_sum(device, row.bytes);}
    if(lease->plan.arena_min_envelopes > 0 && device >= 0) {
        long long offset[MODE_D_ARENA_ROWS];
        device = mode_d_checked_sum(device, mode_d_arena_layout(lease->plan.arena_min_envelopes, query_bytes, reply_bytes, offset));
    }
    return device;
}

static bool mode_d_take_rows(ModeDCallLease *lease, long long num_active, size_t active_bytes,
                             size_t accum_bytes, size_t query_bytes, size_t reply_bytes)
{
    bool ok = true;
    ModeDLeaseBuffer rows[MODE_D_LEASE_BUFFERS];
    lease->buffers(rows, num_active, active_bytes, accum_bytes, query_bytes, reply_bytes);
    /* A buffer this call cannot need (zero bytes: no actives) is not allocated at all, and its slot stays null. */
    for(int k = 0; k < MODE_D_LEASE_BUFFERS; k++) {
        if(rows[k].bytes == 0) {continue;}
        *rows[k].slot = mode_d_pool_take(k, rows[k].bytes, rows[k].label, &lease->row_bytes[k]);
        ok = ok && (*rows[k].slot != nullptr);
    }
    return !ok;
}

/* Allocate every piece of a planned lease.  Returns 0 when all were granted; the caller releases a partial one. */
static int mode_d_lease_allocate(ModeDCallLease *lease, long long num_active, size_t active_bytes, size_t accum_bytes,
                                 size_t query_bytes, size_t reply_bytes)
{
    if(NTask <= 1) {return 0;}
    int ok = (lease->stream.reserve(NTask) == 0);
    try {
        mode_d_host_cache_take(lease);
        lease->peer_offsets.resize((size_t) NTask + 1);
        for(int m = 0; m < 2; m++) {lease->batch_segments[m].reserve((size_t) lease->plan.segment_records);}
        if(num_active > 0) {
            lease->iter_keep_flag.reserve((size_t) num_active);
            lease->iter_bad_status.reserve((size_t) num_active);
        }
        const size_t host_metadata_bytes = sizeof(ModeDCallLease::HostRoundMetadata)
                                         + (size_t)std::max<long long>(NTask + MODE_D_ROUND_HOST_INTS, 2 * lease->plan.iteration_subgroups) * sizeof(int);
        if(!g_mode_d_round_metadata_in_use) {
            if(g_mode_d_round_metadata_bytes < host_metadata_bytes) {
                mode_d_round_metadata_trim_if_idle();
                g_mode_d_round_metadata = gizmo_gpu_alloc_pinned_host(host_metadata_bytes, "ngl_moded_round_metadata");
                if(g_mode_d_round_metadata) {g_mode_d_round_metadata_bytes = host_metadata_bytes;}
            }
            if(g_mode_d_round_metadata) {
                g_mode_d_round_metadata_in_use = true;
                lease->host_round_metadata = (ModeDCallLease::HostRoundMetadata *) g_mode_d_round_metadata;
                lease->peer_counts = lease->host_round_metadata->peer_counts();
            }
        }
        if(!lease->host_round_metadata) {ok = 0;}
    } catch(const std::bad_alloc &) {ok = 0;}
    if(mode_d_take_rows(lease, num_active, active_bytes, accum_bytes, query_bytes, reply_bytes)) {ok = 0;}
    lease->flags = lease->per_peer ? lease->per_peer + NTask + 1 : nullptr;
    for(int m = 0; m < 2; m++) {
        /* what the (possibly pooled, larger) buffers hold, never less than one staging segment */
        const long long q_rows = lease->row_bytes[MODE_D_LEASE_GROUP_ROW + 2 * m] / (long long) query_bytes;
        const long long r_rows = lease->row_bytes[MODE_D_LEASE_GROUP_ROW + 2 * m + 1] / (long long) reply_bytes;
        lease->batch_capacity[m] = (lease->group_queries[m] && lease->group_replies[m]) ? ((q_rows < r_rows) ? q_rows : r_rows) : 0;
    }
    if(ok && lease->plan.arena_min_envelopes > 0) {ok = (mode_d_arena_grow(lease, lease->plan.arena_min_envelopes, query_bytes, reply_bytes) == 0);}
    if(ok) {
        char *base[ModeDSegmentStream::ROLES];
        for(int r = 0; r < ModeDSegmentStream::ROLES; r++) {base[r] = gx_mode_d_staging_slab(r, 0);}
        lease->stream.attach(base, gx_mode_d_staging_max_message_bytes());
    }
    return ok ? 0 : 1;
}

/* The ring's roles and slots are the stream's. */
static_assert((int) GX_MODE_D_QUERIES_OUT == (int) ModeDSegmentStream::QUERIES_OUT && (int) GX_MODE_D_QUERIES_IN == (int) ModeDSegmentStream::QUERIES_IN &&
              (int) GX_MODE_D_REPLIES_OUT == (int) ModeDSegmentStream::REPLIES_OUT && (int) GX_MODE_D_REPLIES_IN == (int) ModeDSegmentStream::REPLIES_IN,
              "the staging roles and the stream's roles are one numbering");
static_assert((int) ModeDSegmentStream::SLOTS == GX_MODE_D_SLOTS_PER_ROLE,
              "a role's slabs are exactly its slots, contiguous");

/* The collective verdict on a Mode D call.  A rank that cannot hold the call's storage (or the device would not
 * hold the top-leaf map) sends it to Mode B, which needs none of it (unless Mode B is switched off: then, as for a
 * tree refusal, the call keeps its usual path).  A rank whose tree cannot be described to the device keeps the
 * path the call had before Mode D was considered -- what such a refusal has always done -- and that class wins
 * when both occur.  A top-leaf map that does not describe the tree is a defect, and stops the run. */
enum class ModeDAdmission { Admitted, StorageRefused, TreeRefused };

static bool mode_d_reserve_window_packets(const GxDeviceTreeView &tree, long long max_batch);

/* Admit a Mode D call, collectively.  Plans, makes sure the persistent staging is held, allocates the whole
 * lease, prepares the tree and the top-leaf map, then votes once.  Every rank returns the same verdict; on any
 * refusal every rank's lease is already released, so the call proceeds holding nothing of Mode D.  If any rank's
 * staging allocation was refused, every rank gives it up and later calls are refused without asking again (the
 * latch is the same on every rank, so that refusal needs no vote); likewise a refused map, until the next build. */
static ModeDAdmission mode_d_admit(ModeDCallLease *lease, long long num_active, size_t active_bytes, size_t accum_bytes,
                                   size_t query_bytes, size_t reply_bytes, const char *caller,
                                   bool iterates_on_device, size_t scratch_bytes, int num_subgroups, int host_ok)
{
    if(gx_mode_d_staging_unavailable()) {return ModeDAdmission::StorageRefused;}
    NlrSplitPhase lease_split(g_nlr_split.admit_lease_s, ThisTask == 0);
    gx_mode_d_staging_init_slab_bytes();
    const char *why = nullptr;
    int tree_ok = 1, staging_ok = 1, map_granted = 1, map_wellformed = 1;
    /* GPU-aware MPI capability is agreed at startup. Vote locally available
     * windows and scratch in the existing lease collective before evaluating. */
    const bool vote_windows = NTask > 1 && gizmo_mpi_gpu_direct_enabled();
    const int window_records = GIZMO_LET_WINDOW_BYTES / std::max(query_bytes, reply_bytes);
    int ok = (mode_d_workspace_plan(num_active, query_bytes, reply_bytes, &lease->plan, &why) == 0);
    if(ok && !host_ok) {why = "its host per-slot state could not be allocated"; ok = 0;}
    lease->plan.iteration_actives = iterates_on_device ? num_active : 0;
    lease->plan.scratch_bytes = (long long) scratch_bytes;
    lease->plan.iteration_subgroups = iterates_on_device ? num_subgroups : 0;
    if(ok) {
        lease->plan.device_bytes = mode_d_lease_device_bytes(lease, num_active, active_bytes, accum_bytes, query_bytes, reply_bytes);
        if(lease->plan.device_bytes < 0) {why = "the call's storage size leaves 64-bit range"; ok = 0;}
    }
    /* One task sends no messages, so it holds no staging. */
    if(ok && NTask > 1) {staging_ok = (gx_mode_d_staging_acquire() == 0); if(!staging_ok) {why = "its pinned staging could not be allocated"; ok = 0;}}
    if(ok) {
        ModeDLeaseBuffer rows[MODE_D_LEASE_BUFFERS];
        lease->buffers(rows, num_active, active_bytes, accum_bytes, query_bytes, reply_bytes);
        long long row_bytes[MODE_D_LEASE_BUFFERS], offset[MODE_D_ARENA_ROWS];
        for(int k = 0; k < MODE_D_LEASE_BUFFERS; k++) {row_bytes[k] = rows[k].bytes;}
        const long long arena_bytes = (lease->plan.arena_min_envelopes > 0) ? mode_d_arena_layout(lease->plan.arena_min_envelopes, query_bytes, reply_bytes, offset) : 0;
        const long long fresh = mode_d_pool_shortfall(row_bytes, arena_bytes);
        const bool room = fresh >= 0 && (!fresh || gizmo_device_has_room((size_t) fresh, MODE_D_DEVICE_FREE_FRACTION));
        if(!room) {why = "the device has no room for its workspace"; ok = 0;}
    }
    if(ok && mode_d_lease_allocate(lease, num_active, active_bytes, accum_bytes, query_bytes, reply_bytes) != 0) {why = "its workspace could not be allocated"; ok = 0;}
    lease_split.finish();
    NlrSplitPhase prep_split(g_nlr_split.admit_prep_s, ThisTask == 0);
    /* The tree preparation repairs state and is the expensive half: only a rank holding its
     * storage pays for it.  It reports its own reasons when it declines. */
    if(ok) {
        NlrSplitPhase tree_split(g_nlr_admit_tree_s, ThisTask == 0);
        tree_ok = (gx_device_fused_walk_prepare(&lease->tree, caller) == 0);
        lease->epoch_held = tree_ok;
        ok = tree_ok;
    }
    if(ok && NTask > 1) {
        NlrSplitPhase map_split(g_nlr_admit_map_s, ThisTask == 0);
        const int status = gx_top_leaf_map_acquire(&lease->tree, &lease->map);
        if(status == GX_TOP_LEAF_MAP_REFUSED) {map_granted = 0; why = "the device would not hold its top-leaf map"; ok = 0;}
        if(status == GX_TOP_LEAF_MAP_MALFORMED) {map_wellformed = 0; why = "its top-leaf map does not describe the tree"; ok = 0;}
    }
    prep_split.finish();
    int window_ok = 0;
    if(vote_windows && ok && window_records > 0 && !gizmo_gpu_default_space_is_host()) {
        NlrSplitPhase device_lease_split(g_nlr_split.admit_lease_s, ThisTask == 0);
        try {
            window_ok = gizmo_gpu_let_mpi_windows(&lease->windows)
                && g_mode_d_window_exchange.reserve(NTask, GizmoNodeComm)
                && mode_d_reserve_window_packets(lease->tree, num_active + window_records);
        } catch(...) {window_ok = 0;}
    }
    int local[6] = {ok, tree_ok, staging_ok, map_granted, map_wellformed, window_ok}, all[6] = {};
    {
        NlrSplitPhase vote_split(g_nlr_split.admit_vote_s, ThisTask == 0);
        MPI_Allreduce(local, all, vote_windows ? 6 : 5, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    }
    if(!all[4]) {
        /* Every rank is here, in step.  Nothing of Mode D is held across the stop, which drains at once. */
        lease->release();
        gx_top_leaf_map_discard_for_tree();
        if(!map_wellformed) {
            printf("%s: task %d: the domain's top leaves do not describe this rank's tree (a leaf outside the node range, "
                   "not a top-level node, mapped twice, or owned by no task); stopping.\n", caller, ThisTask);
            fflush(stdout);
        }
        endrun(90001041);
        gizmo_exit_bad_stop_if_requested("nlr:mode_d_map");
        return ModeDAdmission::TreeRefused;   /* not reached: the stop above finalizes every rank */
    }
    /* Reported after the vote, so it names where the call actually went; each distinct reason the
     * first time it occurs. */
    if(why) {
        /* Room for every reason this admission can give (twelve); were it ever full, nothing more
         * is printed, so no reason can repeat on every call. */
        static const char *reported_reasons[16] = {nullptr};
        int seen = 0, k = 0;
        for(; k < 16 && reported_reasons[k]; k++) {if(reported_reasons[k] == why) {seen = 1; break;}}
        if(!seen && k < 16) {
            reported_reasons[k] = why;
            printf("%s: task %d declines a device-resident call: %s (%.1f MB device, %.1f MB pinned staging); "
                   "a call declined this way %s on every rank\n",
                   caller, ThisTask, why, (lease->plan.device_bytes > 0 ? lease->plan.device_bytes : 0) / (1024.0 * 1024.0),
                   (double) gx_mode_d_staging_bytes() / (1024.0 * 1024.0),
                   all[1] ? "goes to Mode B (or keeps its usual path if Mode B is switched off)"
                          : "keeps the path it had before Mode D (another task could not describe its tree)");
            fflush(stdout);
        }
    }
    if(all[0]) {
        if(vote_windows) {
            lease->window_records = all[5] ? window_records : 0;
            lease->window_declined = !all[5];
        }
        return ModeDAdmission::Admitted;
    }
    lease->release();
    if(!all[2]) {gx_mode_d_staging_mark_unavailable();}
    if(!all[3]) {gx_top_leaf_map_discard_for_tree();}
    return all[1] ? ModeDAdmission::StorageRefused : ModeDAdmission::TreeRefused;
}

/* Helper: compile-time member detector for SupportsSubgroups (default false). */
template <typename Spec, typename = void>
struct nlr_supports_subgroups : std::false_type {};
template <typename Spec>
struct nlr_supports_subgroups<Spec, std::void_t<typename Spec::SupportsSubgroups>>
    : Spec::SupportsSubgroups {};

template <typename Spec>
static ModeDAdmission mode_d_admit_for(ModeDCallLease *lease, int num_active, int num_subgroups = 1, int host_ok = 1)
{
    size_t scratch_bytes = 0;
    if constexpr (nlr_mode_d_iterates_on_device_v<Spec>) {scratch_bytes = sizeof(typename Spec::IterScratch);}
    return mode_d_admit(lease, num_active, sizeof(typename Spec::ActiveData), sizeof(typename Spec::AccumData),
                        sizeof(NlrQueryEnvelope<typename Spec::ActiveData>),
                        sizeof(NlrReplyEnvelope<typename Spec::AccumData>), Spec::loop_name,
                        nlr_mode_d_iterates_on_device_v<Spec>, scratch_bytes, num_subgroups, host_ok);
}

template <typename Spec>
void run_neighbor_loop(const neighbor_loop_args& args_in)
{
    /* The one live argument view for this call.  A ghost import can raise the particle
     * capacity and move P[]/CellP[], so the cached base pointers are refreshed in this
     * object below; every later reader sees the current values.  There is deliberately no
     * second, unrefreshed copy in scope -- reading a stale P[] reads freed storage. */
    neighbor_loop_args args = args_in;

    /* ---- Compile-time spec consistency ---- */

    /* WritePattern ↔ AccumData/ScatterData consistency. */
    static_assert(Spec::write_pattern != WritePattern::ActiveReduceOnly ||
                  std::is_same<typename Spec::ScatterData, NoScatter>::value,
        "ActiveReduceOnly requires ScatterData == NoScatter");
    static_assert(Spec::write_pattern != WritePattern::NeighborScatter ||
                  std::is_same<typename Spec::AccumData, NoAccum>::value,
        "NeighborScatter requires AccumData == NoAccum");

    /* POD/device-copy contract — captured by value into Kokkos lambdas
     * and/or staged into UVM arrays. Trivially-copyable is the binding
     * requirement. */
    static_assert(std::is_trivially_copyable<typename Spec::CallScalars>::value,
        "Spec::CallScalars must be trivially-copyable (lambda capture by value)");
    static_assert(std::is_trivially_copyable<typename Spec::ActiveData>::value,
        "Spec::ActiveData must be trivially-copyable (UVM-staged)");
    static_assert(std::is_trivially_copyable<typename Spec::NeighborData>::value,
        "Spec::NeighborData must be trivially-copyable (built per-pair on device)");
    static_assert(std::is_trivially_copyable<typename Spec::AccumData>::value,
        "Spec::AccumData must be trivially-copyable (UVM-staged)");

    /* ---- Dispatch ----
     *
     * Selection precedence (highest first):
     *   1. args.dispatch_override = A -> Mode A unconditionally.
     *   2. args.dispatch_override = B -> Mode B (local if NTask==1, remote else).
     *   3. Threshold dispatch: if (sum_active>0 && sum_active<=TS &&
     *      max_active<=TM) → Mode B; else Mode A. Hierarchy of TS/TM:
     *      parameterfile NeighborLoopModeBThreshold{Sum,Max} >
     *      Spec::modeb_threshold_{sum,max} constexpr defaults (64/64 today).
     *      Setting the parameterfile pair above every active count selects
     *      Mode B for the whole run; setting it to 0 selects Mode A.
     *
     * Note (active-epoch caveat): Mode B host-frozen actives[] are
     * NOT bit-equivalent to Mode A's device-staged post-neighbor-list-build
     * actives. The two modes therefore need not agree bit-for-bit on which
     * particles a call treats as active; consistency between them is a
     * property of the dispatch policy, not of this helper.
     */
    /* Dispatch priority: args.dispatch_override > adaptive threshold.
     * The args field is the corridor mode-decision hook (hydro_corridor.cc): when
     * a corridor consumer sets this to force coherent Mode A or Mode B across the
     * whole hydro corridor (cellcorrections/gradients/hydro_force), the per-call
     * override wins so corridor coherence is enforced, not advisory. */
    const NlrForceMode force_mode = args.dispatch_override;
    const bool force_a   = (force_mode == NlrForceMode::A);
    const bool force_b   = (force_mode == NlrForceMode::B);

    /* Threshold dispatch. Allreduce sum + max of args.num_active, with the
     * rank-local Mode D bound carried in the maximum reduction.
     * Skipped when the caller supplied a dispatch override (cheap path), which
     * is why the global count is not available on every path: it is computed
     * only where something needs it — the threshold decision itself, and the
     * globally-zero-active return below. It is never computed merely to report it.
     * Summed in 64 bits: the total over ranks can exceed 2^31. */
    bool select_mode_b = force_b;
    /* Mode D is asked for only on the threshold path: an override is honoured
     * as given. */
    NlrMode selected_mode = force_b ? NlrMode::B : NlrMode::A;
    long long global_num_active = -1;       /* -1 = not computed on this path */
    if(!force_a && !force_b) {
        long long entry_global[4] = {};
        nlr_entry_counts(args.num_active, entry_global);
        const long long sum_act = entry_global[0];
        const int max_act = (int) entry_global[1], agreed_d_rank_bound = (int) entry_global[2];
        global_num_active = sum_act;
        selected_mode = nlr_select_mode<Spec>(sum_act, max_act, agreed_d_rank_bound);
        select_mode_b = (selected_mode == NlrMode::B);
    } else if(force_b) {
        if(!args.global_active_known_nonempty) {
            /* Forced Mode B skipped the dispatch Allreduce; piggyback pending controlled-stop
             * status onto the global active-count reduction so all ranks bail out cleanly
             * before allocating any Mode B scratch if any rank already recorded a stop. */
            const long long local_b[2] = {
                (long long)args.num_active,
                (gizmo_controlled_stop_local_reason() != NULL) ? 1LL : 0LL
            };
            long long sum_b[2] = {0, 0};
            MPI_Allreduce(local_b, sum_b, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            if(sum_b[1] > 0) {return;}
            global_num_active = sum_b[0];
        }
    }
    /* Globally-zero-active call: do NO neighbor work. global_num_active is the
     * dispatch Allreduce of active particles (set on the threshold + force-B
     * paths), so it is identical on every rank -> this return is collective-
     * symmetric (all ranks return together, skipping the Mode-A ghost import /
     * writeback / cleanup as a matched set). NOT the banned local num_active==0
     * early return: the condition is GLOBAL. Without it, a zero-active call
     * falls to Mode A and fires a spurious ghost import with nothing to compute.
     * The forced-Mode-A path does not compute the count, so it does not reach
     * this and still pays that import; giving it the saving means giving it a
     * collective it does not otherwise need, which is a separate decision. */
    if(global_num_active == 0) {
        return;
    }

    /* Compute the execution plan from the dispatch decision. Path is the
     * single-source-of-truth; predicates derive from it. */
    NeighborLoopPlan plan;
    if(force_a) {
        plan.path = NeighborLoopPlan::Path::ModeA_GpuNgl;
    } else if(force_b || select_mode_b) {
        plan.path = (NTask > 1) ? NeighborLoopPlan::Path::ModeB_Remote
                                : NeighborLoopPlan::Path::ModeB_Local;
    } else {
        plan.path = NeighborLoopPlan::Path::ModeA_GpuNgl;
    }

    /* A loop whose kernel reads neighbour state it is itself changing needs the
     * live particle, which a ghost copy is not (nlr_spec_needs_live_neighbours).
     * It is answered where its neighbours live: on the device below when the
     * tree can be described there, by the host walker otherwise. */
    if constexpr (nlr_spec_needs_live_neighbours_v<Spec>) {
        if(plan.path == NeighborLoopPlan::Path::ModeA_GpuNgl) {
            plan.path = (NTask > 1) ? NeighborLoopPlan::Path::ModeB_Remote
                                    : NeighborLoopPlan::Path::ModeB_Local;
        }
    }
    /* Everything a Mode D call holds, released on every way out of this function (see the
     * lease).  Declared here so it outlives the decision below and the execution further down. */
    NlrSplitPhase admit_split(g_nlr_split.admit_s, ThisTask == 0 && selected_mode == NlrMode::D
                              && args.external_csr == nullptr && nlr_spec_mode_d_eligible_v<Spec>);
    ModeDCallLease mode_d_lease;
    /* Mode D takes the calls nlr_select_mode gives it, when every rank is admitted -- the
     * same decision the iterative driver makes, and for the same reasons (stated there).  A
     * caller-owned neighbour list is Mode A by construction.  The admission is collective;
     * the mode was chosen from a collective too, so every rank reaches it.  A refused call
     * holds nothing of Mode D; where it goes is mode_d_admit's verdict. */
    if constexpr (nlr_spec_mode_d_eligible_v<Spec>) {
        if(selected_mode == NlrMode::D && args.external_csr == nullptr) {
            const ModeDAdmission verdict = mode_d_admit_for<Spec>(&mode_d_lease, args.num_active);
            if(verdict == ModeDAdmission::Admitted) {plan.path = NeighborLoopPlan::Path::ModeD_DeviceFused;}
            else if(verdict == ModeDAdmission::StorageRefused && nlr_mode_b_switched_on<Spec>()) {
                plan.path = (NTask > 1) ? NeighborLoopPlan::Path::ModeB_Remote : NeighborLoopPlan::Path::ModeB_Local;}
        }
    }


    NlrSplitPhase setup_split(g_nlr_split.admit_setup_s, admit_split.total != nullptr);
    /* ---- Stage radii once ---- */
    /* Computed via Spec::search_radius. When an external CSR supplies exact
     * pre-gathered unscaled KernelRadius values for a Spec whose search_radius
     * is identically (double)P[i].KernelRadius, reuse them directly to avoid a
     * host XNACK sweep over HBM P[]; run_mode_a still copies them into radii_uvm
     * and enforces the full external-CSR contract. */
    std::vector<double> radii;
    const double *radii_ptr = nullptr;
    bool reuse_csr_radii = false;
    if constexpr (nlr_spec_search_radius_is_kernel_radius_v<Spec>) {
        if(args.external_csr != nullptr
           && plan.path == NeighborLoopPlan::Path::ModeA_GpuNgl
           && args.external_csr->unscaled_radii != nullptr
           && args.external_csr->num_active == args.num_active
           && (args.active_row_order
               ? args.active_row_order == args.external_csr->row_order
                 && args.device_active_list == args.external_csr->device_active_indices
               : args.external_csr->active_indices == args.active_list))
        {
            radii_ptr = args.external_csr->unscaled_radii;
            reuse_csr_radii = true;
        }
    }
    if(!reuse_csr_radii) {
        if(args.active_row_order && args.num_active > 0 && !args.active_list) {
            args.active_list = gizmo_hydro_corridor_host_rows_for_csr(
                args.external_csr, args.active_row_order, Spec::loop_name);
            if(!args.active_list) {args.num_active = 0;}
        }
        radii.resize((size_t) args.num_active);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) args.num_active))
#endif
        for(int aa = 0; aa < args.num_active; ++aa) {
            radii[aa] = Spec::search_radius(args, aa, args.active_list[aa]);
        }
        radii_ptr = radii.data();
    }
    /* Neighbours whose motion this loop changes are raised when the call ends.
     * Host-only Mode B paths skip the GPU fence unless the Spec can launch Mode-B
     * device pair evaluation that marks motion targets on device. */
    const int motion_needs_device_fence =
        ((plan.path == NeighborLoopPlan::Path::ModeB_Local ||
          plan.path == NeighborLoopPlan::Path::ModeB_Remote) &&
         !(nlr_spec_mode_b_device_eval_supported_v<Spec> && nlr_spec_writes_neighbour_motion_v<Spec>)) ? 0 : 1;
    NlrMotionTargetScope<Spec> motion_target_scope(motion_needs_device_fence);
    struct NlrAdaptiveTimerGuard {
        double t0;
        int on_device;
        ~NlrAdaptiveTimerGuard() { gizmo_particle_storage_note_consumer_time(on_device, timediff(t0, my_second())); }
    };
    const int nlr_on_device = (plan.path == NeighborLoopPlan::Path::ModeA_GpuNgl ||
                               plan.path == NeighborLoopPlan::Path::ModeD_DeviceFused) ? 1 : 0;
    NlrAdaptiveTimerGuard adaptive_timer_guard{my_second(), nlr_on_device};

    /* ---- Hard-corridor counter snapshot (always-on, every build) ---- */
    /* Mode B paths must NOT enter move_particles, ghost_exchange_impl, or
     * gpu_particles_arena_acquire, and must NOT mutate NumPart. Counters
     * live in declarations/lifecycle_counters.h, incremented at API entry
     * by the owner TUs. */
    const uint64_t s_drift0 = g_global_drift_counter;
    const uint64_t s_ghost0 = g_ghost_import_counter;
    const uint64_t s_arena0 = g_gpu_arena_acquire_counter;
    const int      s_np0    = NumPart;


    /* ---- Path-conditional prep on imported-ghost paths ---- */
    /* Mode A's substrate today satisfies its freshness + neighbor-pool
     * requirements via gizmo_request_filtered_ghost_import_fresh (full
     * global drift + ghost import). Mode B paths skip this entirely;
     * peer-local pool + lazy candidate drift is sufficient. The dt_prep_import
     * timer is 0 for Mode B paths (genuine 0 — the API isn't called).
     *
     * Caller-owned ghost pool (external_csr non-null): the caller imported
     * the pool the CSR indexes and owns its lifetime — skip the import (a
     * fresh import could renumber ghost slots under the CSR) and, below, the
     * cleanup. Contract enforced loudly here; see neighbor_loop_runner.h. */
    if(args.external_csr != nullptr && !nlr_path_uses_imported_ghosts(plan.path)) {
        /* external_csr is a Mode-A-only input; a Mode B dispatch with a CSR
         * supplied means the caller's dispatch_override and CSR provisioning
         * disagree — fail loudly rather than silently ignoring the CSR. */
        fprintf(stderr, "[neighbor_loop_runner rank=%d caller=%s] external_csr supplied but "
                "dispatch selected a Mode B path — caller contract violation.\n",
                ThisTask, Spec::loop_name);
        fflush(stderr);
        endrun(7312);
    }
    NlrOrderedSourceRows source_rows;
    if(nlr_path_uses_imported_ghosts(plan.path)) {
        if(nlr_caller_owns_ghost_pool(args)) {
            nlr_check_caller_owned_ghost_pool(args, Spec::loop_name);
        } else {
            GizmoPreparedGhostImport try_prepared = nullptr;
            void *prepared_context = nullptr;
#ifdef SINK_PARTICLES
            NlrPreparedImport prep{args, radii_ptr, source_rows, plan.path == NeighborLoopPlan::Path::ModeA_GpuNgl};
            if constexpr (nlr_sink_ordered_import_v<Spec>) {
                if(NTask > 1 && !gizmo_gpu_default_space_is_host()) {
                    try_prepared = nlr_try_prepared_import;
                    prepared_context = &prep;
                }
            }
#endif
            gizmo_request_filtered_ghost_import_fresh(Spec::loop_name,
                                                       Spec::search_mode,
                                                       nlr_effective_neighbor_type_mask(args, Spec::neighbor_type_mask),
                                                       args.active_list,
                                                       args.num_active,
                                                       radii_ptr,
                                                       args.ghost_safety_factor,
                                                       Spec::radius_policy,
                                                       nlr_spec_symmetric_j_radius_scale<Spec>(),
                                                       try_prepared,
                                                       prepared_context);
            /* Ghost import grew NumPart and may have realloc'd P/CellP. Refresh
             * the runner's data view; only paths that imported ghosts read this
             * extended view (Mode B paths use the original args via copy). */
            args.num_total = NumPart;
            args.P         = P;
            args.CellP     = (gizmo_host_all_ptr()->TotN_gas > 0) ? CellP : nullptr;
        }
    }

    // Reuse ordered rows only while the post-import local layout matches their lease.
#ifdef SINK_PARTICLES
    if constexpr (nlr_sink_ordered_import_v<Spec>) {
        if(!args.external_csr && plan.path == NeighborLoopPlan::Path::ModeA_GpuNgl) {
#ifdef OTH_W43B2_PREPARED_TRACE
            const bool reused = source_rows.usable(args);
#endif
            source_rows.publish(args, radii_ptr);
#ifdef OTH_W43B2_PREPARED_TRACE
            if(ThisTask == 0 && source_rows.usable(args)) {
                printf("[NLR_ORDERED_SOURCE_ROWS] caller=%s count=%d reused=%d\n",
                       Spec::loop_name, source_rows.count, reused ? 1 : 0);
            }
#endif
        }
    }
#endif

    /* ---- Spec lifecycle hooks (begin) ---- */
    /* Mode A imported-ghost ordering invariant (two channels: detector +
     * writeback). The Spec's writeback_begin/_end body is the per-flag
     * #ifdef union of all enabled physics-flag writebacks for that loop:
     *
     *   request_filtered_ghost_import_fresh  (above)
     *   ghost_write_detector_begin           (this hook)
     *   ghost_writeback_begin                (this hook; per-flag union)
     *   <run_mode_a kernel>
     *   ghost_writeback_end                  (reverse order, below)
     *   ghost_write_detector_end
     *   ghost_exchange_cleanup               (below)
     *
     * Each dispatch helper checks both the Spec's `uses_*` trait AND the
     * path-imports-ghosts predicate; on Mode B paths the predicate is
     * false and all four hook calls compile to no-ops. */
    nlr_dispatch_ghost_write_detector_begin<Spec>(args, plan);
    nlr_dispatch_ghost_writeback_begin<Spec>(args, plan);

    /* ---- Path dispatch ---- */
    setup_split.finish();
    admit_split.finish();
    const bool split_mode_b = (plan.path == NeighborLoopPlan::Path::ModeB_Local ||
                               plan.path == NeighborLoopPlan::Path::ModeB_Remote);
    const bool measure_split = ThisTask == 0 && (split_mode_b || plan.path == NeighborLoopPlan::Path::ModeD_DeviceFused);
    const double split_t0 = measure_split ? MPI_Wtime() : 0.0;
    switch(plan.path) {
        case NeighborLoopPlan::Path::ModeA_GpuNgl:
            run_mode_a<Spec>(args, radii_ptr, source_rows);
            break;
        case NeighborLoopPlan::Path::ModeB_Local:
            run_mode_b_local<Spec>(args, radii_ptr);
            break;
        case NeighborLoopPlan::Path::ModeB_Remote:
            run_mode_b_remote<Spec>(args, radii_ptr);
            break;
        case NeighborLoopPlan::Path::ModeD_DeviceFused:
            if constexpr (nlr_spec_mode_d_eligible_v<Spec>) {
                run_mode_d<Spec>(args, radii_ptr, mode_d_lease, mode_d_lease.tree);
            } else {
                /* Never chosen without the eligibility above. */
                endrun(90001032);
            }
            break;
    }
    if(measure_split) {nlr_split_record_dispatch(split_mode_b, split_t0);}

    /* ---- Spec lifecycle hooks (end, reverse order) ---- */
    nlr_dispatch_ghost_writeback_end<Spec>(args, plan);
    nlr_dispatch_ghost_write_detector_end<Spec>(args, plan);

    /* ---- Imported-ghost cleanup ---- */
    /* Caller-owned pools (external_csr) outlive this call — the caller tears
     * them down at the end of its span; skip cleanup here. See
     * neighbor_loop_runner.h. */
    if(nlr_path_uses_imported_ghosts(plan.path) && NTask > 1) {
        if(!nlr_caller_owns_ghost_pool(args)) {
            ghost_exchange_cleanup();
        }
    }

    /* ---- Hard-corridor enforcement (Mode B paths) ---- */
    /* HARD ABORT on any counter advance or NumPart change across the path
     * body. Always-on; cheap (4 uint64 compares + one int compare). */
    if(plan.path == NeighborLoopPlan::Path::ModeB_Local ||
       plan.path == NeighborLoopPlan::Path::ModeB_Remote) {
        const bool drift_violation = (g_global_drift_counter      != s_drift0);
        const bool ghost_violation = (g_ghost_import_counter      != s_ghost0);
        const bool arena_violation = (g_gpu_arena_acquire_counter != s_arena0);
        const bool np_violation    = (NumPart != s_np0);
        if(drift_violation || ghost_violation || arena_violation || np_violation) {
            int rank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            fprintf(stderr,
                    "[NLR CORRIDOR ABORT rank=%d caller=%s path=%s] Mode B path "
                    "violated tiny-N corridor invariant during run_neighbor_loop. "
                    "Counter deltas: drift=%llu ghost=%llu arena=%llu NumPart_pre=%d NumPart_post=%d\n",
                    rank, Spec::loop_name, nlr_path_label(plan.path),
                    (unsigned long long)(g_global_drift_counter - s_drift0),
                    (unsigned long long)(g_ghost_import_counter - s_ghost0),
                    (unsigned long long)(g_gpu_arena_acquire_counter - s_arena0),
                    s_np0, NumPart);
            fflush(stderr);
            /* one-shot self-check at runner end (no loop); local PHASE0 emit + return
             * follow, no intervening collective -- soft bad-stop + fall through, drains
             * at the next phase-boundary poll. */
            endrun(81036);
        }
    }

}

/* ============================================================================
 * run_neighbor_loop_iterative<Spec> — iterative entry point.
 *
 * Compile-time spec consistency:
 *   - IterControl == Iterative
 *   - IterScratch trivially copyable
 *   - max_iters >= 1; mode_a_csr_buffer_factor > 1.0
 *   - Spec::after_iter declared and callable (clean diagnostic naming the
 *     missing member if forgot)
 *
 * Runtime checks (fire BEFORE any arena/ghost/session touch):
 *   - num_subgroups >= 1 (caller short-circuits if globally empty)
 *   - num_subgroups > 1 requires Spec::SupportsSubgroups::value
 * ========================================================================== */

/* ============================================================================
 * NlrIterDriver<Spec> — constructor + destructor.
 * ========================================================================== */
template <typename Spec>
static bool nlr_iter_allocate_host_state(NlrIterDriver<Spec>& drv, int sg)
{
    using IterScratch = typename Spec::IterScratch;
    using AccumData = typename Spec::AccumData;
    const int n = drv.args.subgroups[sg].num_active_local;
    if(n <= 0 || drv.accum_uvm[sg]) {return true;}

    /* Scratch is host-only. Accum, radii and live slots are touched on device only
     * by Mode A's cached-CSR kernels (Mode B stays on the host and Mode D uses
     * its own device workspace). Keeping host-only arrays in plain host memory
     * avoids per-call SharedSpace allocation/free fences and UVM page faults. */
    drv.scratch_uvm[sg]    = new (std::nothrow) IterScratch[n];
    if (drv.radii_active_on_host) {
        drv.accum_uvm  [sg]    = new (std::nothrow) AccumData[n];
        drv.radii_uvm  [sg]    = new (std::nothrow) double[n];
        drv.active_set_uvm[sg] = new (std::nothrow) int[n];
    } else {
        drv.accum_uvm  [sg]    = (AccumData *) nlr_shared_alloc_bytes((size_t) n * sizeof(AccumData), "modea_accum_data");
        drv.radii_uvm  [sg]    = (double    *) nlr_shared_alloc_bytes((size_t) n * sizeof(double), "modea_radii");
        drv.active_set_uvm[sg] = (int       *) nlr_shared_alloc_bytes((size_t) n * sizeof(int), "modea_active_set");
    }
    if(drv.scratch_uvm[sg] && drv.accum_uvm[sg] && drv.radii_uvm[sg] && drv.active_set_uvm[sg]) {return true;}
    delete[] drv.scratch_uvm[sg];
    if(drv.radii_active_on_host) {
        delete[] drv.accum_uvm[sg];
        delete[] drv.radii_uvm[sg];
        delete[] drv.active_set_uvm[sg];
    } else {
        if(drv.accum_uvm[sg]) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drv.accum_uvm[sg]);}
        if(drv.radii_uvm[sg]) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drv.radii_uvm[sg]);}
        if(drv.active_set_uvm[sg]) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drv.active_set_uvm[sg]);}
    }
    drv.scratch_uvm[sg] = nullptr;
    drv.accum_uvm[sg] = nullptr;
    drv.radii_uvm[sg] = nullptr;
    drv.active_set_uvm[sg] = nullptr;
    return false;
}

template <typename Spec>
static void nlr_iter_stop_no_host_state(int n)
{
    nlr_stop_no_staging_memory(Spec::loop_name, "the per-subgroup iteration state",
        (size_t) n * (sizeof(typename Spec::IterScratch) + sizeof(typename Spec::AccumData) + sizeof(double) + sizeof(int)));
}

static void nlr_materialize_iter_active_rows(neighbor_loop_args_iterative &args)
{
    if(!args.active_host_storage || args.num_active == 0 || args.active_list) {return;}
    try {
        auto &storage = *args.active_host_storage;
        storage.resize(args.num_active);
        if(!args.device_active_list || args.active_layout.generation != particle_arena::layout_stamp().generation
           || !gizmo_gpu_copy_from_device_staged(storage.data(), args.device_active_list,
                                                (size_t)args.num_active * sizeof(int))) {
            gizmo_fatal_hard_exit_reviewed(7713, "iterative host dispatch could not materialize device rows",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        args.active_list = storage.data();
        int offset = 0;
        for(int sg = 0; sg < args.num_subgroups; ++sg) {
            args.subgroups[sg].active_indices = args.active_list + offset;
            offset += args.subgroups[sg].num_active_local;
        }
        OTH_HOT_DEP_IF(args.num_active > 0);
    } catch(const std::bad_alloc &) {
        gizmo_fatal_hard_exit_reviewed(7713, "iterative host dispatch could not reserve active row storage",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
}

template <typename Spec>
NlrIterDriver<Spec>::NlrIterDriver(neighbor_loop_args_iterative& a,
                                   const typename Spec::CallScalars& s,
                                   bool device_radii_active,
                                   bool skip_host_radii_seed,
                                   bool defer_host_buffers)
    : args(a), cs(s), iter_index(0),
      local_active_total(0), global_active_total(-1),
      local_active_per_sg (a.num_subgroups, 0),
      global_active_per_sg(a.num_subgroups, 0),
      scratch_uvm(a.num_subgroups, nullptr),
      accum_uvm  (a.num_subgroups, nullptr),
      radii_uvm  (a.num_subgroups, nullptr),
      active_set_uvm  (a.num_subgroups, nullptr),
      active_set_size (a.num_subgroups, 0),
      call_slot_base  (a.num_subgroups, 0),
      radii_active_on_host(!device_radii_active),
      host_radii_seeded(!skip_host_radii_seed),
      host_buffers_deferred(defer_host_buffers && !device_radii_active && skip_host_radii_seed),
      /* Mode A iterative cached-CSR state: zero-init per subgroup;
       * UVM allocations land lazily on first Mode A iter dispatch. */
      mode_a_cached_gnl       (a.num_subgroups, gpu_neighbor_list_t{}),
      mode_a_csr_offset_lookup(a.num_subgroups, nullptr),
      mode_a_csr_buffered_h   (a.num_subgroups, nullptr),
      mode_a_csr_valid        (a.num_subgroups, false),
      mode_a_d_actives        (nullptr),
      mode_a_d_actives_cap    (0),
      mode_a_iter_slots       (nullptr),
      mode_a_iter_slots_cap   (0)
{
    using IterScratch = typename Spec::IterScratch;

    /* Build a base neighbor_loop_args view per subgroup so we can call
     * Spec::search_radius for each (subgroup, slot, particle index) tuple.
     * search_radius is host-only and predates any drift / arena work. */
    /* Where each subgroup's entries sit in the call's active_list, which is the
     * layout a Spec's call-level per-active staging is in (NlrSubgroup). A
     * caller that hands in a list which is not the ordered concatenation of its
     * subgroups would have every Spec that stages per-active state read another
     * particle's record, so the identity is checked here rather than assumed. */
    {
        int base = 0;
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            const NlrSubgroup& sgr = args.subgroups[sg];
            call_slot_base[sg] = base;
            base += (sgr.num_active_local > 0) ? sgr.num_active_local : 0;
        }
        bool consistent = (base == args.num_active);
        for (int sg = 0; consistent && sg < args.num_subgroups; sg++) {
            const NlrSubgroup& sgr = args.subgroups[sg];
            if (sgr.num_active_local <= 0) {continue;}
            if(!args.active_list && !sgr.active_indices && args.device_active_list && !host_radii_seeded) {continue;}
            if(!args.active_list || !sgr.active_indices) {consistent = false; break;}
            if(sgr.active_indices == args.active_list + call_slot_base[sg]) {continue;}
            for (int k = 0; k < sgr.num_active_local; k++) {
                if (args.active_list[call_slot_base[sg] + k] != sgr.active_indices[k]) {consistent = false; break;}
            }
        }
        if (!consistent) {
            fprintf(stderr, "[NlrIterDriver<%s>] FATAL: active_list (%d entries) is not the ordered "
                            "concatenation of the %d subgroups' active_indices; per-active staging "
                            "would be read against the wrong particles.\n",
                    Spec::loop_name, args.num_active, args.num_subgroups);
            fflush(stderr);
            endrun(90001031);
        }
    }

    if (host_buffers_deferred) {
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            const int n = args.subgroups[sg].num_active_local;
            active_set_size[sg] = n;
            if (n > 0) {local_active_total += n;}
        }
        return;
    }

    for (int sg = 0; sg < args.num_subgroups; sg++) {
        const NlrSubgroup& sgr = args.subgroups[sg];
        const int n = sgr.num_active_local;
        active_set_size[sg] = n;
        if (n <= 0) continue;     /* leave pointers as nullptr; pair_kernel is no-op */

        /* Resident iteration seeds and owns the state until a host path
         * requests it. Hooks that inspect driver arrays keep eager storage. */
        if constexpr (nlr_spec_has_device_iterative_writeback_v<Spec> &&
                      !nlr_spec_actives_partition_by_subgroup_v<Spec> &&
                      !nlr_spec_has_after_iter_global_v<Spec> &&
                      !nlr_spec_has_on_max_iter_exceeded_v<Spec>) {
            if(!host_radii_seeded) {local_active_total += n; continue;}
        }
        if(!nlr_iter_allocate_host_state(*this, sg)) {
            active_set_size[sg] = 0;
            nlr_iter_stop_no_host_state<Spec>(n);
            continue;
        }

        /* Byte-zero IterScratch ONCE — persists across iters (always initialized in host DRAM
         * so any Mode-A/Mode-B/fallback path sees deterministic state in both release and DEBUG). */
        if (gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n)) {
            const int chunk = 16384;
            const int n_chunks = (n + chunk - 1) / chunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int c = 0; c < n_chunks; c++) {
                const int lo = c * chunk;
                const int cnt = (lo + chunk < n) ? chunk : (n - lo);
                std::memset(scratch_uvm[sg] + lo, 0, (size_t)cnt * sizeof(IterScratch));
            }
        } else {
            std::memset(scratch_uvm[sg], 0, (size_t)n * sizeof(IterScratch));
        }
        /* AccumData NOT zeroed here; runner zeros via Spec::zero_accum at start of each iter. */

        /* Build a sub-args view for Spec::search_radius. Mirrors the per-
         * subgroup args the iterative dispatch will hand to lower-level
         * helpers (so search_radius signature stays a base neighbor_loop_args&). */
        neighbor_loop_args sub = args;          /* base slice; aux/CellP/etc. carry through */
        sub.active_list = sgr.active_indices;
        sub.num_active  = n;

        if (host_radii_seeded) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n))
#endif
            for (int slot = 0; slot < n; slot++) {
                radii_uvm[sg][slot]      = Spec::search_radius(sub, slot, sgr.active_indices[slot]);
                active_set_uvm[sg][slot] = slot;     /* {0..n-1} initial */
            }
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n))
#endif
            for (int slot = 0; slot < n; slot++) {
                active_set_uvm[sg][slot] = slot;     /* {0..n-1} initial; radii_uvm seeded on device in nlr_mode_d_iteration_begin */
            }
        }
        local_active_total += n;
    }
}

template <typename Spec>
bool NlrIterDriver<Spec>::ensure_host_buffers(bool seed_radii_and_active)
{
    if (!host_buffers_deferred) {return true;}
    using IterScratch = typename Spec::IterScratch;
    using AccumData   = typename Spec::AccumData;
    bool all_ok = true;
    for (int sg = 0; sg < args.num_subgroups; sg++) {
        const NlrSubgroup& sgr = args.subgroups[sg];
        const int n = sgr.num_active_local;
        if (n <= 0) {continue;}
        const size_t sg_bytes = (size_t) n * (sizeof(IterScratch) + sizeof(AccumData)
                                              + sizeof(double) + sizeof(int));
        scratch_uvm[sg]    = new (std::nothrow) IterScratch[n];
        accum_uvm[sg]      = new (std::nothrow) AccumData[n];
        radii_uvm[sg]      = new (std::nothrow) double[n];
        active_set_uvm[sg] = new (std::nothrow) int[n];
        if (!scratch_uvm[sg] || !accum_uvm[sg] || !radii_uvm[sg] || !active_set_uvm[sg]) {
            if (scratch_uvm[sg])    { delete[] scratch_uvm[sg];    scratch_uvm[sg]    = nullptr; }
            if (accum_uvm[sg])      { delete[] accum_uvm[sg];      accum_uvm[sg]      = nullptr; }
            if (radii_uvm[sg])      { delete[] radii_uvm[sg];      radii_uvm[sg]      = nullptr; }
            if (active_set_uvm[sg]) { delete[] active_set_uvm[sg]; active_set_uvm[sg] = nullptr; }
            active_set_size[sg] = 0;
            nlr_stop_no_staging_memory(Spec::loop_name, "the deferred per-subgroup iteration state", sg_bytes);
            all_ok = false;
            continue;
        }
        if (gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n)) {
            const int chunk = 16384;
            const int n_chunks = (n + chunk - 1) / chunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int c = 0; c < n_chunks; c++) {
                const int lo = c * chunk;
                const int cnt = (lo + chunk < n) ? chunk : (n - lo);
                std::memset(scratch_uvm[sg] + lo, 0, (size_t)cnt * sizeof(IterScratch));
            }
        } else {
            std::memset(scratch_uvm[sg], 0, (size_t)n * sizeof(IterScratch));
        }
        if (seed_radii_and_active) {
            neighbor_loop_args sub = args;
            sub.active_list = sgr.active_indices;
            sub.num_active  = n;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n))
#endif
            for (int slot = 0; slot < n; slot++) {
                radii_uvm[sg][slot]      = Spec::search_radius(sub, slot, sgr.active_indices[slot]);
                active_set_uvm[sg][slot] = slot;
            }
        }
    }
    host_buffers_deferred = false;
    if (seed_radii_and_active) {host_radii_seeded = true;}
    return all_ok;
}

template <typename Spec>
NlrIterDriver<Spec>::~NlrIterDriver()
{
    /* DeviceContext cleanup: only fire if init actually
     * completed. Stubbed/aborted init paths leave ctx_initialized=false →
     * cleanup_device_context is NOT called, preventing free of unallocated
     * resources. Direct Spec call (NOT NlrDeviceContextCleanupGuard) — the
     * guard is RAII-only and wouldn't compose with conditional init.
     *
     * Ordering: cleanup_device_context fires
     * BEFORE the per-subgroup UVM frees below. Spec::cleanup_device_context
     * MUST only free resources it OWNS (e.g., UVM arrays it allocated in
     * populate_device_context). It MUST NOT assume the driver's per-subgroup
     * UVM arrays (scratch/accum/radii/active_set) remain valid AFTER cleanup
     * returns — those frees happen below. In practice cleanup hooks like
     * sink_feed's only free their own UVM, so this ordering is fine; the
     * note exists to flag the contract for future Specs. */
    if (ctx_initialized) {
        if constexpr (nlr_spec_has_cleanup_device_context_v<Spec>) {
            Spec::cleanup_device_context(args, ctx);
        }
    }

    /* Free Mode A cached CSR/lookup state by POINTER STATE (mode_a_csr_valid=false can mean "allocated but invalid,
     * pending rebuild" if the rebuild trigger fired but rebuild itself
     * hadn't completed yet; check pointers, not the flag). */
    {
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            if (mode_a_cached_gnl[sg].offsets != nullptr ||
                mode_a_cached_gnl[sg].neighbors != nullptr) {
                gpu_ngb_list_free(&mode_a_cached_gnl[sg]);
                mode_a_cached_gnl[sg] = gpu_neighbor_list_t{};
            }
            mode_a_csr_valid[sg] = false;
            if (mode_a_csr_offset_lookup[sg]) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(mode_a_csr_offset_lookup[sg]);
                mode_a_csr_offset_lookup[sg] = nullptr;
            }
            if (mode_a_csr_buffered_h[sg]) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(mode_a_csr_buffered_h[sg]);
                mode_a_csr_buffered_h[sg] = nullptr;
            }
        }
        if (mode_a_d_actives) {
            nlr_active_stage_free(mode_a_d_actives);
            mode_a_d_actives = nullptr;
            mode_a_d_actives_cap = 0;
        }
        if (mode_a_iter_slots) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(mode_a_iter_slots);
            mode_a_iter_slots = nullptr;
            mode_a_iter_slots_cap = 0;
        }
    }

    /* Arena cleanup ONCE per call (matches non-iter run_mode_a line 1718). */
    if (arena_acquired) {
        gpu_particles_arena_mark_clean_after_scatter(Spec::loop_name);
        arena_acquired = false;
    }

    /* Imported-ghost cleanup ONCE per call (matches non-iter
     * line 2094-2097). Only fires for Mode A multi-rank paths that imported.
     * Runner's Mode A imports an exact-query ghost pool sized to the iter's
     * actives+radii; the caller (e.g. density()) is responsible for any
     * downstream handoff pool it needs AFTER runner-return (post-finalize
     * fresh broad import — not "keep this exact-query pool alive"). */
    if (ghost_import_done && NTask > 1) {
        ghost_exchange_cleanup();
        ghost_import_done = false;
    }

    for (int sg = 0; sg < args.num_subgroups; sg++) {
        if (scratch_uvm[sg])    { delete[] scratch_uvm[sg]; }
        if (radii_active_on_host) {
            if (accum_uvm[sg])      { delete[] accum_uvm[sg]; }
            if (radii_uvm[sg])      { delete[] radii_uvm[sg]; }
            if (active_set_uvm[sg]) { delete[] active_set_uvm[sg]; }
        } else {
            if (accum_uvm[sg])      Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(accum_uvm[sg]);
            if (radii_uvm[sg])      Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(radii_uvm[sg]);
            if (active_set_uvm[sg]) Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(active_set_uvm[sg]);
        }
    }
}

/* ============================================================================
 * Path-specific DeviceContext init.
 *
 * Mode B: bind to caller's args.P/CellP — Mode B reads owner-local per-particle
 *         state directly (lazy-drift contract). Static_asserts mirror run_mode_b_*
 *         (DeviceContext base + trivially copyable).
 * Mode A: bind to arena-resident gpu_particles_arena_P()/CellP() — Mode A's
 *         GPU NGL build + kernel walk operate on the arena copy. Body lands
 *         alongside the arena_acquire call site.
 * ========================================================================== */
template <typename Spec>
void NlrIterDriver<Spec>::initialize_device_context_mode_b()
{
    using DeviceCtx = typename Spec::DeviceContext;
    static_assert(std::is_base_of<NeighborLoopDeviceContextBase, DeviceCtx>::value,
                  "Spec::DeviceContext must publicly derive from NeighborLoopDeviceContextBase");
    static_assert(std::is_trivially_copyable<DeviceCtx>::value,
                  "Spec::DeviceContext must be trivially copyable; "
                  "captured by value into Kokkos device lambdas");

    /* Double-init guard: accidental call sequences (e.g., path mis-route calling
     * both inits) would silently double-populate / double-cleanup. Catch
     * loudly here. */
    if (ctx_initialized) {
        if (ThisTask == 0) {
            fprintf(stderr,
                "[NlrIterDriver<%s>::initialize_device_context_mode_b] FATAL: "
                "ctx_initialized=true on entry. Double-init would orphan resources.\n",
                Spec::loop_name);
            fflush(stderr);
        }
        /* Soft bad-stop + return: the valid first-init ctx is left intact
         * (no re-population). This function issues no MPI, so the early
         * return cannot desync a peer; drains at the next phase poll. */
        endrun(81209);
        return;
    }

    ctx.P         = args.P;
    ctx.CellP     = args.CellP;
    ctx.P_write   = args.P;
    ctx.num_total = args.num_total;
    ctx.host_only = 1;

    if constexpr (nlr_spec_has_extended_device_context_v<Spec>) {
        Spec::populate_device_context(args, ctx);
    }
    ctx_initialized = true;
}

template <typename Spec>
void NlrIterDriver<Spec>::initialize_device_context_mode_a_after_arena()
{
    using DeviceCtx = typename Spec::DeviceContext;
    static_assert(std::is_base_of<NeighborLoopDeviceContextBase, DeviceCtx>::value,
                  "Spec::DeviceContext must publicly derive from NeighborLoopDeviceContextBase");
    static_assert(std::is_trivially_copyable<DeviceCtx>::value,
                  "Spec::DeviceContext must be trivially copyable; "
                  "captured by value into Kokkos device lambdas");

    /* Double-init guard. */
    if (ctx_initialized) {
        if (ThisTask == 0) {
            fprintf(stderr,
                "[NlrIterDriver<%s>::initialize_device_context_mode_a_after_arena] FATAL: "
                "ctx_initialized=true on entry. Double-init would orphan resources.\n",
                Spec::loop_name);
            fflush(stderr);
        }
        /* Soft bad-stop + return: the valid first-init ctx is left intact
         * (no re-population). This function issues no MPI, so the early
         * return cannot desync a peer; drains at the next phase poll. */
        endrun(81210);
        return;
    }
    /* Arena must already have been acquired. */
    if (!arena_acquired) {
        if (ThisTask == 0) {
            fprintf(stderr,
                "[NlrIterDriver<%s>::initialize_device_context_mode_a_after_arena] FATAL: "
                "arena not acquired. Call acquire_arena_and_init_ctx_mode_a() instead.\n",
                Spec::loop_name);
            fflush(stderr);
        }
        /* Symmetric lifecycle-contract violation. Soft bad-stop + return WITHOUT binding
         * ctx.P to an unacquired arena; the outer runner's nlr:iter_context_init poll
         * drains all ranks before any device dispatch. */
        endrun(81211); return;
    }

    /* Bind to arena-resident P_gpu / CellP_gpu. Use the driver's
     * args: if ghost import ran above, these
     * point at the refreshed POST-IMPORT global P/CellP/NumPart; otherwise
     * they equal the original base args. CellP=NULL is legitimate (gas-free). */
    if (!nlr_args_view_is_live(args)) {
        if (ThisTask == 0) {
            fprintf(stderr,
                "[NlrIterDriver<%s>::initialize_device_context_mode_a_after_arena] FATAL: the "
                "argument view no longer describes the live particle storage (P=%p vs %p, "
                "num_total=%d vs %d). Binding a device context to it would read released memory.\n",
                Spec::loop_name, (void *) args.P, (void *) P, args.num_total, NumPart);
            fflush(stderr);
        }
        /* Soft bad-stop + return WITHOUT binding ctx: same shape as the two lifecycle
         * violations above, drained at the runner's next poll before any dispatch. */
        endrun(81215); return;
    }
    ctx.P         = gpu_particles_arena_P();
    ctx.CellP     = (args.CellP != nullptr) ? gpu_particles_arena_CellP() : nullptr;
    ctx.P_write   = ctx.P;
    ctx.num_total = args.num_total;
    ctx.host_only = 0;

    if constexpr (nlr_spec_has_extended_device_context_v<Spec>) {
        Spec::populate_device_context(args, ctx);
    }
    ctx_initialized = true;
}

/* The union ghost import of a subgrouped Mode-A call: every subgroup's actives
 * at their search radius padded by the Spec's buffer factor, neighbour types =
 * the OR of the subgroup masks, under the Spec's search mode, radius policy and
 * neighbour-radius scale.  One recipe, for the iterative driver and for a caller
 * that imports in a Spec's place (the CBE corridor imports for AgsForceSpec). */
template <typename Spec>
void nlr_import_union_ghosts(unsigned int mask_union, const std::vector<int> &actives,
                             const std::vector<double> &radii, double ghost_safety_factor)
{
    std::vector<double> padded(radii.size());
    for (size_t k = 0; k < radii.size(); k++) {padded[k] = radii[k] * Spec::mode_a_csr_buffer_factor;}
    const int n = (int)actives.size();
    gizmo_request_filtered_ghost_import_fresh(Spec::loop_name, Spec::search_mode, mask_union,
                                               (n > 0) ? actives.data() : nullptr, n,
                                               (n > 0) ? padded.data() : nullptr, ghost_safety_factor,
                                               Spec::radius_policy, nlr_spec_symmetric_j_radius_scale<Spec>());
}

template <typename Spec>
void NlrIterDriver<Spec>::acquire_arena_and_init_ctx_mode_a()
{
    if (arena_acquired) {
        if (ThisTask == 0) {
            fprintf(stderr,
                "[NlrIterDriver<%s>::acquire_arena_and_init_ctx_mode_a] FATAL: "
                "arena already acquired. Single-acquire-per-call contract violated.\n",
                Spec::loop_name);
            fflush(stderr);
        }
        /* Symmetric lifecycle-contract violation. Soft bad-stop + return WITHOUT a second
         * acquire (the first acquire's state stays intact); the outer runner's
         * nlr:iter_context_init poll drains all ranks before any device dispatch. */
        endrun(81212); return;
    }

    /* === (1) Imported-ghost prep ONCE per call ===
     * Mode A requires neighbors that live on peer ranks to be imported as
     * ghosts. Mirrors non-iter run_neighbor_loop lines 2037-2052.
     *
     * Multi-subgroup union semantics: mask = OR of all
     * subgroups' j_type_bitmask; actives = concatenation of all subgroups'
     * full active_indices (initial iter-0 set; later iters' compactions
     * narrow but don't grow); radii = matching concatenation oversized via
     * mode_a_csr_buffer_factor. Single-subgroup case: trivial length-1
     * union = original behavior. Multi-subgroup over-imports in cross-bm
     * cases (deliberate physics/perf tradeoff).
     *
     * On rebuild via rebuild_mode_a_arena_and_ctx_for_current_active_union,
     * the union covers only CURRENT compacted actives (post-Converged-removal)
     * so the rebuild import doesn't over-cover converged slots.
     *
     * Subgroups with caller-built lists: the caller imported the pool the
     * lists index and owns it -- no import here (it would renumber the ghost
     * slots under the lists), and ghost_import_done stays false so the call's
     * end leaves the pool alone. */
    if (nlr_subgroups_carry_caller_lists(args)) {
        nlr_check_caller_owned_ghost_pool(args, Spec::loop_name);
    } else if (NTask > 1) {
        std::vector<int>    union_actives;
        std::vector<double> union_radii;
        unsigned int        mask_union = 0;
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            mask_union |= args.subgroups[sg].j_type_bitmask;
            const NlrSubgroup& sgr = args.subgroups[sg];
            /* A subgroup whose per-active radii could not be staged contributes
             * nothing to the import. The import itself is collective, so this
             * rank still enters it -- just asking for no ghosts of its own. */
            if (radii_uvm[sg] == nullptr) { continue; }
            for (int k = 0; k < sgr.num_active_local; k++) {
                union_actives.push_back(sgr.active_indices[k]);
                union_radii.push_back(radii_uvm[sg][k]);
            }
        }
        nlr_import_union_ghosts<Spec>(mask_union, union_actives, union_radii, args.ghost_safety_factor);
        ghost_import_done = true;

        /* Refresh args from globals (ghost import grew NumPart and
         * may have realloc'd P/CellP). Matches non-iter line 2049-2051. */
        args.num_total = NumPart;
        args.P         = P;
        args.CellP     = (gizmo_host_all_ptr()->TotN_gas > 0) ? CellP : nullptr;
    }

    if (NTask > 1 && args.extra_ghost_record != nullptr) {
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
        if (args.extra_ghost_record == cbe_rad_scratch_record_ptr()) {
            const int need = DMAX(All.MaxPart, NumPart + ghost_get_num_ghosts());
            cbe_rad_packet_scratch_ensure(need > 0 ? need : 1);
            gizmo_exit_bad_stop_if_requested("nlr:iter_acquire_scratch");
        }
#endif
        if (ghost_refresh_values_compact(args.extra_ghost_record) != GHOST_REFRESH_OK) {
            endrun(81216);
            gizmo_exit_bad_stop_if_requested("nlr:iter_acquire_refresh");
        }
    }

    /* === (2) Arena acquire ONCE per call, with refreshed args === */
    GIZMO_GPU_ENSURE_ALL_FRESH();
    gpu_particles_arena_set_site(Spec::loop_name);
    gpu_particles_arena_acquire(args.num_total,
                                 args.P, args.CellP);
    arena_acquired = true;

    /* === (3) Bind ctx to arena-resident pointers + populate extended DeviceContext === */
    initialize_device_context_mode_a_after_arena();
}

/* Mode D's context: the same device-resident arrays, WITHOUT the ghost import.
 *
 * Mode A imports because it walks a pool that has to contain the neighbours
 * living on other ranks.  A fused walk never sees a ghost -- the traversal stops
 * at the owned count -- and the queries that need another rank's particles are
 * shipped to that rank instead.  Calling the Mode A entry here would perform the
 * whole collective import and then discard every ghost it fetched, which is the
 * one cost this path exists to avoid.
 *
 * Skipping it is collective-safe because the decision that selected Mode D was
 * itself collective and unanimous: either every rank takes this entry or none
 * does, so no rank is left waiting in an import its peers skipped. */
template <typename Spec>
void NlrIterDriver<Spec>::acquire_arena_and_init_ctx_mode_d()
{
    if (arena_acquired) {return;}

    GIZMO_GPU_ENSURE_ALL_FRESH();
    gpu_particles_arena_set_site(Spec::loop_name);
    gpu_particles_arena_acquire(args.num_total, args.P, args.CellP);
    arena_acquired = true;

    initialize_device_context_mode_a_after_arena();
}

/* ============================================================================
 * rebuild_mode_a_arena_and_ctx_for_current_active_union — self-sufficient
 * rebuild method (no parameters).
 *
 * Builds the union from driver's own subgroup state. Used by the Mode A
 * outer-iter pre-dispatch invalidation sweep (step 8). Invalidates ALL
 * subgroup CSR caches as part of the lifecycle (pitfall 2: cross-subgroup
 * neighbor indices become stale after arena re-acquire).
 *
 * Union semantics (pitfall 4): mask = OR of all globally-active subgroups'
 * j_type_bitmask; active list = concatenation of current compacted actives
 * across globally-active subgroups; radii = matching concatenation of
 * radii_uvm[sg][slot] * mode_a_csr_buffer_factor. Over-imports in
 * multi-bm cases (each active gets ghosts of all union types instead of
 * just its own mask). Cosmological FIRE typical = single bm-group = no
 * over-import. Documented as deliberate physics/perf tradeoff.
 *
 * Pre-condition: drv.global_active_per_sg has been computed (set by the
 * outer iter loop's per-iter Allreduce). On iter 0 it may all be 0 (not
 * yet Allreduced); caller should NOT invoke this method at iter 0 — the
 * iter-0 ghost import + arena acquire happens in
 * acquire_arena_and_init_ctx_mode_a per the original path.
 * ========================================================================== */
template <typename Spec>
void NlrIterDriver<Spec>::rebuild_mode_a_arena_and_ctx_for_current_active_union()
{
    if (NTask <= 1) {
        /* Single rank: no ghost pool to manage. Just invalidate all CSR
         * caches; per-subgroup dispatch will rebuild local CSRs on first
         * access against the unchanged arena/pool. */
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            if (mode_a_cached_gnl[sg].offsets != nullptr ||
                mode_a_cached_gnl[sg].neighbors != nullptr) {
                gpu_ngb_list_free(&mode_a_cached_gnl[sg]);
                mode_a_cached_gnl[sg] = gpu_neighbor_list_t{};
            }
            mode_a_csr_valid[sg] = false;
            if (mode_a_csr_offset_lookup[sg]) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(mode_a_csr_offset_lookup[sg]);
                mode_a_csr_offset_lookup[sg] = nullptr;
            }
            if (mode_a_csr_buffered_h[sg]) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(mode_a_csr_buffered_h[sg]);
                mode_a_csr_buffered_h[sg] = nullptr;
            }
        }
        if (mode_a_d_actives) {
            nlr_active_stage_free(mode_a_d_actives);
            mode_a_d_actives = nullptr;
            mode_a_d_actives_cap = 0;
        }
        if (mode_a_iter_slots) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(mode_a_iter_slots);
            mode_a_iter_slots = nullptr;
            mode_a_iter_slots_cap = 0;
        }
        return;
    }

    /* Build union from current active_set across globally-active subgroups. */
    std::vector<int>    union_actives;
    std::vector<double> union_radii;
    unsigned int        mask_union = 0;
    for (int sg = 0; sg < args.num_subgroups; sg++) {
        if (global_active_per_sg[sg] <= 0) continue;     /* skip globally-converged */
        mask_union |= args.subgroups[sg].j_type_bitmask;
        const NlrSubgroup& sgr = args.subgroups[sg];
        for (int k = 0; k < active_set_size[sg]; k++) {
            int slot = active_set_uvm[sg][k];
            union_actives.push_back(sgr.active_indices[slot]);
            union_radii.push_back(radii_uvm[sg][slot]);
        }
    }

    /* === (0) Invalidate ALL subgroup CSR caches (avoids cross-subgroup
     * staleness after arena teardown). Free by pointer state. */
    {
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            if (mode_a_cached_gnl[sg].offsets != nullptr ||
                mode_a_cached_gnl[sg].neighbors != nullptr) {
                gpu_ngb_list_free(&mode_a_cached_gnl[sg]);
                mode_a_cached_gnl[sg] = gpu_neighbor_list_t{};
            }
            mode_a_csr_valid[sg] = false;
            if (mode_a_csr_offset_lookup[sg]) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(mode_a_csr_offset_lookup[sg]);
                mode_a_csr_offset_lookup[sg] = nullptr;
            }
            if (mode_a_csr_buffered_h[sg]) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(mode_a_csr_buffered_h[sg]);
                mode_a_csr_buffered_h[sg] = nullptr;
            }
        }
        if (mode_a_d_actives) {
            nlr_active_stage_free(mode_a_d_actives);
            mode_a_d_actives = nullptr;
            mode_a_d_actives_cap = 0;
        }
        if (mode_a_iter_slots) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(mode_a_iter_slots);
            mode_a_iter_slots = nullptr;
            mode_a_iter_slots_cap = 0;
        }
    }

    /* === (1) cleanup_device_context for extended Specs === */
    if (ctx_initialized) {
        if constexpr (nlr_spec_has_cleanup_device_context_v<Spec>) {
            Spec::cleanup_device_context(args, ctx);
        }
        ctx_initialized = false;
    }

    /* === (2) END current arena view BEFORE mutating the global ghost pool === */
    if (arena_acquired) {
        gpu_particles_arena_mark_clean_after_scatter(Spec::loop_name);
        arena_acquired = false;
    }

    /* === (3) Destroy current ghost pool === */
    if (ghost_import_done) {
        ghost_exchange_cleanup();
        ghost_import_done = false;
    }

    /* === (4) Reimport with UNION radii / actives / mask (deliberate over-import,
     * an accepted tradeoff) === */
    nlr_import_union_ghosts<Spec>(mask_union, union_actives, union_radii, args.ghost_safety_factor);
    ghost_import_done = true;

    /* === (5) Refresh args from post-import globals === */
    args.num_total = NumPart;
    args.P         = P;
    args.CellP     = (gizmo_host_all_ptr()->TotN_gas > 0) ? CellP : nullptr;

    if (NTask > 1 && args.extra_ghost_record != nullptr) {
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
        if (args.extra_ghost_record == cbe_rad_scratch_record_ptr()) {
            const int need = DMAX(All.MaxPart, NumPart + ghost_get_num_ghosts());
            cbe_rad_packet_scratch_ensure(need > 0 ? need : 1);
            gizmo_exit_bad_stop_if_requested("nlr:iter_rebuild_scratch");
        }
#endif
        if (ghost_refresh_values_compact(args.extra_ghost_record) != GHOST_REFRESH_OK) {
            endrun(81217);
            gizmo_exit_bad_stop_if_requested("nlr:iter_rebuild_refresh");
        }
    }

    /* === (6) Fresh arena view of new pool === */
    GIZMO_GPU_ENSURE_ALL_FRESH();
    gpu_particles_arena_set_site(Spec::loop_name);
    gpu_particles_arena_acquire(args.num_total,
                                 args.P, args.CellP);
    arena_acquired = true;

    /* === (7) Rebind ctx + (8) populate extended ctx for NEW pool === */
    initialize_device_context_mode_a_after_arena();

    /* Do NOT re-fire reset_per_iter_device_context
     * here. The outer iter loop's step (a-pre) calls this method BEFORE
     * step (a0), which fires the reset hook exactly once per outer iter
     * over the freshly-populated ctx. Re-firing here would cause a
     * double-reset on rebuild iters and violate the "fires once per outer
     * iter" contract used by the synthetic harness validation. */
}

/* ============================================================================
 * Per-iter, per-subgroup dispatch helpers (Mode B local only).
 *
 * Each helper takes the driver, a subgroup index, and runs ONE iteration's
 * pair_kernel walk for that subgroup writing into driver-owned accum_uvm.
 * apply_active_writeback is NOT called here — that's final-only after the
 * outer iter loop completes.
 *
 * The Mode B local helper composes existing lower-level helpers
 * (build_self_actives_host_pre_drift / collect_candidates_pre_drift /
 * drift_and_filter_candidates / evaluate_pairs_post_drift). SSOT preserved with
 * existing run_mode_b_local — same helper chain, just driver-owned output
 * buffer instead of stack vector.
 *
 * Mode A iter lands via the sibling nlr_iter_dispatch_subgroup_mode_a helper.
 *
 * DEVICE CONTEXT LIFETIME:
 * The dispatch helper uses driver-owned drv.ctx (populated once via
 * NlrIterDriver::initialize_device_context_mode_b at iter-0 entry, cleaned
 * once in destructor via cleanup_device_context if extended). Per-iter
 * reset is handled at the outer iter loop via Spec::reset_per_iter_device_context.
 * No per-iter / per-subgroup ctx rebuild here; the older "rebuilds DeviceCtx
 * per-iter + per-subgroup" hack is gone.
 * ========================================================================== */
/* ============================================================================
 * nlr_iter_dispatch_subgroup_mode_b_remote<Spec>.
 *
 * Per-iter Mode B REMOTE dispatch for one subgroup. Composes the same
 * extracted helper (mode_b_remote_evaluate_into_buffer<Spec, false>) the
 * non-iterative wrapper uses — SSOT preserved. The driver-owned compacted
 * AccumData buffer is the only difference. apply_active_writeback NOT
 * called here — that's final-only after the outer iter loop.
 */
template <typename Spec>
static void nlr_iter_dispatch_subgroup_mode_b_remote(NlrIterDriver<Spec>& drv, int sg,
                                                     NlrModeBFixedIterCache *iter_cache = nullptr,
                                                     NlrModeBPeerIterCache *peer_cache = nullptr,
                                                     ModeBNeighborCacheSnapshot *retain = nullptr,
                                                     ModeBFusedLocalEpochSlotState<Spec> *local_epoch_state = nullptr)
{
    using AccumData = typename Spec::AccumData;

    const NlrSubgroup& sgr = drv.args.subgroups[sg];
    const int n_compacted  = drv.active_set_size[sg];
    if(iter_cache != nullptr) {
        iter_cache->init_once(sgr.num_active_local, nlr_spec_modeb_envelope_iter_cache_v<Spec>);
    }

    std::vector<int>    active_particle_indices;
    std::vector<int>    call_slots;
    std::vector<int>    subgroup_slots;
    std::vector<double> radii_compacted;
    if constexpr (!nlr_spec_has_is_active_for_iter_v<Spec>) {
        active_particle_indices.resize(n_compacted);
        call_slots.resize(n_compacted);
        subgroup_slots.resize(n_compacted);
        radii_compacted.resize(n_compacted);
        const int slot_base = drv.call_slot_base[sg];
        const int *act_set = drv.active_set_uvm[sg];
        const int *sg_idx = sgr.active_indices;
        const double *sg_rad = drv.radii_uvm[sg];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_compacted))
#endif
        for (int k = 0; k < n_compacted; k++) {
            const int slot = act_set[k];
            active_particle_indices[k] = sg_idx[slot];
            call_slots[k]              = slot_base + slot;
            subgroup_slots[k]          = slot;
            radii_compacted[k]         = sg_rad[slot];
        }
    } else {
        active_particle_indices.reserve(n_compacted);
        call_slots.reserve(n_compacted);
        subgroup_slots.reserve(n_compacted);
        radii_compacted.reserve(n_compacted);
        for (int k = 0; k < n_compacted; k++) {
            int slot = drv.active_set_uvm[sg][k];
            int i    = sgr.active_indices[slot];
            if (!Spec::is_active_for_iter(drv.args, i, drv.iter_index)) continue;
            active_particle_indices.push_back(i);
            call_slots.push_back(drv.call_slot_base[sg] + slot);
            subgroup_slots.push_back(slot);
            radii_compacted.push_back(drv.radii_uvm[sg][slot]);
        }
    }
    const int n_dispatch = (int)active_particle_indices.size();

    neighbor_loop_args sub = drv.args;
    sub.active_list      = (n_dispatch > 0) ? active_particle_indices.data() : nullptr;
    sub.active_call_slot = (n_dispatch > 0) ? call_slots.data() : nullptr;
    sub.num_active       = n_dispatch;

    std::vector<AccumData> accums_compacted(n_dispatch);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_dispatch))
#endif
    for (int k = 0; k < n_dispatch; k++) {
        Spec::zero_accum(accums_compacted[k]);
    }

    mode_b_remote_evaluate_into_buffer<Spec>(
        sub,
        (n_dispatch > 0) ? radii_compacted.data() : nullptr,
        drv.cs,
        drv.ctx,
        (unsigned int)sgr.j_type_bitmask,
        (n_dispatch > 0) ? accums_compacted.data() : nullptr,
        iter_cache,
        (n_dispatch > 0) ? subgroup_slots.data() : nullptr,
        /*populate_cache=*/true,
        drv.iter_index,
        peer_cache, true, retain, local_epoch_state);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_dispatch))
#endif
    for (int k = 0; k < n_dispatch; k++) {
        int slot = subgroup_slots[k];
        drv.accum_uvm[sg][slot] = accums_compacted[k];
    }
}

/* ============================================================================
 * Mode D — the walk and the pair kernel in one device pass.
 *
 * Mode A brings the neighbours to the seeker: it imports the particles another
 * rank owns, builds a neighbour list over them, and then evaluates.  Mode D
 * sends the seeker to the neighbours instead, and evaluates where they already
 * live, so the list is never built and the particles are never moved.  What that
 * removes is not arithmetic -- the same pair kernel runs on the same pairs --
 * but the import, the list, and the copies that surround them.
 *
 * The seeker cannot tell where it is.  A query that started on this rank and one
 * that arrived from another are the same object to the walk and to the kernel;
 * the only difference is which accumulator the result lands in, and that is the
 * caller's business, not the kernel's.  This file's half is the local one.
 *
 * Availability is a property of the loop, not of the caller's name: the pair
 * kernel has to be one that only reduces into the seeker's own accumulator, or
 * evaluating it on a rank that does not own the seeker would need writes shipped
 * back.  That is exactly what the eval tier already records, so it is what is
 * asserted, and no loop is named here.
 * ========================================================================== */

/* Whether a fused walk of this loop keeps each reached particle's mass verdict for the rest of the call
 * (gx_candidate_has_mass): only when the loop's pair kernel cannot take a neighbour's mass to zero or below
 * (nlr_spec_keeps_neighbour_mass_positive_v), and only when the walk runs on the device, where the verdicts
 * live.  Otherwise Mass is read from the particle record at every visit. */
template <typename Spec>
static int nlr_mode_d_keeps_mass_verdict(bool on_device)
{
    return (nlr_spec_keeps_neighbour_mass_positive_v<Spec> && on_device) ? 1 : 0;
}


/* The leaf mirror for a fused walk: the device copy of every tree slot's position and type, brought current,
 * when the walk runs on the device and this rank has it; otherwise the null view, and the walk reads the
 * particle records. */
static GxLeafMirrorView nlr_mode_d_leaf_mirror(bool on_device, const GxDeviceTreeView &tree)
{
    return on_device ? gx_leaf_mirror_current(tree.local_particle_slots) : GxLeafMirrorView{};
}

template <typename Spec, typename = void>
struct nlr_spec_has_load_neighbor_from_mirror : std::false_type {};
template <typename Spec>
struct nlr_spec_has_load_neighbor_from_mirror<
    Spec,
    std::void_t<decltype(Spec::load_neighbor_from_mirror(
        std::declval<const typename Spec::DeviceContext&>(),
        std::declval<int>(),
        std::declval<const IdentitySidecar&>(),
        std::declval<const typename Spec::ActiveData&>(),
        std::declval<const Vec3<MyDouble>&>(),
        std::declval<unsigned char>()))>> : std::true_type {};
template <typename Spec>
inline constexpr bool nlr_spec_has_load_neighbor_from_mirror_v =
    nlr_spec_has_load_neighbor_from_mirror<Spec>::value;

/* What happens when the walk reaches a particle this rank owns.
 *
 * The traversal decides which indices are reachable and which are ghosts; this
 * decides whether a reachable one is a neighbour, and it applies the same three
 * tests the host walker applies in mesh/mode_b_local_walker.cc -- allowed type,
 * positive mass, and the geometric accept -- through the same shared predicate,
 * so the two cannot answer differently about the same pair.  The reach is the
 * query's alone, which is what makes this the ONEWAY case: no neighbour supply
 * radius is consulted, and none is mirrored to the device to consult. */
template <typename Spec, bool ReadsLeafMirror = false>
struct NlrModeDReduceLeaf {
    const typename Spec::DeviceContext *ctx;
    const typename Spec::ActiveData    *active;
    typename Spec::AccumData           *accum;
    typename Spec::ScatterData         *scatter;
    unsigned int                        supply_mask;
    /* By pointer, not by value: the leaf is built per work item inside the
     * kernel, and a CallScalars is 120-200 B, so copying it into every leaf
     * would put that much in local memory per item for a value every item
     * shares. The pointee is the launching lambda's OWN by-value capture --
     * device-resident -- which is why the leaf must keep being constructed
     * INSIDE the kernel. Hoisting that construction out would leave this
     * pointing at a host stack object and fault on device. */
    const typename Spec::CallScalars   *cs;
    struct GxMotionTargetSet            motion_targets{};   /* for a loop that writes neighbour motion */
    GxLeafMirrorView                    leaf_mirror{};      /* read when ReadsLeafMirror: P[j].Pos and P[j].Type, exact, in device memory */
    struct GxTouchedSet                 mass_verdicts{};    /* this call's mass verdicts, used when use_mass_verdict */
    int                                 use_mass_verdict = 0;   /* nlr_mode_d_keeps_mass_verdict */

    KOKKOS_INLINE_FUNCTION
    void visit(int j, double qx, double qy, double qz, double reach)
    {
        /* Type, then geometry, then mass: type and position from the leaf mirror on a device batch (an exact copy)
         * or from the particle record, mass last, so it is asked only of slots that already pass both and usually
         * answered by this call's verdict.  The tests have no side effects, so the order does not change the
         * accepted set. */
        if constexpr (ReadsLeafMirror) {
            if(!(supply_mask & (1u << (unsigned int)leaf_mirror.type[j]))) {return;}
            const Vec3<MyDouble> &x = leaf_mirror.pos[j];
            if(!gx_pair_accept_wrap_and_test(qx - (double)x[0], qy - (double)x[1], qz - (double)x[2],
                                             reach, 0.0, NGB_SEARCH_ONEWAY)) {return;}
        } else {
            const struct particle_data &Pj = ctx->P[j];
            if(!(supply_mask & (1u << (unsigned int)Pj.Type))) {return;}
            if(!gx_pair_accept_wrap_and_test(qx - (double)Pj.Pos[0],
                                             qy - (double)Pj.Pos[1],
                                             qz - (double)Pj.Pos[2],
                                             reach, 0.0, NGB_SEARCH_ONEWAY)) {return;}
        }
        if(!gx_candidate_has_mass(mass_verdicts, use_mass_verdict, ctx->P, j)) {return;}
        if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {gx_motion_target_mark(motion_targets, j);}
        IdentitySidecar id{};
        typename Spec::NeighborData nb = [&]() {
            if constexpr (ReadsLeafMirror && nlr_spec_has_load_neighbor_from_mirror_v<Spec>) {
                return Spec::load_neighbor_from_mirror(*ctx, j, id, *active, leaf_mirror.pos[j], leaf_mirror.type[j]);
            } else {
                return Spec::load_neighbor(*ctx, j, id, *active);
            }
        }();
        Spec::pair_kernel(*active, nb, *accum, *scatter, *cs);
    }
};

/* One query of a fused Mode-D batch: the batch's own locals [0, n_local) search the
 * whole tree from the root; a received query kk resumes at the start nodes its
 * sender's walk exported to this rank. */
/* How many start nodes a received envelope carries, as a walk may use it: a count off the wire is clamped to
 * the list it came in, and a negative one is none -- never the "walk from the root" a local query takes -- so
 * the recording and the evaluating walk decide the same way about the same query. */
template <typename ActiveData>
KOKKOS_INLINE_FUNCTION int nlr_mode_d_envelope_nodes(const NlrQueryEnvelope<ActiveData> &env)
{
    return (env.n_nodes < 0) ? 0 : ((env.n_nodes > NODELISTLENGTH) ? NODELISTLENGTH : env.n_nodes);
}

template <typename Leaf, typename ActiveData>
KOKKOS_INLINE_FUNCTION
void nlr_mode_d_walk_query(int kk, int n_local, const ActiveData &a, const NlrQueryEnvelope<ActiveData> *received,
                           const GxDeviceTreeView &tree, Leaf &leaf, int *anomaly_d, unsigned int type_mask)
{
    if(kk < n_local) {
        gx_device_tree_walk_from_root((double)a.pos[0], (double)a.pos[1], (double)a.pos[2],
                                      (double)a.h_search, tree, leaf, anomaly_d, type_mask);
        return;
    }
    const NlrQueryEnvelope<ActiveData> &env = received[kk - n_local];
    const int n_start = nlr_mode_d_envelope_nodes(env);
    /* No start nodes: nothing on this rank was exported to this query.  Every query on this wire is TARGETED,
     * so one carrying no start nodes reached nothing here; the host walker skips it rather than walking from
     * anywhere, and so does this, leaving the zeroed accumulator in place, which is the right reply. */
    if(n_start <= 0) {return;}
    gx_device_tree_walk((double)a.pos[0], (double)a.pos[1], (double)a.pos[2], (double)a.h_search,
                        env.NodeList, n_start, tree, leaf, anomaly_d, type_mask);
}


/* What a walk's anomaly report means, for the three sites that stop the run on
 * one.  The states are distinct and so are their causes, so a single message
 * naming only the tree would send the reader looking in the wrong place. */
static const char *nlr_walk_anomaly_text(int code)
{
    switch(code) {
    case GX_WALK_ANOMALY_MALFORMED_TREE:
        return "a query reached an index in the gap between the particle slots and the node base; the tree is malformed";
    case GX_WALK_ANOMALY_TOUCHED_SET_FULL:
        return "the touched-set list was shorter than the distinct set the recording walk put in it";
    case GX_WALK_ANOMALY_RECORDER_OUT_OF_PHASE:
        return "a walk claimed into a recorder epoch its own phase does not own";
    default:
        return "an unrecognised walk anomaly";
    }
}

/* What happens when a RECORDING walk reaches a particle this rank owns.
 *
 * The same traversal as the evaluating leaf above, with the evaluation removed:
 * this one only writes down which local particles the walk touches, so that just
 * those can be brought current before the walk runs again and evaluates them.
 *
 * It records BEFORE the geometric accept, and that is the whole correctness
 * argument rather than an efficiency choice.  The accept test compares positions,
 * and the positions are exactly what has not been brought current yet; a particle
 * that will move into range is rejected here and would then be evaluated on its
 * undrifted position in the second pass, which is worse than not de-fusing at
 * all.  The type and mass tests are safe to apply because a drift changes
 * neither, so they narrow the set without being able to drop anything the second
 * pass can accept.
 *
 * The traversal reads node geometry and the particle-slot links, none of which a
 * drift writes, so the pass that evaluates reaches exactly the set this pass
 * recorded.  That is what makes this complete rather than approximate.
 *
 * It reads no Spec member, so one policy serves every loop the fused backend can
 * take rather than one per Spec. */
struct NlrRecordLeaf {
    const struct particle_data *P;
    struct GxTouchedSet         ts;
    unsigned int                supply_mask;
    int                        *anomaly;
    int                         use_mass_verdict = 0;          /* nlr_mode_d_keeps_mass_verdict */
    const unsigned char        *mirror_type = nullptr;         /* the leaf mirror's types; null = read the particle records */

    KOKKOS_INLINE_FUNCTION
    void visit(int j, double, double, double, double) const
    {
        const int type = mirror_type ? (int)mirror_type[j] : (int)P[j].Type;
        if(!(supply_mask & (1u << (unsigned int)type))) {return;}
        if(!gx_candidate_has_mass(ts, use_mass_verdict, P, j)) {return;}
        /* The one claim.  A full list or an
         * out-of-phase claim is reported rather than dropped, because a dropped index is a
         * particle silently evaluated at a stale position -- the one failure this design
         * must not be able to have quietly. */
        gx_touched_set_claim_in(ts, j, GX_TOUCHED_OWNER_FUSED_WALK, anomaly);
    }
};

/* ============================================================================
 * PACKETS: several queries of one batch sharing one traversal.
 *
 * The flat device walk gives each query one lane and its own walk.  Below about
 * half the device's lanes per query that leaves most of the device idle while each
 * lane chases its own pointer chain, so a batch in that band walks as PACKETS
 * instead: TREE_QUERY_PACKET_SIZE adjacent queries of the batch share one traversal
 * (mesh/device_packet_walk.h, the same mechanics the gravity walk uses), each still
 * deciding every node for itself, and each member then evaluates the leaves its
 * own decisions reached, in the order its own flat walk would have reached them.
 * The evaluating packet keeps one walker, so that order -- and with it every sum --
 * is the same on every run; the team then shares each member's evaluation, which
 * changes the order its partial sums are added in, so a member's result equals its
 * flat walk's to round-off rather than bit for bit.
 *
 * Routing, per batch, on the batch's own query count M on this rank:
 *   - below the device tier (nlr_walk_runs_on_device) the batch runs on the host;
 *   - the RECORDING pass walks as packets while 4 M < lanes, the EVALUATING pass
 *     while 2 M < lanes; each was measured to win on FIRE-dwarf and fire2ics in
 *     that band (record traversal 4096-65k, evaluation 4096-112k) and to lose
 *     above it, so the two are selected independently;
 *   - otherwise the flat device walk.
 * A packet size of 1 walks flat: a packet of one is the flat walk plus bookkeeping.
 *
 * Evaluation through packets is limited to loops whose pair kernel only reduces
 * into the query's own accumulator -- no neighbour-side writes, motion marks,
 * ghost writeback or scatter -- because a packet that gives up is discarded and
 * its members are walked again flat; anything a discarded packet had published
 * would then be applied twice.  That is a structural property of the loop, tested
 * here, and every loop that has it takes packets.  The recording pass serves every
 * loop: its claims are idempotent, so a packet that gives up keeps the claims it
 * made and the flat replay completes the set.
 *
 * A packet gives up, and its members are replayed flat, when its continuations run
 * out of room, when a round makes no progress, or when the start nodes its received
 * members carry cannot be put in one depth-first order.  A malformed tree index is
 * reported through the walk's anomaly word, which stops the run; its packet's members
 * are replayed flat too, so they leave exactly what the flat walk leaves on its way
 * to the same report.
 * ========================================================================== */

#define MODE_D_PACKET_LOCAL_STACK 16      /* continuations the walker keeps itself; the oldest moves to the frontier */
#define MODE_D_PACKET_CHUNK       256     /* leaves recorded between two evaluations by the members: small enough that the
                                            scratch it costs leaves room for ~10 resident packets per compute unit */
#define MODE_D_PACKET_STEPS       64      /* node steps the walker takes per round */
#define MODE_D_PACKET_TEAM_MAX    256     /* members, and so threads, per packet at most */

enum {
    MODE_D_PACKET_FAIL_NONE = 0,
    MODE_D_PACKET_FAIL_MALFORMED,        /* an index of no class, or a start past the tree's storage: fatal (the replay reports it too) */
    MODE_D_PACKET_FAIL_NO_CONTINUATION,  /* local stack and frontier both full */
    MODE_D_PACKET_FAIL_NO_PROGRESS,      /* a round in which the walker neither advanced nor waited on the chunk */
    MODE_D_PACKET_FAIL_START_ORDER,      /* received start nodes not in the top tree's depth-first order */
    MODE_D_PACKET_FAIL_START_ROOM,       /* more distinct received start nodes than the frontier holds */
    MODE_D_PACKET_FAIL_REASONS
};

/* Maximum lanes per query where Mode D packets beat independent full-warp flat walks:
 * on wide GPUs (e.g. GB200 with ~303k lanes), q=8 packets with n_walkers=1 leave 31/32
 * warp lanes idle and force an extra clear kernel + host read, so batches with >= ~4.7k
 * queries run much faster in async full-warp flat mode (matching gpu_grav_dense_walks_flat). */
static constexpr int MODE_D_PACKET_MAX_LANES_PER_QUERY = 64;

/* Whether a batch of M queries on this rank walks as packets, for a pass that needs fewer than `ratio`
 * lanes of the device per query to gain from sharing a traversal. */
static inline bool nlr_mode_d_packets_for(int M, int ratio, bool device_only = false)
{
    const int eff_ratio = (ratio < MODE_D_PACKET_MAX_LANES_PER_QUERY) ? MODE_D_PACKET_MAX_LANES_PER_QUERY : ratio;
    return TREE_QUERY_PACKET_SIZE > 1 && (device_only || nlr_walk_runs_on_device(M)) &&
           !device_packet_lanes_saturated(M, eff_ratio, gizmo_gpu_lane_count());
}

/* A loop whose evaluation may run in packets: its pair kernel writes nothing but the query's own
 * accumulator, so a discarded packet has published nothing. */
template <typename Spec>
constexpr bool nlr_mode_d_evaluates_in_packets_v =
    (Spec::write_pattern == WritePattern::ActiveReduceOnly) &&
    (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly) &&
    !nlr_spec_writes_neighbour_motion_v<Spec> && !Spec::uses_ghost_writeback &&
    std::is_same_v<typename Spec::ScatterData, NoScatter>;

/* The packet walk's device workspace: a give-up flag per batch member, the give-ups by reason, each
 * top-level node's position in the top tree's depth-first order (the order a sender's export walk appends
 * the start nodes it ships, which a packet of received queries orders their union by), and the single-rank
 * path's query buffer.  It persists across calls, grows only when a batch actually walks as packets, and is
 * released where the tree is freed (nlr_mode_d_packet_workspace_release).  A growth the device refuses keeps
 * the old allocation, sends only that batch down the flat walk, and is not asked for again until the next
 * release.  Its labels give it its own line in the memory ledger (ngl-packet, current and peak), and a
 * refused growth is reported once, by the rank it happened on. */
struct NlrModeDPacketWorkspace {
    int *member_failed = nullptr; int member_capacity = 0; int member_refused = 0;
    int *failed_by_reason = nullptr;
    int *top_rank = nullptr; int top_rank_capacity = 0; int top_rank_refused = 0;
    int top_rank_span = 0; int top_rank_current = 0;   /* the map describes the tree as built; cleared by every build */
    void *queries = nullptr; size_t query_bytes = 0; size_t query_refused = 0;
};
static NlrModeDPacketWorkspace g_mode_d_packets;

static void mode_d_lease_pool_release(void);
void nlr_mode_d_packet_workspace_release(void)
{
    mode_d_lease_pool_release();   /* and the device storage Mode D calls gave back */
    mode_d_round_metadata_trim_if_idle();
    NlrModeDPacketWorkspace &w = g_mode_d_packets;
    if(w.member_failed)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(w.member_failed);}
    if(w.failed_by_reason) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(w.failed_by_reason);}
    if(w.top_rank)         {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(w.top_rank);}
    if(w.queries)          {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(w.queries);}
    w = NlrModeDPacketWorkspace{};
}

/* A growth the device refused: said once (it is not asked for again until the next release), by the rank. */
static void nlr_mode_d_packet_refused(const char *what, size_t bytes)
{
    printf("[Mode D packets] Task %d: the device refused %.1f MB for the packet walk's %s; batches needing more walk flat "
           "until the tree is next freed.\n", ThisTask, (double) bytes / (1024.0 * 1024.0), what);
    fflush(stdout);
}

/* Room for M batch members' give-up flags and the reason tally, or false: the batch then walks flat. */
static bool nlr_mode_d_packet_workspace_reserve(int M)
{
    NlrModeDPacketWorkspace &w = g_mode_d_packets;
    if(!w.failed_by_reason) {
        w.failed_by_reason = (int *) nlr_shared_alloc_bytes((size_t) MODE_D_PACKET_FAIL_REASONS * sizeof(int), "ngl_packet_reasons");
        if(!w.failed_by_reason) {return false;}
    }
    if(w.member_capacity >= M) {return true;}
    if(w.member_refused && M >= w.member_refused) {return false;}
    const int capacity = (M + M / 8 + 1 > M) ? (M + M / 8 + 1) : M;
    int *grown = (int *) nlr_shared_alloc_bytes((size_t) capacity * sizeof(int), "ngl_packet_member_failed");
    if(!grown) {w.member_refused = M; nlr_mode_d_packet_refused("give-up flags", (size_t) capacity * sizeof(int)); return false;}
    if(w.member_failed) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(w.member_failed);}
    w.member_failed = grown; w.member_capacity = capacity;
    return true;
}

/* Room for a single-rank batch's query buffer, or null: the batch then walks flat. */
static void *nlr_mode_d_packet_query_buffer(size_t bytes)
{
    NlrModeDPacketWorkspace &w = g_mode_d_packets;
    if(w.query_bytes >= bytes) {return w.queries;}
    if(w.query_refused && bytes >= w.query_refused) {return nullptr;}
    const size_t capacity = bytes + bytes / 8;
    void *grown = nlr_shared_alloc_bytes(capacity, "ngl_packet_queries");
    if(!grown) {w.query_refused = bytes; nlr_mode_d_packet_refused("query buffer", capacity); return nullptr;}
    if(w.queries) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(w.queries);}
    w.queries = grown; w.query_bytes = capacity;
    return w.queries;
}

/* Walk the top-level tree depth-first through the same node arrays the device walk reads, calling visit(kn)
 * on every top-level node in order: an internal top-level node descends to its first child, which is itself
 * top-level, and a top leaf continues at its sibling.  A top leaf's own child link is never followed -- it is
 * the one top-level link that changes between builds (pointer fixups when particles move between chains, and
 * the redirect of a remote top leaf into the imported tree) -- so the order computed after a build stays the
 * order until the next one.  Node indices are NOT depth-first (siblings are numbered before descendants),
 * which is why a rank has to be computed at all. */
template <class Visit>
static void nlr_mode_d_top_tree_depth_first(const GxDeviceTreeView &tree, Visit visit)
{
    int guard = 0;
    for(int no = tree.node_base; no >= tree.node_base && no < tree.foreign_base && guard < tree.node_capacity; guard++) {
        const int kn = no - tree.node_base;
        const unsigned int flags = tree.node_bitflags[kn];
        if(!(flags & (1u << BITFLAG_TOPLEVEL))) {no = tree.node_sibling[kn]; continue;}
        visit(kn);
        no = (flags & (1u << BITFLAG_INTERNAL_TOPLEVEL)) ? tree.node_nextnode[kn] : tree.node_sibling[kn];
    }
}

/* Each top-level node's depth-first rank, indexed by node offset over the span the top-level nodes occupy
 * (the first nodes a build creates); -1 for the other nodes in that span.  Computed from the node arrays the
 * device walk reads, at the first use after a build, and kept until the next build: the top-level links do not
 * change between builds (the imported-tree redirects run inside the build, and the in-place pointer fixups
 * between builds touch particle chains, not the top level).  Kept rather than recomputed per batch because
 * reading those arrays on the host pulls their pages away from the device on a backend without coherent
 * host access.  Null when it cannot be had (the batch walks flat). */
void nlr_mode_d_packet_tree_rebuilt(void) {g_mode_d_packets.top_rank_current = 0;}

static const int *nlr_mode_d_packet_top_rank(const GxDeviceTreeView &tree, int *span_out, bool check_hbm = false)
{
    NlrModeDPacketWorkspace &w = g_mode_d_packets;
    if(w.top_rank_current) {*span_out = w.top_rank_span; return w.top_rank;}
    int span = 0;
    nlr_mode_d_top_tree_depth_first(tree, [&](int kn) {if(kn + 1 > span) {span = kn + 1;}});
    if(span <= 0) {return nullptr;}
    if(w.top_rank_capacity < span) {
        if(w.top_rank_refused && span >= w.top_rank_refused) {return nullptr;}
        const size_t bytes = (size_t)span * sizeof(int);
        if(check_hbm && !gizmo_gpu_let_hbm_fits(bytes)) {return nullptr;}
        int *grown = (int *) nlr_shared_alloc_bytes(bytes, "ngl_packet_top_rank");
        if(!grown) {w.top_rank_refused = span; nlr_mode_d_packet_refused("top-level order", (size_t) span * sizeof(int)); return nullptr;}
        if(w.top_rank) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(w.top_rank);}
        w.top_rank = grown; w.top_rank_capacity = span;
    }
    int *rank = w.top_rank;
    for(int kn = 0; kn < span; kn++) {rank[kn] = -1;}
    int r = 0;
    nlr_mode_d_top_tree_depth_first(tree, [&](int kn) {rank[kn] = r++;});
    w.top_rank_span = span; w.top_rank_current = 1;
    *span_out = span;
    return rank;
}

/* Reserve the largest batch that can actually choose packets. Larger batches
 * walk flat. This keeps packet growth out of the window protocol, including
 * the cases where a later slice has more received work than the first. */
static bool mode_d_reserve_window_packets(const GxDeviceTreeView &tree, long long max_batch)
{
    if(TREE_QUERY_PACKET_SIZE <= 1) {return true;}
    const int packet_limit = (gizmo_gpu_lane_count() - 1) / MODE_D_PACKET_MAX_LANES_PER_QUERY;
    const int members = (int) std::min(max_batch, (long long) packet_limit);
    if(members <= 0) {return true;}
    const NlrModeDPacketWorkspace &w = g_mode_d_packets;
    if(w.failed_by_reason && w.member_capacity >= members && w.top_rank_current) {return true;}
    size_t fresh = 0;
    if(!w.failed_by_reason) {fresh += MODE_D_PACKET_FAIL_REASONS * sizeof(int);}
    if(w.member_capacity < members) {fresh += ((size_t) members + members / 8 + 1) * sizeof(int);}
    if(fresh && !gizmo_gpu_let_hbm_fits(fresh)) {return false;}
    int span = 0;
    return nlr_mode_d_packet_workspace_reserve(members) && nlr_mode_d_packet_top_rank(tree, &span, true);
}

/* Where a packet's team keeps its state, in level-0 scratch: each member's query (position and reach) and
 * accumulator, the frontier, the record chunk, the walker's own continuations and masks, and the counters,
 * last.  The accumulators live here rather than in each member's registers because the walker is member 0:
 * a register accumulator would stay live through the whole traversal, so the walk would carry a member's
 * full state on top of its own -- the largest loops' accumulators then spill.  In scratch, a member's
 * accumulator is in registers only while that member evaluates its records. */
struct NlrModeDPacketPlan {
    size_t queries, accums, partials, frontier, frontier_masks, records, record_masks, local, local_masks, walker_masks, walker_state,
           member_state, counters, bytes;
};

/* The walker's position in the traversal, kept in team scratch between its rounds: it must survive each round
 * boundary and the members' evaluation of the record chunk, and kept in registers it would stay live through
 * that evaluation beside the members' accumulators. */
struct NlrModeDPacketWalkerState {int no, exit, item_live, local_head, local_count;};
static NlrModeDPacketPlan nlr_mode_d_packet_plan(int q, int walkers, int mask_words, int frontier_cap, int chunk_cap, size_t accum_bytes,
                                                 size_t member_state_bytes = 0)
{
    NlrModeDPacketPlan p;
    DevicePacketScratchLayout layout;
    p.queries        = layout.take((size_t) q * 4 * sizeof(double), alignof(double));
    p.accums         = layout.take((size_t) q * accum_bytes, 16);
    /* one partial result per thread while the team evaluates one member's records together */
    p.partials       = chunk_cap ? layout.take((size_t) q * accum_bytes, 16) : 0;
    p.frontier       = layout.take((size_t) frontier_cap * sizeof(device_packet_item_t), alignof(device_packet_item_t));
    p.frontier_masks = layout.take((size_t) frontier_cap * mask_words * sizeof(device_packet_mask_word_t), alignof(device_packet_mask_word_t));
    p.records        = layout.take((size_t) chunk_cap * sizeof(int), alignof(int));
    p.record_masks   = layout.take((size_t) chunk_cap * mask_words * sizeof(device_packet_mask_word_t), alignof(device_packet_mask_word_t));
    /* each walker's own continuations, its item's mask + open mask, and its position between rounds */
    p.local          = layout.take((size_t) walkers * MODE_D_PACKET_LOCAL_STACK * sizeof(device_packet_item_t), alignof(device_packet_item_t));
    p.local_masks    = layout.take((size_t) walkers * MODE_D_PACKET_LOCAL_STACK * mask_words * sizeof(device_packet_mask_word_t), alignof(device_packet_mask_word_t));
    p.walker_masks   = layout.take((size_t) walkers * 2 * mask_words * sizeof(device_packet_mask_word_t), alignof(device_packet_mask_word_t));
    p.walker_state   = layout.take((size_t) walkers * sizeof(NlrModeDPacketWalkerState), alignof(NlrModeDPacketWalkerState));
    /* A client that decides nodes itself keeps each member's running state here; the region exists only for
       such a client, so every other client's scratch request is unchanged. */
    p.member_state   = member_state_bytes ? layout.take((size_t) q * member_state_bytes, alignof(long long)) : 0;
    p.counters       = layout.take(DEVICE_PACKET_COUNTER_SLOTS * sizeof(int), alignof(long long));
    p.bytes = layout.bytes;
    return p;
}

/* One packet per team, thread m < q owning member m.  Threads [0, n_walkers) walk.  The recording client takes
 * one walker per member -- a single walker leaves the other lanes idle through a traversal that is a chain of
 * dependent loads, the shared frontier hands every opened node's sibling to an idle walker, and its claims are
 * idempotent, so their order does not matter.  Every other client keeps one walker: the export count and fill
 * write each member's running state in walk order, and an evaluating client's sums would otherwise depend on how
 * the walkers' record reservations interleave, which differs from run to run.  The members then evaluate each
 * chunk of records together, one member at a time, every thread taking every q-th record, so the members'
 * unequal record counts do not leave lanes idle.  A batch holds its root queries in
 * [0, n_local) and its received queries in [n_local, n_total); a packet never mixes the two, so its entry
 * is either the root or the union of its members' start nodes.
 *
 * The client supplies the batch and what happens at a leaf:
 *   static constexpr bool evaluates;  using Accum;   int n_local, n_total;
 *   GxDeviceTreeView tree; unsigned int type_mask; int *anomaly;
 *   void query(int kk, double *x4) const;                           position and reach
 *   void starts(int kk, const int *&nodes, int &n) const;           a received query's start nodes
 *   evaluating:  void begin(Accum &) const; void evaluate(int kk, int j, const double *x4, Accum &) const;
 *                void merge(Accum &into, const Accum &part) const;  void commit(int kk, const Accum &) const;
 *   recording:   void claim(int j) const; */
template <class Client>
struct NlrModeDPacketWalk {
    using TeamMember = Kokkos::TeamPolicy<>::member_type;
    Client cl;
    const int *local_query_counts = nullptr;
    DevicePacketTraversal<MODE_D_PACKET_LOCAL_STACK> trav;
    NlrModeDPacketPlan plan;
    int q, n_local_packets;
    int *member_failed, *failed_by_reason;
    const int *top_rank; int top_rank_span;

    /* A node-deciding client records `tag` for every member in `members`, each into its own running state. */
    KOKKOS_INLINE_FUNCTION void record_members(const device_packet_mask_word_t *members, int tag, char *member_states) const
    {
        if constexpr (gx_walk_policy_has_node_hook_v<Client>) {
            using MemberState = typename Client::MemberState;
            MemberState *states = (MemberState *) member_states;
            for(int m = 0; m < q; m++) {if(device_packet_mask_test(members, m)) {cl.record(states[m], tag);}}
        }
    }

    /* The walker: advance its item until its step budget runs out, the chunk is full, it runs out of work,
     * or the packet gives up -- deciding every node the way gx_device_tree_walk_impl decides it, for every
     * member of the item at once. */
    KOKKOS_INLINE_FUNCTION void walk(int resume, int &no, int &exit, int &item_live, int &local_head, int &local_count,
                                     device_packet_mask_word_t *mask, device_packet_mask_word_t *open_mask,
                                     device_packet_item_t *local, device_packet_mask_word_t *lmasks,
                                     const double *queries, device_packet_item_t *frontier, device_packet_mask_word_t *fmasks,
                                     int *records, device_packet_mask_word_t *rmasks, int *ctr, char *member_states) const
    {
        const GxDeviceTreeView &tree = cl.tree;
        const int W = trav.mask_words;
        int budget = trav.steps_per_round, stepped = 0;
        while(1) {
            if(!item_live || no == exit || no < 0) {
                if(trav.next_item(no, exit, mask, item_live, local_head, local_count, local, lmasks, ctr, frontier, fmasks)) {continue;}
                break;
            }
            if(budget <= 0) {break;}   /* back to the round boundary, item intact */
            budget--; stepped++;
            if(no >= tree.particle_slots && no < tree.node_base) {
                Kokkos::atomic_store(cl.anomaly, GX_WALK_ANOMALY_MALFORMED_TREE);
                trav.fail(ctr, MODE_D_PACKET_FAIL_MALFORMED); break;
            }
            if(no < tree.particle_slots) {
                if(no < tree.local_particle_slots) {   /* imported ghosts above the owned locals are stepped over */
                    if constexpr (Client::evaluates) {
                        const int r = trav.record_reserve(ctr);
                        if(r < 0) {break;}   /* chunk full: the members evaluate it, then the walk resumes here */
                        records[r] = no; device_packet_mask_copy(rmasks + (size_t) r * W, mask, W);
                    } else {
                        cl.claim(no);
                    }
                }
                no = tree.nextnode_aux[no];
                continue;
            }
            if(no >= tree.pseudo_start) {   /* pseudo-particle: another rank's subtree, nothing local below it */
                if constexpr (gx_walk_policy_has_node_hook_v<Client>) {
                    const GxNodeDecision pseudo = cl.pseudo_decision(no - tree.pseudo_start);
                    if(pseudo.action == GxNodeAction::Malformed) {
                        Kokkos::atomic_store(cl.anomaly, GX_WALK_ANOMALY_MALFORMED_TREE);
                        trav.fail(ctr, MODE_D_PACKET_FAIL_MALFORMED); break;
                    }
                    if(pseudo.action == GxNodeAction::RecordAndSibling) {record_members(mask, pseudo.tag, member_states);}
                }
                no = tree.nextnode_aux[tree.particle_slots + (no - tree.pseudo_start)];
                continue;
            }
            const int kn = no - tree.node_base;
            if(kn < 0 || kn >= tree.node_capacity) {
                Kokkos::atomic_store(cl.anomaly, GX_WALK_ANOMALY_MALFORMED_TREE);
                trav.fail(ctr, MODE_D_PACKET_FAIL_MALFORMED); break;
            }
            /* a resumed walk ends where it re-enters the top-level tree; a walk from the root descends it */
            if(resume && (tree.node_bitflags[kn] & (1u << BITFLAG_TOPLEVEL))) {item_live = 0; continue;}
            [[maybe_unused]] GxNodeDecision decision{GxNodeAction::Descend, -1};
            if constexpr (gx_walk_policy_has_node_hook_v<Client>) {
                decision = cl.node_decision(kn);
                if(decision.action == GxNodeAction::Malformed) {
                    Kokkos::atomic_store(cl.anomaly, GX_WALK_ANOMALY_MALFORMED_TREE);
                    trav.fail(ctr, MODE_D_PACKET_FAIL_MALFORMED); break;
                }
                if(decision.action == GxNodeAction::Sibling) {no = tree.node_sibling[kn]; continue;}
            }
            double len_eff = (double) tree.node_len[kn];
            if(tree.node_vmax && tree.node_ti && tree.drift_tables_ok) {
                const double dl = motion_bound_widening((double) tree.node_vmax[kn], tree.node_ti[kn], tree.ti_now, &tree.drift_tables);
                if(!motion_bound_widening_is_valid(dl)) {Kokkos::atomic_store(cl.anomaly, GX_WALK_ANOMALY_MALFORMED_TREE);}
                else {len_eff += dl;}
            }
            const double hw = 0.5 * len_eff;
            device_packet_mask_clear(open_mask, W);
            const int pruned = (cl.type_mask && tree.type_mask_trusted && !(NODE_TYPE_PRESENCE(tree.node_bitflags[kn]) & cl.type_mask));
            if(!pruned) {
                for(int m = 0; m < q; m++) {
                    if(!device_packet_mask_test(mask, m)) {continue;}
                    const double *x = queries + 4 * m;
                    if(gx_extended_overlap_wrap_and_test((double) tree.node_center[kn][0] - x[0], (double) tree.node_center[kn][1] - x[1],
                                                         (double) tree.node_center[kn][2] - x[2], hw, hw, hw, x[3])) {device_packet_mask_set(open_mask, m);}
                }
            }
            const int child = tree.node_nextnode[kn], sibling = tree.node_sibling[kn];
            if constexpr (gx_walk_policy_has_node_hook_v<Client>) {
                if(decision.action == GxNodeAction::RecordAndSibling) {record_members(open_mask, decision.tag, member_states); no = sibling; continue;}
            }
            /* nobody opens it, or it is an imported foreign subtree, which holds no locally-owned particles */
            if(!device_packet_mask_any(open_mask, W) || (child >= tree.foreign_base && child < tree.pseudo_start)) {no = sibling; continue;}
            if(!trav.descend(child, sibling, no, exit, mask, open_mask, local_head, local_count, local, lmasks,
                             ctr, frontier, fmasks, MODE_D_PACKET_FAIL_NO_CONTINUATION)) {break;}
        }
        if(stepped) {trav.ctr_add(&ctr[DEVICE_PACKET_CTR_STEPPED], stepped);}
    }

    /* The received members' entries: one item per distinct start node, its mask the members that carry it.
     * Every member's list must be strictly increasing in the top tree's depth-first rank (the order its
     * sender's export walk appended them in), and the union is pushed in decreasing rank, so the walker's
     * newest-first pop takes the items in each member's own order.  Run by thread 0; returns 0 when the
     * packet gave up. */
    KOKKOS_INLINE_FUNCTION int received_entries(int first, int q_eff, device_packet_item_t *frontier, device_packet_mask_word_t *fmasks, int *ctr) const
    {
        const GxDeviceTreeView &tree = cl.tree;
        const int W = trav.mask_words;
        int nu = 0;
        for(int m = 0; m < q_eff; m++) {
            const int *starts; int n_start;
            cl.starts(first + m, starts, n_start);
            int last_rank = -1;
            for(int k = 0; k < n_start; k++) {
                const int start = starts[k];
                const GxStartNode cls = gx_classify_start_node(start, tree);
                if(cls == GxStartNode::EndOfList) {break;}
                if(cls == GxStartNode::Skip) {continue;}
                if(cls == GxStartNode::Malformed) {
                    Kokkos::atomic_store(cl.anomaly, GX_WALK_ANOMALY_MALFORMED_TREE);
                    trav.fail(ctr, MODE_D_PACKET_FAIL_MALFORMED); return 0;
                }
                const int kn = start - tree.node_base;
                if(kn >= top_rank_span || top_rank[kn] < 0 || top_rank[kn] <= last_rank) {   /* not top-level, or out of order */
                    trav.fail(ctr, MODE_D_PACKET_FAIL_START_ORDER); return 0;
                }
                last_rank = top_rank[kn];
                int pos = -1;
                for(int u = 0; u < nu; u++) {if(frontier[u].no == start) {pos = u; break;}}
                if(pos < 0) {
                    if(nu >= trav.frontier_cap) {trav.fail(ctr, MODE_D_PACKET_FAIL_START_ROOM); return 0;}
                    pos = nu++;
                    frontier[pos].no = start; frontier[pos].exit = last_rank;   /* exit holds the rank until the sort */
                    device_packet_mask_clear(fmasks + (size_t) pos * W, W);
                }
                device_packet_mask_set(fmasks + (size_t) pos * W, m);
            }
        }
        /* decreasing rank (insertion sort over a handful of start nodes, each mask moving with its item),
           then each start node becomes its item */
        for(int a = 1; a < nu; a++) {
            const device_packet_item_t it = frontier[a];
            device_packet_mask_word_t it_mask[MODE_D_PACKET_TEAM_MAX / DEVICE_PACKET_MASK_BITS];
            device_packet_mask_copy(it_mask, fmasks + (size_t) a * W, W);
            int b = a - 1;
            while(b >= 0 && frontier[b].exit < it.exit) {
                frontier[b + 1] = frontier[b];
                device_packet_mask_copy(fmasks + (size_t) (b + 1) * W, fmasks + (size_t) b * W, W);
                b--;
            }
            frontier[b + 1] = it;
            device_packet_mask_copy(fmasks + (size_t) (b + 1) * W, it_mask, W);
        }
        for(int u = 0; u < nu; u++) {
            const int kn = frontier[u].no - tree.node_base;
            frontier[u].no = tree.node_nextnode[kn]; frontier[u].exit = tree.node_sibling[kn];   /* open the exported node */
        }
        ctr[DEVICE_PACKET_CTR_FR_PUB] = nu;
        return 1;
    }

    /* A region of the team's scratch.  Each phase takes the regions it uses, so that none is held across the
     * phases that do not. */
    template <class T> KOKKOS_INLINE_FUNCTION static T *region(char *scratch, size_t offset) {return (T *) (scratch + offset);}

    KOKKOS_INLINE_FUNCTION void operator()(const TeamMember &team) const
    {
        const int W = trav.mask_words;
        const int p = team.league_rank(), t = team.team_rank();
        const int resume = (p >= n_local_packets);
        const int first = resume ? cl.n_local + (p - n_local_packets) * q : p * q;
        const int end   = resume ? cl.n_total : cl.n_local;
        const int q_eff = (end - first < q) ? (end - first) : q;
        char *scratch = (char *) team.team_scratch(0).get_shmem(plan.bytes);
        int  *ctr     = region<int>(scratch, plan.counters);

        if(t < q_eff) {cl.query(first + t, region<double>(scratch, plan.queries) + 4 * t);}
        if(t == 0) {for(int c = 0; c < DEVICE_PACKET_COUNTER_SLOTS; c++) {ctr[c] = 0;}}
        team.team_barrier();

        /* Walker 0 holds the packet's entry -- the root, or the received members' start nodes on the frontier --
           and the others start idle and take what is published; all of it set before any walker pops. */
        if(t < trav.n_walkers) {
            device_packet_mask_word_t *mask = region<device_packet_mask_word_t>(scratch, plan.walker_masks) + (size_t) t * 2 * W;
            NlrModeDPacketWalkerState &ws = region<NlrModeDPacketWalkerState>(scratch, plan.walker_state)[t];
            ws.no = -1; ws.exit = -1; ws.item_live = 0; ws.local_head = 0; ws.local_count = 0;
            device_packet_mask_clear(mask, W);
            if(t == 0 && !resume) {
                for(int m = 0; m < q_eff; m++) {
                    if(!local_query_counts || local_query_counts[first + m] != 0) {device_packet_mask_set(mask, m);}
                }
                ws.no = cl.tree.node_base; ws.exit = -1;
                ws.item_live = device_packet_mask_any(mask, W);   /* the root: its own overlap test runs */
            } else if(t == 0) {
                received_entries(first, q_eff, region<device_packet_item_t>(scratch, plan.frontier),
                                 region<device_packet_mask_word_t>(scratch, plan.frontier_masks), ctr);   /* a failure is seen at the first round boundary */
            }
        }
        if constexpr (Client::evaluates) {if(t < q_eff) {cl.begin(region<typename Client::Accum>(scratch, plan.accums)[t]);}}
        if constexpr (gx_walk_policy_has_node_hook_v<Client>) {
            if(t < q_eff) {cl.member_begin(first + t, region<typename Client::MemberState>(scratch, plan.member_state)[t]);}
        }
        team.team_barrier();

        while(1) {
            if(t < trav.n_walkers && !ctr[DEVICE_PACKET_CTR_FAILED]) {
                /* the walkers' phase: each one's state from scratch, its traversal, its state back */
                NlrModeDPacketWalkerState &ws = region<NlrModeDPacketWalkerState>(scratch, plan.walker_state)[t];
                device_packet_mask_word_t *mask = region<device_packet_mask_word_t>(scratch, plan.walker_masks) + (size_t) t * 2 * W;
                int no = ws.no, exit = ws.exit, item_live = ws.item_live, local_head = ws.local_head, local_count = ws.local_count;
                walk(resume, no, exit, item_live, local_head, local_count, mask, mask + W,
                     region<device_packet_item_t>(scratch, plan.local) + (size_t) t * MODE_D_PACKET_LOCAL_STACK,
                     region<device_packet_mask_word_t>(scratch, plan.local_masks) + (size_t) t * MODE_D_PACKET_LOCAL_STACK * W,
                     region<double>(scratch, plan.queries),
                     region<device_packet_item_t>(scratch, plan.frontier), region<device_packet_mask_word_t>(scratch, plan.frontier_masks),
                     region<int>(scratch, plan.records), region<device_packet_mask_word_t>(scratch, plan.record_masks), ctr,
                     scratch + plan.member_state);
                if(item_live || local_count > 0) {trav.ctr_add(&ctr[DEVICE_PACKET_CTR_WORKING], 1);}
                ws.no = no; ws.exit = exit; ws.item_live = item_live; ws.local_head = local_head; ws.local_count = local_count;
            }
            const int chunk_full = trav.round_boundary(team, ctr, region<device_packet_item_t>(scratch, plan.frontier),
                                                       region<device_packet_mask_word_t>(scratch, plan.frontier_masks),
                                                       MODE_D_PACKET_FAIL_NO_PROGRESS);
            if(chunk_full < 0) {break;}   /* the packet gave up */
            if constexpr (Client::evaluates) {
                /* The chunk is full, or the traversal has finished: the team evaluates it one member at a time, thread
                   t taking records t, t + q, ...; thread 0 then adds the threads' partial results to the member's own in
                   thread order, so the sum is the same on every run. */
                /* the record count is read only once the round's verdict says no walker is still adding to it */
                if((chunk_full || ctr[DEVICE_PACKET_CTR_DONE]) && ctr[DEVICE_PACKET_CTR_RECORDS] > 0) {
                    const int *records = region<int>(scratch, plan.records);
                    const device_packet_mask_word_t *rmasks = region<device_packet_mask_word_t>(scratch, plan.record_masks);
                    typename Client::Accum *accums   = region<typename Client::Accum>(scratch, plan.accums);
                    typename Client::Accum *partials = region<typename Client::Accum>(scratch, plan.partials);
                    const int n_rec = ctr[DEVICE_PACKET_CTR_RECORDS];
                    for(int m = 0; m < q_eff; m++) {
                        const double *x = region<double>(scratch, plan.queries) + 4 * m;
                        typename Client::Accum acc;   /* in registers for this member's share only */
                        cl.begin(acc);
                        for(int r = t; r < n_rec; r += q) {
                            if(device_packet_mask_test(rmasks + (size_t) r * W, m)) {cl.evaluate(first + m, records[r], x, acc);}
                        }
                        partials[t] = acc;
                        team.team_barrier();
                        if(t == 0) {for(int l = 0; l < q; l++) {cl.merge(accums[m], partials[l]);}}
                        team.team_barrier();
                    }
                    if(t == 0) {ctr[DEVICE_PACKET_CTR_RECORDS] = 0;}
                    team.team_barrier();
                }
            }
            if(ctr[DEVICE_PACKET_CTR_DONE]) {break;}
        }

        if(ctr[DEVICE_PACKET_CTR_FAILED]) {
            const int reason = ctr[DEVICE_PACKET_CTR_FAIL_REASON];
            if(t == 0) {Kokkos::atomic_fetch_add(&failed_by_reason[(reason > 0 && reason < MODE_D_PACKET_FAIL_REASONS) ? reason : 0], 1);}
            if(t < q_eff) {member_failed[first + t] = 1;}   /* replayed flat; a malformed index then raises the flat walk's own report */
            return;
        }
        if constexpr (Client::evaluates) {if(t < q_eff) {cl.commit(first + t, region<typename Client::Accum>(scratch, plan.accums)[t]);}}
        /* Published only by a packet that completed: one that gave up leaves nothing, and its members are replayed from the start. */
        if constexpr (gx_walk_policy_has_node_hook_v<Client>) {if(t < q_eff) {cl.member_commit(first + t, region<typename Client::MemberState>(scratch, plan.member_state)[t]);}}
    }
};

/* The per-member state a node-deciding client keeps in team scratch; none for any other client. */
template <class Client>
constexpr size_t nlr_packet_member_state_bytes(void)
{
    if constexpr (gx_walk_policy_has_node_hook_v<Client>) {return sizeof(typename Client::MemberState);}
    else {return 0;}
}

/* Run a batch as packets.  Returns true with each member's give-up flag in the workspace (the caller replays
 * the flagged members flat), or false when the batch cannot walk as packets here -- no workspace, no legal
 * team, or no depth-first ranks for its received members -- in which case nothing has run and the caller
 * walks the whole batch flat.  Every allocation happens before the launch, so nothing a packet publishes is
 * ever followed by a refusal. */
template <class Client>
static bool nlr_mode_d_packet_run(const Client &cl, const char *label, const int **member_failed_out,
                                  const Kokkos::DefaultExecutionSpace *independent_wait = nullptr,
                                  const int *local_query_counts = nullptr)
{
    const int M = cl.n_total;
    /* an unfilled view is the flat walk's to report: it stops the run on it */
    if(M <= 0 || cl.tree.local_particle_slots < 0 || !nlr_mode_d_packet_workspace_reserve(M)) {return false;}
    const int *top_rank = nullptr; int top_rank_span = 0;
    if(M > cl.n_local) {top_rank = nlr_mode_d_packet_top_rank(cl.tree, &top_rank_span); if(!top_rank) {return false;}}
    NlrModeDPacketWorkspace &w = g_mode_d_packets;

    NlrModeDPacketWalk<Client> f{cl};
    f.local_query_counts = local_query_counts;
    int q = (TREE_QUERY_PACKET_SIZE < MODE_D_PACKET_TEAM_MAX) ? TREE_QUERY_PACKET_SIZE : MODE_D_PACKET_TEAM_MAX;
    f.trav.steps_per_round = MODE_D_PACKET_STEPS;
    f.trav.chunk_cap = Client::evaluates ? MODE_D_PACKET_CHUNK : 1;   /* a recording packet reserves no records */
    /* The frontier is the single walker's overflow store for its oldest continuations, and the home of a
     * received packet's entries; it is sized for both rather than left at zero. */
    auto shape = [&](int qq) {
        f.q = qq; f.trav.mask_words = device_packet_mask_words(qq);
        f.trav.frontier_cap = (qq * NODELISTLENGTH > 16) ? qq * NODELISTLENGTH : 16;
        f.trav.n_walkers = (gx_walk_policy_has_node_hook_v<Client> || Client::evaluates) ? 1 : qq;   /* only claims are order-free */
        f.plan = nlr_mode_d_packet_plan(qq, f.trav.n_walkers, f.trav.mask_words, f.trav.frontier_cap, Client::evaluates ? MODE_D_PACKET_CHUNK : 0,
                                        Client::evaluates ? sizeof(typename Client::Accum) : 0, nlr_packet_member_state_bytes<Client>());
    };
    /* The packet width this backend can launch is found once and kept: it is a property of the kernel, the
     * backend and the scratch request, none of which change during a run.  A packet wider than the legal
     * team is walked as more, narrower packets, never truncated; 0 means no width of 2 or more launches. */
    static int launch_width = -1;
    if(launch_width < 0) {
        int qq = q;
        while(qq >= 2) {shape(qq); if(gizmo_gpu_team_size_max(f, f.plan.bytes) >= qq) {break;} qq--;}
        launch_width = (qq >= 2) ? qq : 0;
    }
    if(launch_width < 2) {return false;}
    q = launch_width;
    shape(q);
    f.n_local_packets = (cl.n_local + q - 1) / q;
    const int league = f.n_local_packets + (M - cl.n_local + q - 1) / q;
    f.member_failed = w.member_failed; f.failed_by_reason = w.failed_by_reason;
    f.top_rank = top_rank; f.top_rank_span = top_rank_span;
    int *mf = w.member_failed, *fr = w.failed_by_reason;
    const int n_clear = std::max<int>(M, MODE_D_PACKET_FAIL_REASONS);
    const auto clear = KOKKOS_LAMBDA(int k) {
        if(k < M) {mf[k] = 0;}
        if(k < MODE_D_PACKET_FAIL_REASONS) {fr[k] = 0;}
    };
    if(independent_wait) {
        gizmo_gpu_kernel_launch_async(*independent_wait, "ngl_packet_clear", n_clear, clear, __FILE__, __LINE__);
        independent_wait->fence("ngl_packet_clear");
    } else {
        gizmo_gpu_kernel_launch("ngl_packet_clear", n_clear, clear);
    }
    if(independent_wait) {
        Kokkos::TeamPolicy<> policy(*independent_wait, league, q, 1);
        policy.set_scratch_size(0, Kokkos::PerTeam(f.plan.bytes));
        Kokkos::parallel_for(label, policy, f);
        if(GizmoGpuEvent::error_pending()) {
            gizmo_fatal_hard_exit_reviewed(90009002, "an asynchronous Mode D packet launch was refused",
                                           __FILE__, __LINE__, label);
        }
        independent_wait->fence(label);
    } else {
        gizmo_gpu_team_kernel_launch(label, league, q, f.plan.bytes, f);
    }
    /* Members to replay only when some packet gave up for a reason that replays. */
    int replay = 0;
    for(int k = 1; k < MODE_D_PACKET_FAIL_REASONS; k++) {replay += w.failed_by_reason[k];}
    *member_failed_out = replay ? w.member_failed : nullptr;
    return true;
}

/* The evaluating client: the batch's queries as the fused walk holds them, root queries first, and the
 * production leaf at every leaf a member's own decisions reached. */
template <typename Spec, bool Mirror>
struct NlrModeDPacketEvaluate {
    static constexpr bool evaluates = true;
    using Accum = typename Spec::AccumData;
    using ActiveData = typename Spec::ActiveData;
    using Envelope = NlrQueryEnvelope<ActiveData>;
    using Reply = NlrReplyEnvelope<Accum>;
    typename Spec::DeviceContext ctx;
    typename Spec::CallScalars cs;
    const ActiveData *ql = nullptr;                    /* root queries */
    const Envelope *received = nullptr;                /* received queries, read in place: each carries its start nodes */
    Reply *replies = nullptr;                          /* one per received query */
    const double *reach = nullptr;                     /* the search radius when the caller walks with its own; else the query's */
    int n_local = 0, n_total = 0;
    GxDeviceTreeView tree;
    unsigned int type_mask = 0;
    int *anomaly = nullptr;
    struct GxMotionTargetSet motion_targets{};
    GxLeafMirrorView leaf_mirror{};
    struct GxTouchedSet mass_verdicts{};
    int use_mass_verdict = 0;
    Accum *acc_out = nullptr;

    KOKKOS_INLINE_FUNCTION const ActiveData &act(int kk) const {return (kk < n_local) ? ql[kk] : received[kk - n_local].active;}
    KOKKOS_INLINE_FUNCTION void query(int kk, double *x4) const
    {
        const ActiveData &a = act(kk);
        x4[0] = (double) a.pos[0]; x4[1] = (double) a.pos[1]; x4[2] = (double) a.pos[2];
        x4[3] = reach ? reach[kk] : (double) a.h_search;
    }
    KOKKOS_INLINE_FUNCTION void starts(int kk, const int *&nodes, int &n) const
    {
        const Envelope &env = received[kk - n_local];
        nodes = env.NodeList; n = nlr_mode_d_envelope_nodes(env);
    }
    KOKKOS_INLINE_FUNCTION void begin(Accum &acc) const {memset((void *) &acc, 0, sizeof(Accum)); Spec::zero_accum(acc);}
    KOKKOS_INLINE_FUNCTION void evaluate(int kk, int j, const double *x4, Accum &acc) const
    {
        typename Spec::ScatterData sd{};
        NlrModeDReduceLeaf<Spec, Mirror> leaf{&ctx, &act(kk), &acc, &sd, type_mask, &cs};
        leaf.motion_targets = motion_targets;
        if constexpr (Mirror) {leaf.leaf_mirror = leaf_mirror;}
        leaf.mass_verdicts = mass_verdicts; leaf.use_mass_verdict = use_mass_verdict;
        leaf.visit(j, x4[0], x4[1], x4[2], x4[3]);
    }
    KOKKOS_INLINE_FUNCTION void merge(Accum &into, const Accum &part) const {Spec::merge_accum(into, part);}
    KOKKOS_INLINE_FUNCTION void commit(int kk, const Accum &acc) const
    {
        if(kk < n_local) {acc_out[kk] = acc; return;}
        const Envelope &env = received[kk - n_local];
        Reply &r = replies[kk - n_local];
        r.origin_slot = env.origin_slot; r.origin_rank = env.origin_rank; r.accum = acc;
    }
};

/* The recording client: one claim per reached local slot, through the production recording leaf. */
template <class QueryFn>
struct NlrModeDPacketRecord {
    static constexpr bool evaluates = false;
    struct Accum {};
    QueryFn query_fn;
    int n_local = 0, n_total = 0;
    GxDeviceTreeView tree;
    unsigned int type_mask = 0;
    int *anomaly = nullptr;
    NlrRecordLeaf leaf{};

    KOKKOS_INLINE_FUNCTION void query(int kk, double *x4) const
    {
        const int *nodes; int n;
        query_fn(kk, x4[0], x4[1], x4[2], x4[3], nodes, n);
    }
    KOKKOS_INLINE_FUNCTION void starts(int kk, const int *&nodes, int &n) const
    {
        double x, y, z, reach;
        query_fn(kk, x, y, z, reach, nodes, n);
        if(n < 0) {n = 0;}
    }
    KOKKOS_INLINE_FUNCTION void claim(int j) const {leaf.visit(j, 0, 0, 0, 0);}
};

/* Evaluate a batch -- root queries [0, n_local), received ones after -- as packets.  Returns false when it
 * did not run (the caller walks the whole batch flat); true with *replay set to the members to walk flat, or
 * null when every packet completed. */
template <typename Spec>
static bool nlr_mode_d_packet_evaluate(const typename Spec::DeviceContext &ctx, const typename Spec::CallScalars &cs,
                                       const typename Spec::ActiveData *ql,
                                       const NlrQueryEnvelope<typename Spec::ActiveData> *received,
                                       NlrReplyEnvelope<typename Spec::AccumData> *replies, const double *reach, int n_local, int M,
                                       const GxDeviceTreeView &tree, unsigned int type_mask, int *anomaly,
                                       const struct GxMotionTargetSet &motion_targets, const GxLeafMirrorView &leaf_mirror,
                                       const struct GxTouchedSet &mass_verdicts, int use_mass_verdict,
                                       typename Spec::AccumData *acc_out, const int **replay,
                                       const Kokkos::DefaultExecutionSpace *independent_wait = nullptr)
{
    auto fill = [&](auto &cl) {
        cl.ctx = ctx; cl.cs = cs; cl.ql = ql; cl.received = received; cl.replies = replies; cl.reach = reach;
        cl.n_local = n_local; cl.n_total = M; cl.tree = tree; cl.type_mask = type_mask; cl.anomaly = anomaly;
        cl.motion_targets = motion_targets; cl.mass_verdicts = mass_verdicts; cl.use_mass_verdict = use_mass_verdict;
        cl.acc_out = acc_out;
    };
    if(leaf_mirror.pos && leaf_mirror.type) {
        NlrModeDPacketEvaluate<Spec, true> cl; fill(cl); cl.leaf_mirror = leaf_mirror;
        return nlr_mode_d_packet_run(cl, Spec::loop_name, replay, independent_wait);
    }
    NlrModeDPacketEvaluate<Spec, false> cl; fill(cl);
    return nlr_mode_d_packet_run(cl, Spec::loop_name, replay, independent_wait);
}

/* Bring current exactly the local particles a fused walk is about to reach.
 *
 * Runs the traversal once with the recording policy, waits for it, advances the
 * distinct set it recorded, and leaves the cursor ready for the next pass.  The
 * evaluation that follows then walks the same tree with the same queries and
 * reaches the same leaves, now current.
 *
 * Called immediately before each evaluation rather than once per call, because
 * the search radius is what the iteration changes: a later pass can reach
 * further than an earlier one.  It costs little to repeat -- a particle advanced
 * for an earlier pass stays current for the rest of the call, and the generation
 * is per call, so the second and later passes record only what is new.
 *
 * One pass covers this rank's own queries and the ones its peers sent, in a
 * single traversal over both.  They ask the same question of the same tree and
 * write the same touched set, and which of the two a given local particle was
 * reached by is an accident of where the domain boundary fell, so separating
 * them bought nothing and cost a launch, a fence and a second drift pass.  The
 * two kinds keep the two ENTRIES the traversal already has -- this rank's root,
 * or the start nodes a peer exported -- and `query` says which this work item
 * takes by yielding a start list or none.
 *
 * `query` is device-callable and yields this work item's position, reach, and
 * either its start-node list or a negative count meaning "walk from the root".
 * Callers keep the two kinds in CONTIGUOUS index ranges, the `n_root` root
 * queries first, so that the entry a work item takes does not alternate between
 * neighbouring lanes and a packet never mixes the two. */
template <class QueryFn>
static void nlr_record_and_drift(const struct particle_data *P,
                                 unsigned int supply_mask,
                                 int use_mass_verdict,
                                 const unsigned char *mirror_type,
                                 const GxDeviceTreeView &tree,
                                 int n, int n_root, int *anomaly,
                                 const char *label,
                                 QueryFn query,
                                 bool device_only = false,
                                 void (*on_drifted)(const int *, int, void *) = nullptr,
                                 void *on_drifted_ctx = nullptr)
{
    if(n <= 0) {return;}
    /* Nothing to discover when the whole rank is already uniform: something else
     * in the step -- a tree build, a decomposition, an output -- has published
     * the full-drift certificate, and every leaf this walk can reach is current
     * by that proof.  Recording them would be a traversal spent to learn that
     * there is no work, which on an all-active call is the largest traversal of
     * the step.  This is the same early-out the neighbour-list hook applies for
     * the same reason.
     *
     * The local certificate alone is the right test here, unlike there: this
     * path imports no ghosts, and the traversal stops at the owned slots, so
     * there is no imported segment to vouch for.
     *
     * Rank-local, and safe to be: neither this test nor the drift it guards
     * enters a collective, so a rank that skips and a rank that does not still
     * meet at the same place. */
    if(gizmo_full_drift_ti() == All.Ti_Current) {return;}
    const struct GxTouchedSet ts = gx_touched_set_view();
    /* The preparation declines collectively when it cannot hold this, so an
     * absent workspace here is not a state to recover from -- but it must not be
     * walked past either, because the drift that would not happen is a particle
     * evaluated at a stale position.  Reported through the channel the caller
     * already treats as fatal, rather than returned, so this adds no path out of
     * an exchange that a peer is waiting on. */
    if(!ts.seen || !ts.list || !ts.counter) {
        /* in device memory when device_only: raised there */
        if(device_only) {gizmo_gpu_kernel_launch("nlr_mode_d_record_unavailable", 1, KOKKOS_LAMBDA(int) {Kokkos::atomic_store(anomaly, GX_WALK_ANOMALY_TOUCHED_SET_FULL);});}
        else {Kokkos::atomic_store(anomaly, GX_WALK_ANOMALY_TOUCHED_SET_FULL);}
        return;
    }
    /* All is the caller's to have brought current, once for its call or exchange: this runs per evaluation batch. */
    /* In the packet band the batch records as packets; members of a packet that gave up are then recorded by
     * the flat walk below, which completes the set (the claims a discarded packet made are kept: they are
     * deduplicated per call, and the drift consumes the set once). */
    const int *replay = nullptr;
    if(nlr_mode_d_packets_for(n, 4, device_only)) {
        NlrModeDPacketRecord<QueryFn> cl{query};
        cl.n_local = n_root; cl.n_total = n; cl.tree = tree; cl.type_mask = supply_mask; cl.anomaly = anomaly;
        cl.leaf = NlrRecordLeaf{P, ts, supply_mask, anomaly};
        cl.leaf.use_mass_verdict = use_mass_verdict; cl.leaf.mirror_type = mirror_type;
        if(nlr_mode_d_packet_run(cl, "nlr_mode_d_record_packets", &replay) && !replay) {
            gx_touched_set_drift_and_mark(All.Ti_Current, on_drifted, on_drifted_ctx);
            return;
        }
    }
    auto record = KOKKOS_LAMBDA(int kk) {
        if(replay && !replay[kk]) {return;}   /* only the members of packets that gave up */
        double qx = 0, qy = 0, qz = 0, reach = 0;
        const int *start_nodes = nullptr;
        int n_start = -1;                 /* negative: this one walks from the root */
        query(kk, qx, qy, qz, reach, start_nodes, n_start);
        NlrRecordLeaf leaf{P, ts, supply_mask, anomaly};
        leaf.use_mass_verdict = use_mass_verdict;
        leaf.mirror_type = mirror_type;
        if(n_start < 0) {
            gx_device_tree_walk_from_root(qx, qy, qz, reach, tree, leaf, anomaly, supply_mask);
        } else if(n_start > 0) {
            /* Zero start nodes means nothing on this rank was exported to this
             * query, so there is nothing of ours for it to reach -- the same
             * skip the evaluating walk makes at the same data. */
            gx_device_tree_walk(qx, qy, qz, reach, start_nodes, n_start, tree, leaf, anomaly, supply_mask);
        }
    };
    if(device_only) {
        gizmo_gpu_kernel_launch_async(Kokkos::DefaultExecutionSpace{}, label, n, record, __FILE__, __LINE__);
    } else {
        nlr_walk_for_sources(label, n, record);
    }
    gx_touched_set_drift_and_mark(All.Ti_Current, on_drifted, on_drifted_ctx);
}

/* One work item per active: build its query, walk this rank's tree from the
 * root, reduce into its own accumulator.
 *
 * The query is built HERE, on the device, from the resident particle arrays.
 * The host-walker path builds the equivalent on the host, one active at a time,
 * which is right where it runs -- a few actives -- and wrong here, where it
 * would be a serial host pass over the canonical arrays proportional to the
 * active count, on the steps that have the most actives.
 *
 * `radii` rather than the query's own stored radius: the search radius is the
 * runner's, it is what the iteration mutates between passes, and it is what the
 * host walk is given.  Reading it from anywhere else would let the two drift.
 *
 * Ownership is one accumulator per work item, so nothing is shared and nothing
 * needs an atomic.  A traversal that gave several work items a share of one
 * query -- one team per node pair, say -- would not have that property, which is
 * why it is stated rather than assumed. */
template <typename Spec>
static void nlr_mode_d_local_reduce(const typename Spec::DeviceContext &ctx,
                                    const typename Spec::CallScalars &cs,
                                    const int *active_idx,
                                    const int *active_slot,
                                    const double *radii,
                                    int n,
                                    unsigned int supply_mask,
                                    const GxDeviceTreeView &tree,
                                    typename Spec::AccumData *accums_out,
                                    int *anomaly)
{
    using ActiveData  = typename Spec::ActiveData;
    using ScatterData = typename Spec::ScatterData;

    static_assert(nlr_spec_modeb_eval_omp<Spec>() != ModeBEvalOMP::SerialOnly,
                  "Mode D evaluates a seeker's pairs on the rank that owns the neighbours, so a "
                  "pair kernel's neighbour-side writes land on the owner's own particles and need "
                  "no writeback -- but they land from many device lanes at once, so a kernel that "
                  "must run serially (a read-then-write of live neighbour state) cannot be served.");
    static_assert(Spec::search_mode == MODE_B_SEARCH_ONEWAY,
                  "Mode D prunes on the query's reach alone. A symmetric search also needs the "
                  "per-type supply bands, which are not mirrored to the device.");
    static_assert(!nlr_spec_has_bind_active_to_eval_context_v<Spec>,
                  "This Spec rebinds each active to the evaluating context before its pair kernel "
                  "runs, which the host backend does inside evaluate_pairs_post_drift. The fused "
                  "backend evaluates in a device kernel and performs no such rebind, so a received "
                  "active would still carry the sending rank's pointers. Port the rebind into the "
                  "device path before serving this Spec.");

    /* ADMISSION INVARIANT, not checkable here: EVERY ACTIVE THIS BACKEND IS GIVEN
     * IS ALREADY CURRENT AT All.Ti_Current.
     *
     * The three tests above are compile-time properties of the Spec.  This fourth
     * requirement is a property of the LIST the Spec hands in, so it cannot be
     * asserted -- but it is load-bearing in the same way, and this is where a new
     * Spec is admitted, so it is stated here rather than only where the queries
     * get built.
     *
     * It holds today by construction: core/run.cc's sync point drifts every
     * particle in every active time bin to All.Ti_Current, ActiveParticleList is
     * built from those same bins, nlr_build_active_list filters that list, and
     * nothing advances All.Ti_Current again inside the step.
     *
     * What breaks if a future Spec supplies an independent active list: this
     * backend snapshots its queries BEFORE the recording pass -- frozen ActiveData
     * on the transport path, packed envelopes on the peer path -- so a stale
     * active is baked into a snapshot no later drift can repair.  Drifting at the
     * record site would patch only the one site that re-derives its query, and
     * would leave the other two silently wrong while looking defended.  The only
     * correct remedy is to establish currentness BEFORE the first query snapshot
     * or transport packing, as part of admitting that Spec -- a change to this
     * backend's admission, not a defensive line inside the record loop. */


    if(n <= 0) {return;}

    /* The traversal reads All.BoxSize through the wrap macros, which resolve to
     * this unit's mirror; without this the box reads as zero on device and
     * periodic wrapping stops, silently and only on HIP. */
    GIZMO_GPU_ENSURE_ALL_FRESH();

    /* Record what this walk will reach and bring just those current, before it
     * runs for real.  Same tree, same queries, so the same leaves.  The record
     * tests types on the leaf mirror as it stands; the mirror is brought current
     * again after the drift, whose marks it takes, before the evaluation reads
     * positions from it. */
    const int use_mass_verdict = nlr_mode_d_keeps_mass_verdict<Spec>(nlr_walk_runs_on_device(n));
    const GxLeafMirrorView record_mirror = nlr_mode_d_leaf_mirror(nlr_walk_runs_on_device(n), tree);
    auto on_drifted_cb = [](const int *idx, int nd, void *vctx) {
        if constexpr (nlr_spec_has_mode_d_on_drifted_v<Spec>) {
            Spec::mode_d_on_drifted(*static_cast<const typename Spec::DeviceContext *>(vctx), idx, nd);
        } else {
            (void)idx; (void)nd; (void)vctx;
        }
    };
    void (*on_drifted_fn)(const int *, int, void *) =
        nlr_spec_has_mode_d_on_drifted_v<Spec> ? static_cast<void (*)(const int *, int, void *)>(on_drifted_cb) : nullptr;
    nlr_record_and_drift(
        ctx.P, supply_mask, use_mass_verdict, record_mirror.type, tree, n, n, anomaly, "nlr_mode_d_self_record",
        KOKKOS_LAMBDA(int kk, double &qx, double &qy, double &qz, double &reach,
                      const int *&start_nodes, int &n_start) {
            const ActiveData a_rec = Spec::load_active(ctx, active_slot[kk], active_idx[kk], radii[kk], cs);
            qx = (double)a_rec.pos[0]; qy = (double)a_rec.pos[1]; qz = (double)a_rec.pos[2];
            reach = radii[kk];
            /* Single-rank: every query is this rank's own and walks from the root. */
            start_nodes = nullptr; n_start = -1;
        }, false, on_drifted_fn, const_cast<typename Spec::DeviceContext *>(&ctx));

    const struct GxMotionTargetSet motion_targets = gx_motion_target_view();
    const struct GxTouchedSet mass_verdicts = use_mass_verdict ? gx_touched_set_view() : GxTouchedSet{};
    /* As on the multi-rank batch: the leaf mirror on a device batch when this rank has it, else the particle records. */
    const GxLeafMirrorView leaf_mirror = nlr_mode_d_leaf_mirror(nlr_walk_runs_on_device(n), tree);
    /* In the packet band the batch is evaluated by the same packet client as a multi-rank batch, every query a
     * root query, from a query buffer built where the particles are; the flat walk below then evaluates only
     * the members of packets that gave up, or the whole batch when packets did not run.  The buffer is built
     * only once packets are chosen, so a batch outside the band pays nothing for it. */
    bool packets_ran = false;
    const int *replay = nullptr;
    if constexpr (nlr_mode_d_evaluates_in_packets_v<Spec>) {
        if(nlr_mode_d_packets_for(n, 2)) {
            ActiveData *queries = (ActiveData *) nlr_mode_d_packet_query_buffer((size_t) n * sizeof(ActiveData));
            if(queries) {
                gizmo_gpu_kernel_launch("nlr_mode_d_build_packet_queries", n, KOKKOS_LAMBDA(int k) {
                    queries[k] = Spec::load_active(ctx, active_slot[k], active_idx[k], radii[k], cs);
                });
                /* the walk's reach is the runner's radius, as the recording pass and the flat walk take it */
                packets_ran = nlr_mode_d_packet_evaluate<Spec>(ctx, cs, queries, nullptr, nullptr, radii, n, n, tree, supply_mask,
                                                               anomaly, motion_targets, leaf_mirror, mass_verdicts, use_mass_verdict,
                                                               accums_out, &replay);
            }
        }
    }
    if(packets_ran && !replay) {
        /* every packet completed */
    } else if(leaf_mirror.pos && leaf_mirror.type) {
        nlr_walk_for_sources(Spec::loop_name, n, KOKKOS_LAMBDA(int kk) {
            if(replay && !replay[kk]) {return;}
            Spec::zero_accum(accums_out[kk]);
            const int i = active_idx[kk];
            ActiveData  a = Spec::load_active(ctx, active_slot[kk], i, radii[kk], cs);
            ScatterData s{};
            NlrModeDReduceLeaf<Spec, true> leaf{&ctx, &a, &accums_out[kk], &s, supply_mask, &cs};
            leaf.motion_targets = motion_targets;
            leaf.leaf_mirror = leaf_mirror;
            leaf.mass_verdicts = mass_verdicts; leaf.use_mass_verdict = use_mass_verdict;
            gx_device_tree_walk_from_root((double)a.pos[0], (double)a.pos[1], (double)a.pos[2],
                                          radii[kk], tree, leaf, anomaly, supply_mask);
        });
    } else {
        nlr_walk_for_sources(Spec::loop_name, n, KOKKOS_LAMBDA(int kk) {
            if(replay && !replay[kk]) {return;}
            Spec::zero_accum(accums_out[kk]);
            const int i = active_idx[kk];
            ActiveData  a = Spec::load_active(ctx, active_slot[kk], i, radii[kk], cs);
            ScatterData s{};
            NlrModeDReduceLeaf<Spec> leaf{&ctx, &a, &accums_out[kk], &s, supply_mask, &cs};
            leaf.motion_targets = motion_targets;
            leaf.mass_verdicts = mass_verdicts; leaf.use_mass_verdict = use_mass_verdict;
            gx_device_tree_walk_from_root((double)a.pos[0], (double)a.pos[1], (double)a.pos[2],
                                          radii[kk], tree, leaf, anomaly, supply_mask);
        });
    }
}


/* One evaluation launch sequence of an admitted multi-rank Mode D call: this rank's own queries (if any are
 * still unanswered) and a batch of received ones, answered from this rank's tree, on the device, whatever
 * their number -- the queries and the replies live in device memory.  No candidate list is built: the walk
 * evaluates where it lands.  The locals this walk reaches are brought current first by a recording pass over the
 * same queries and a drift of exactly what it recorded; a later batch can reach locals an earlier one did not,
 * which is why every batch discovers rather than relying on an earlier pass.
 *
 * The two kinds occupy contiguous index ranges, locals first, so the entry a work item takes does not alternate
 * between neighbouring lanes.  A local's result is ASSIGNED to its accumulator (a local query is evaluated once
 * per call; the reply merge accumulates on top of it); a received query's result is written into its reply, with
 * the query's own origin, so the rank that asked can check it.  Anomalies are raised in `anomaly`, in device
 * memory, and read by the caller once per round. */
template <typename Spec>
struct NlrModeDBatch {
    using ActiveData = typename Spec::ActiveData;
    using AccumData  = typename Spec::AccumData;
    using Envelope   = NlrQueryEnvelope<ActiveData>;
    using Reply      = NlrReplyEnvelope<AccumData>;

    static void evaluate(const typename Spec::DeviceContext& ctx, const typename Spec::CallScalars& cs,
                         const GxDeviceTreeView& tree, unsigned int neighbor_type_mask,
                         const ActiveData *locals, int n_local, AccumData *local_accums,
                         const Envelope *received, int K, Reply *replies, int *anomaly,
                         const Kokkos::DefaultExecutionSpace *eval_space = nullptr,
                         const GxLeafMirrorView *frozen_mirror = nullptr)
    {
        using ScatterData = typename Spec::ScatterData;
        static_assert(nlr_spec_modeb_eval_omp<Spec>() != ModeBEvalOMP::SerialOnly,
                      "Mode D evaluates a seeker's pairs on the rank that owns the neighbours, so a "
                      "pair kernel's neighbour-side writes land on the owner's own particles and need "
                      "no writeback -- but they land from many device lanes at once, so a kernel that "
                      "must run serially (a read-then-write of live neighbour state) cannot be served.");
        static_assert(Spec::search_mode == MODE_B_SEARCH_ONEWAY,
                      "Mode D prunes on the query's reach alone. A symmetric search also needs the "
                      "per-type supply bands, which are not mirrored to the device.");
        static_assert(!nlr_spec_has_bind_active_to_eval_context_v<Spec>,
                      "This Spec rebinds each active to the evaluating context before its pair kernel "
                      "runs, which the host backend does inside evaluate_pairs_post_drift. The device "
                      "evaluation performs no such rebind, so a received active would still carry the "
                      "sending rank's pointers. Port the rebind into the device path before serving this Spec.");

        const int M = n_local + K;
        if(M <= 0) {return;}
        /* All was brought current by the exchange this batch belongs to, once for the whole exchange. */

        const int use_mass_verdict = nlr_mode_d_keeps_mass_verdict<Spec>(true);
        const GxLeafMirrorView record_mirror = frozen_mirror ? *frozen_mirror : nlr_mode_d_leaf_mirror(true, tree);
        auto on_drifted_cb = [](const int *idx, int nd, void *vctx) {
            if constexpr (nlr_spec_has_mode_d_on_drifted_v<Spec>) {
                Spec::mode_d_on_drifted(*static_cast<const typename Spec::DeviceContext *>(vctx), idx, nd);
            } else {
                (void)idx; (void)nd; (void)vctx;
            }
        };
        void (*on_drifted_fn)(const int *, int, void *) =
            nlr_spec_has_mode_d_on_drifted_v<Spec> ? static_cast<void (*)(const int *, int, void *)>(on_drifted_cb) : nullptr;
        nlr_record_and_drift(
            ctx.P, neighbor_type_mask, use_mass_verdict, record_mirror.type, tree, M, n_local, anomaly, "nlr_mode_d_record",
            KOKKOS_LAMBDA(int kk, double &qx, double &qy, double &qz, double &reach, const int *&start_nodes, int &n_start) {
                const ActiveData &a = (kk < n_local) ? locals[kk] : received[kk - n_local].active;
                qx = (double)a.pos[0]; qy = (double)a.pos[1]; qz = (double)a.pos[2];
                reach = (double)a.h_search;
                if(kk < n_local) {start_nodes = nullptr; n_start = -1;}   /* ours: from the root */
                else {
                    const Envelope &env = received[kk - n_local];
                    start_nodes = env.NodeList; n_start = nlr_mode_d_envelope_nodes(env);
                }
            }, true, on_drifted_fn, const_cast<typename Spec::DeviceContext *>(&ctx));

        const struct GxMotionTargetSet motion_targets = gx_motion_target_view();
        const struct GxTouchedSet mass_verdicts = use_mass_verdict ? gx_touched_set_view() : GxTouchedSet{};
        const GxLeafMirrorView leaf_mirror = frozen_mirror ? *frozen_mirror : nlr_mode_d_leaf_mirror(true, tree);
        /* A loop whose evaluation may run in packets takes them in their band; the flat walk then evaluates only the
           members of packets that gave up, or the whole batch when packets did not run. */
        bool packets_ran = false;
        const int *replay = nullptr;
        if constexpr (nlr_mode_d_evaluates_in_packets_v<Spec>) {
            if(nlr_mode_d_packets_for(M, 2, true)) {
                packets_ran = nlr_mode_d_packet_evaluate<Spec>(ctx, cs, locals, received, replies, nullptr, n_local, M, tree,
                                                               neighbor_type_mask, anomaly, motion_targets, leaf_mirror,
                                                               mass_verdicts, use_mass_verdict, local_accums, &replay,
                                                               frozen_mirror ? eval_space : nullptr);
            }
        }
        if(packets_ran && !replay) {return;}   /* every packet completed */
        /* Keep replay on the packet queue. The window overlap path can wait
         * on that instance alone because its concurrent local walk is flat. */
        const Kokkos::DefaultExecutionSpace *queue = packets_ran && !frozen_mirror ? nullptr : eval_space;
        if(leaf_mirror.pos && leaf_mirror.type) {
            flat<true>(ctx, cs, tree, neighbor_type_mask, locals, n_local, local_accums, received, K, replies, anomaly,
                       replay, motion_targets, leaf_mirror, mass_verdicts, use_mass_verdict, queue, frozen_mirror != nullptr);
        } else {
            flat<false>(ctx, cs, tree, neighbor_type_mask, locals, n_local, local_accums, received, K, replies, anomaly,
                        replay, motion_targets, leaf_mirror, mass_verdicts, use_mass_verdict, queue, frozen_mirror != nullptr);
        }
    }

    /* The flat device walk: one work item per query (only the replayed members when packets ran). */
    template <bool UsesMirror>
    static void flat(const typename Spec::DeviceContext& ctx, const typename Spec::CallScalars& cs,
                     const GxDeviceTreeView& tree, unsigned int neighbor_type_mask,
                     const ActiveData *locals, int n_local, AccumData *local_accums,
                     const Envelope *received, int K, Reply *replies, int *anomaly, const int *replay,
                     const struct GxMotionTargetSet &motion_targets, const GxLeafMirrorView &leaf_mirror,
                     const struct GxTouchedSet &mass_verdicts, int use_mass_verdict,
                     const Kokkos::DefaultExecutionSpace *queue, bool window_overlap)
    {
        using ScatterData = typename Spec::ScatterData;
        const int M = n_local + K;
            const auto walk = KOKKOS_LAMBDA(int kk) {
                if(replay && !replay[kk]) {return;}   /* its packet completed: that result stands */
                const ActiveData &a = (kk < n_local) ? locals[kk] : received[kk - n_local].active;
                /* The result accumulates in place, in this query's own output (one writer per slot): nothing the size of an
                 * accumulator is held in registers across the walk. */
                AccumData *acc = (kk < n_local) ? &local_accums[kk] : &replies[kk - n_local].accum;
                Spec::zero_accum(*acc);
                ScatterData sc{};
                NlrModeDReduceLeaf<Spec, UsesMirror> leaf{&ctx, &a, acc, &sc, neighbor_type_mask, &cs};
                leaf.motion_targets = motion_targets;
                /* Named here, unconditionally, so that the capture happens outside the `if constexpr`: a device lambda
                 * may not first-capture a variable inside one. */
                const GxLeafMirrorView &mirror = leaf_mirror;
                if constexpr (UsesMirror) {leaf.leaf_mirror = mirror;} else {(void) mirror;}
                leaf.mass_verdicts = mass_verdicts; leaf.use_mass_verdict = use_mass_verdict;
                nlr_mode_d_walk_query(kk, n_local, a, received, tree, leaf, anomaly, neighbor_type_mask);
                if(kk < n_local) {return;}
                const Envelope &env = received[kk - n_local];
                Reply &r = replies[kk - n_local];
                r.origin_slot = env.origin_slot; r.origin_rank = env.origin_rank;
            };
            if(window_overlap) {
                /* Pass the functor as kernel arguments. Kokkos's default
                 * constant-memory launch waits for the previous user of its
                 * device-wide buffer, even across execution instances. */
                using WindowPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
                Kokkos::parallel_for(Spec::loop_name, WindowPolicy(*queue, 0, M), walk);
                if(GizmoGpuEvent::error_pending()) {
                    gizmo_fatal_hard_exit_reviewed(90009002, "an asynchronous Mode D window walk launch was refused",
                                                   __FILE__, __LINE__, Spec::loop_name);
                }
            } else if(queue) {
                gizmo_gpu_kernel_launch_async(*queue, Spec::loop_name, M, walk, __FILE__, __LINE__);
            } else {
                gizmo_gpu_kernel_launch(Spec::loop_name, M, walk);
            }
    }
};

static void mode_d_copy_async_to_host(const Kokkos::DefaultExecutionSpace &space, void *host_dst, const void *device_src, size_t bytes)
{
    if(bytes) {Kokkos::deep_copy(space, ModeDHostBytes((char *) host_dst, bytes), ModeDDeviceBytes((char *) device_src, bytes));}
}
static void mode_d_copy_async_to_device(const Kokkos::DefaultExecutionSpace &space, void *device_dst, const void *host_src, size_t bytes)
{
    if(bytes) {Kokkos::deep_copy(space, ModeDDeviceBytes((char *) device_dst, bytes), ModeDHostBytes((char *) host_src, bytes));}
}

static void mode_d_copy_same_node_slices(const Kokkos::DefaultExecutionSpace &space,
                                         const std::vector<ModeDWindowExchange::Slice> &slices,
                                         void *dev_base, void *pin_base, size_t rec_bytes, bool to_host)
{
    const size_t n = slices.size();
    size_t i = 0;
    while(i < n) {
        if(!slices[i].same_node || slices[i].count <= 0) {++i; continue;}
        const int dev_off = slices[i].offset;
        const int pin_off = slices[i].pin_offset;
        int run_cnt = slices[i].count;
        size_t j = i + 1;
        while(j < n && slices[j].same_node && slices[j].count > 0 &&
              slices[j].offset == dev_off + run_cnt &&
              slices[j].pin_offset == pin_off + run_cnt) {
            run_cnt += slices[j].count;
            ++j;
        }
        char *dev_ptr = static_cast<char *>(dev_base) + (size_t) dev_off * rec_bytes;
        char *pin_ptr = static_cast<char *>(pin_base) + (size_t) pin_off * rec_bytes;
        const size_t bytes = (size_t) run_cnt * rec_bytes;
        if(to_host) {mode_d_copy_async_to_host(space, pin_ptr, dev_ptr, bytes);}
        else {mode_d_copy_async_to_device(space, dev_ptr, pin_ptr, bytes);}
        i = j;
    }
}

/* One export pass over a batch of frozen queries: as packets in their band, the flat device walk otherwise and for
 * the members of packets that gave up (which then start again from nothing: a packet that gave up published
 * nothing).  Device-only, whatever the batch size. */
template <int Pass, class ActiveData>
static void mode_d_export_walk(const ModeDExportStep<Pass> &step, const ActiveData *queries, int n,
                               const GxDeviceTreeView &tree, int *anomaly)
{
    if(n <= 0) {return;}
    const int *fill_nc = nullptr;
    if constexpr (Pass == MODE_D_EXPORT_FILL) {
        fill_nc = step.out.node_count;
    }
    const int *replay = nullptr;
    if(nlr_mode_d_packets_for(n, 4, true)) {
        ModeDExportPacketClient<Pass, ActiveData> cl;
        cl.step = step; cl.queries = queries; cl.n_local = n; cl.n_total = n; cl.tree = tree; cl.anomaly = anomaly;
        if(nlr_mode_d_packet_run(cl, "nlr_mode_d_export_packets", &replay, nullptr, fill_nc) && !replay) {return;}
    }
    gizmo_gpu_kernel_launch("nlr_mode_d_export", n, KOKKOS_LAMBDA(int kk) {
        if(replay && !replay[kk]) {return;}
        /* COUNT already walked the exact same frozen tree+queries and proved zero foreign
         * topleaf overlaps for interior queries (typically 85-95% of actives); skip them. */
        if(fill_nc && fill_nc[kk] == 0) {return;}
        const ActiveData &a = queries[kk];
        ModeDExportFlatPolicy<Pass> policy{&step, {}};
        step.begin(kk, (double) a.h_search, policy.s);
        gx_device_tree_walk_from_root((double) a.pos[0], (double) a.pos[1], (double) a.pos[2], (double) a.h_search,
                                      tree, policy, anomaly, 0u);
        step.commit(kk, policy.s);
    });
    (void)gizmo_gpu_check_last_error("nlr_mode_d_export", n, 0);
}

/* An exclusive scan of n counts into out[0..n], out[n] the total. */
template <class Count, class Total>
static void mode_d_exclusive_scan(const Count *counts, Total *out, int n)
{
    Kokkos::parallel_scan("mode_d_scan", Kokkos::RangePolicy<>(0, n + 1), KOKKOS_LAMBDA(int i, Total &sum, const bool last) {
        const Total v = (i < n) ? (Total) counts[i] : (Total) 0;
        if(last) {out[i] = sum;}
        sum += v;
    });
}

template <typename ActiveData>
static void mode_d_window_pack(const Kokkos::DefaultExecutionSpace &exec, const ModeDExportRecord *sorted,
                               const int *first_record, int n_rec, const ActiveData *snapshot, int me,
                               int global_first, int n, NlrQueryEnvelope<ActiveData> *dst)
{
    Kokkos::parallel_for("mode_d_window_pack", Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(int k) {
        const int i = first_record[global_first + k];
        const ModeDExportRecord head = sorted[i];
        NlrQueryEnvelope<ActiveData> &env = dst[k];
        int c = 0;
        for(; c < NODELISTLENGTH && i + c < n_rec && sorted[i + c].peer == head.peer &&
              sorted[i + c].active == head.active; ++c) {env.NodeList[c] = sorted[i + c].node;}
        for(int j = c; j < NODELISTLENGTH; ++j) {env.NodeList[j] = -1;}
        env.origin_slot = head.active;
        env.origin_rank = me;
        env.n_nodes = c;
        env.cache_slot = -1;
        env.active = snapshot[head.active];
    });
}

/* ============================================================================
 * mode_d_exchange<Spec> -- one Mode D call's peer exchange (one iteration's, for an iterative loop), resident
 * on the device.  The host moves messages and O(NTask) counts; every query, record, envelope and reply is in
 * device memory and is touched only by device kernels and staging copies.
 *
 *   1. the queries, frozen: one kernel builds every active's query where its particle lives;
 *   2. the export count: what each query sends (mode_d_export.h), and from it each query's slice and envelope
 *      bound; the round arena grows to this iteration's bound if the device allows;
 *   3. rounds, each the largest run of whole actives whose bounds fit the arena: fill the round's records, sort
 *      them by peer, cut them into envelopes in send order, and fix the merge order. Exchange counts,
 *      continuation and any known error on host. Exchange queries and replies through fixed device
 *      windows or the staged stream, then merge in host order. Agree evaluation and merge status
 *      before publishing results;
 *   4. the results to the caller.
 *
 * The received queries are evaluated in as few batches as the device needs: a batch is evaluated when it is full
 * or when nothing more is coming this round, never merely with what has arrived so far.  This rank's own queries go
 * with the first batch, and alone only when nothing is coming: a separate evaluation would add a whole record, drift and
 * evaluate sequence, and would overlap little, since an evaluation holds the progress loop. */
template <typename Spec>
static bool mode_d_exchange(ModeDCallLease &L, const neighbor_loop_args& args, const double *radii,
                            const typename Spec::CallScalars& cs, const typename Spec::DeviceContext& ctx,
                            unsigned int type_mask, typename Spec::AccumData *accums_out,
                            const ModeDDeviceQueries *device_queries)
{
    using ActiveData = typename Spec::ActiveData;
    using AccumData  = typename Spec::AccumData;
    using Envelope   = NlrQueryEnvelope<ActiveData>;
    using Reply      = NlrReplyEnvelope<AccumData>;
    using Stream     = ModeDExchangeStream;
    static_assert(alignof(Envelope) <= alignof(ModeDSegmentHeader) && alignof(Reply) <= alignof(ModeDSegmentHeader),
                  "records follow the segment header in a staging message");

    const int N = device_queries ? device_queries->n_live : args.num_active, nt = NTask, me = ThisTask;
    const size_t q = sizeof(Envelope), r = sizeof(Reply);
    const int S = (int) L.plan.segment_records;
    const GxDeviceTreeView tree = L.tree;
    ActiveData *snapshot = (ActiveData *) L.query_snapshot;
    AccumData  *accums   = (AccumData *) L.active_accums + (device_queries ? device_queries->result_offset : 0);
    int        *flags    = L.flags;
    const bool measure_split = (me == 0);
    const double exchange_t0 = measure_split ? MPI_Wtime() : 0.0;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const Kokkos::DefaultExecutionSpace &copy_space = gx_mode_d_copy_space();
    double device_eval_walk_s = 0, metadata_d2h_sync_s = 0, reply_merge_s = 0;
    double progress_s = 0, q_wait_s = 0, r_wait_s = 0, round_vote_s = 0, alltoall_s = 0, exchange_gpu_wait_s = 0;
    const Kokkos::DefaultExecutionSpace exec;
    auto exchange_fence = [&](const Kokkos::DefaultExecutionSpace &space, const char *label) {
        const double t0 = measure_split ? MPI_Wtime() : 0.0;
        space.fence(label);
        if(measure_split) {exchange_gpu_wait_s += MPI_Wtime() - t0;}
    };
    if(measure_split) {
        g_nlr_split.d_win_ok += (L.window_records != 0);
        g_nlr_split.d_win_fb += L.window_declined;
    }
    /* A single Density subgroup can defer its terminal error bit to the
     * iteration vote if after_iter only writes private iteration state. */
    bool defer_stop_vote = false;
#if !defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE)
    if constexpr (std::is_same_v<Spec, DensitySpec>) {
        defer_stop_vote = device_queries && device_queries->single_subgroup;
    }
#endif
    L.iter_merge_pending = false;
    /* Reuse the first batch-fill event for the serialized metadata copies.  It is
     * idle before a round starts and is complete again before the next round's
     * metadata is packed; no extra global event or Cray IPC path is introduced. */
    GizmoGpuEvent &metadata_event = gx_mode_d_batch_fill_event(0);
    auto copy_metadata = [&](void *host_dst, const void *device_src, size_t bytes) {
        const double t0 = measure_split ? MPI_Wtime() : 0.0;
        /* The packed record is produced by the default execution stream; make
         * that producer visible to the dedicated copy stream before its one DMA. */
        mode_d_record_metadata_producer(metadata_event);
        if(mode_d_copy_wait_for_metadata(metadata_event, copy_space) != 0) {
            gizmo_fatal_hard_exit_reviewed(90009003, "REVIEWED_HARD_MID_PROTOCOL: the metadata copy stream could not wait for its producer",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        mode_d_copy_async_to_host(copy_space, host_dst, device_src, bytes);
        mode_d_record_copy(metadata_event, copy_space);
        mode_d_wait_for_copy(metadata_event);
        if(measure_split) {metadata_d2h_sync_s += MPI_Wtime() - t0;}
    };
    Kokkos::parallel_for("mode_d_flags_clear", Kokkos::RangePolicy<>(0, MODE_D_FLAGS), KOKKOS_LAMBDA(int k) {flags[k] = 0;});

    /* 1. the queries */
    if(N > 0 && device_queries) {
        const int *live = device_queries->live, *index = device_queries->slot_index;
        const double *radius = device_queries->slot_radius;
        const double build_t0 = measure_split ? MPI_Wtime() : 0.0;
        gizmo_gpu_kernel_launch("nlr_mode_d_build_queries", N, KOKKOS_LAMBDA(int k) {
            const int slot = live[k];
            snapshot[k] = Spec::load_active(ctx, slot, index[slot], radius[slot], cs);
        });
        if(measure_split) {device_eval_walk_s += MPI_Wtime() - build_t0;}
    } else if(N > 0) {
        mode_d_copy_async_to_device(copy_space, L.active_index, args.active_list, (size_t) N * sizeof(int));
        mode_d_copy_async_to_device(copy_space, L.active_radius, radii, (size_t) N * sizeof(double));
        int *slot = L.active_slot; const int *idx = L.active_index; const double *rad = L.active_radius;
        if(args.active_call_slot) {mode_d_copy_async_to_device(copy_space, L.active_slot, args.active_call_slot, (size_t) N * sizeof(int));}
        exchange_fence(copy_space, "mode_d_inputs");
        if(!args.active_call_slot) {Kokkos::parallel_for("mode_d_slots", Kokkos::RangePolicy<>(0, N), KOKKOS_LAMBDA(int k) {slot[k] = k;});}
        const double build_t0 = measure_split ? MPI_Wtime() : 0.0;
        gizmo_gpu_kernel_launch("nlr_mode_d_build_queries", N, KOKKOS_LAMBDA(int k) {
            snapshot[k] = Spec::load_active(ctx, slot[k], idx[k], rad[k], cs);
        });
        if(measure_split) {device_eval_walk_s += MPI_Wtime() - build_t0;}
    }

    /* 2. the export count, and the arena for it */
    const ModeDExportTopology topo{L.map, me};
    long long totals[2] = {0, 0};   /* envelope bound, records */
    if(N > 0) {
        const double walk_t0 = measure_split ? MPI_Wtime() : 0.0;
        ModeDExportStep<MODE_D_EXPORT_COUNT> count;
        count.topo = topo; count.out.nodes = L.active_nodes; count.out.envelope_bound = L.active_envelope_scan;
        mode_d_export_walk(count, snapshot, N, tree, flags + MODE_D_FLAG_WALK);
        if(measure_split) {device_eval_walk_s += MPI_Wtime() - walk_t0;}
        mode_d_exclusive_scan(L.active_nodes, L.active_node_scan, N);
        long long *bound = L.active_envelope_scan;
        Kokkos::parallel_scan("mode_d_bound_scan", Kokkos::RangePolicy<>(0, N + 1), KOKKOS_LAMBDA(int i, long long &sum, const bool last) {
            const long long v = (i < N) ? bound[i] : 0;
            if(last) {bound[i] = sum;}
            sum += v;
        });
        {
            long long *info = L.round_info; const long long *nscan = L.active_node_scan;
            Kokkos::parallel_for("mode_d_totals", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(int) {
                info[MODE_D_ROUND_TOTAL_BOUND] = bound[N]; info[MODE_D_ROUND_TOTAL_RECORDS] = nscan[N];
            });
            copy_metadata(L.host_round_metadata->round_info, L.round_info + MODE_D_ROUND_TOTAL_BOUND, sizeof(totals));
            totals[0] = L.host_round_metadata->round_info[0];
            totals[1] = L.host_round_metadata->round_info[1];
        }
        const long long want = (totals[0] < L.plan.arena_capacity_limit) ? totals[0] : L.plan.arena_capacity_limit;
        (void) mode_d_arena_grow(&L, want, q, r);   /* refused: the arena keeps its size, and the call runs more rounds */
    }

    /* 3. rounds */
    ModeDRoundArena &A = L.arena;
    int *counts = L.peer_counts;
    std::vector<int> &peer_off = L.peer_offsets;
    int a_begin = 0, round = 0, locals_done = (N == 0), stop = 0, stop_code = 0, walk_anomaly = 0;
    while(1) {
        ++round;
        peer_off[0] = 0;
        int a_end = a_begin, n_round = 0, n_rec = 0;
        const ModeDExportRecord *sorted = nullptr;
        ModeDQueryRun *query_runs = nullptr;
        if(a_begin < N && !stop_code) {
            const long long capacity = A.capacity;
            long long *info = L.round_info;
            const int first = a_begin;
            long long node_offset_base = 0;
            if(first == 0 && totals[0] <= capacity) {
                /* The count pass already returned both end-of-scan values. */
                a_end = N;
                n_rec = (int) totals[1];
            } else {
                const long long *bound = L.active_envelope_scan, *node_scan = L.active_node_scan;
                /* The largest run of whole actives whose bounds fit: one active always fits (admission). */
                Kokkos::parallel_for("mode_d_round_end", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(int) {
                    int lo = first + 1, hi = N;
                    while(lo < hi) {const int mid = lo + (hi - lo + 1) / 2; if(bound[mid] - bound[first] <= capacity) {lo = mid;} else {hi = mid - 1;}}
                    info[0] = lo; info[1] = node_scan[first]; info[2] = node_scan[lo];
                });
                copy_metadata(L.host_round_metadata->round_info, info, sizeof(L.host_round_metadata->round_info));
                a_end = (int) L.host_round_metadata->round_info[0];
                node_offset_base = L.host_round_metadata->round_info[1];
                n_rec = (int) (L.host_round_metadata->round_info[2] - node_offset_base);
            }
            n_round = a_end - a_begin;

            /* The scan counted this round's frozen walks. With no records
             * there is no fill, envelope packing or reply run list. */
            if(n_rec > 0) {
                ModeDExportStep<MODE_D_EXPORT_FILL> fill;
                fill.topo = topo; fill.first_active = a_begin;
                fill.out.node_offset = L.active_node_scan + a_begin; fill.out.node_count = L.active_nodes + a_begin;
                fill.out.node_offset_base = node_offset_base; fill.out.records = A.records; fill.out.anomaly = flags + MODE_D_FLAG_FILL;
                const double walk_t0 = measure_split ? MPI_Wtime() : 0.0;
                mode_d_export_walk(fill, snapshot + a_begin, n_round, tree, flags + MODE_D_FLAG_WALK);
                if(measure_split) {device_eval_walk_s += MPI_Wtime() - walk_t0;}

                int *round_ints = (int *) (info + MODE_D_ROUND_SPLIT);   /* the split point, then (next slot) the envelope count */
                int *n_env_dev  = (int *) (info + MODE_D_ROUND_ENVELOPES);
                sorted = mode_d_stable_radix(A.records, A.records_spare, A.scan, n_rec,
                                             KOKKOS_LAMBDA(const ModeDExportRecord &x) {return (unsigned int) x.peer;}, mode_d_key_bits(nt), round_ints);
                mode_d_envelope_boundaries(sorted, n_rec, A.scan, A.first_record, A.envelope_of, n_env_dev);
                query_runs = (ModeDQueryRun *) ((sorted == A.records) ? A.records_spare : A.records);   /* the sort's other half is free */
                mode_d_query_runs(sorted, n_rec, A.scan, A.envelope_of, a_begin, n_round, L.run_offsets, query_runs);
                int *per_peer = L.per_peer;
                Kokkos::parallel_for("mode_d_per_peer_clear", Kokkos::RangePolicy<>(0, nt + 1), KOKKOS_LAMBDA(int p) {per_peer[p] = 0;});
                if(L.window_records) {
                    const ModeDExportRecord *records = sorted;
                    const int *starts = A.first_record;
                    Kokkos::parallel_for("mode_d_window_count", Kokkos::RangePolicy<>(0, n_rec), KOKKOS_LAMBDA(int e) {
                        if(e >= *n_env_dev) {return;}
                        const int peer = records[starts[e]].peer;
                        if(peer >= 0 && peer < nt) {Kokkos::atomic_add(&per_peer[peer], 1);}
                    });
                } else {
                    mode_d_pack_envelopes(sorted, n_rec, A.first_record, n_env_dev, snapshot, me, (Envelope *) A.envelopes, per_peer, nt);
                }
            }
        }
        /* the per-peer counts and, after them, the flags, in one read (no counts when this rank sent nothing this round) */
        int *host_flags = L.host_round_metadata->flags(nt);
        if(n_rec > 0) {
            int *metadata = (int *) (L.round_info + MODE_D_ROUND_INFO);
            const int *per_peer = L.per_peer;
            Kokkos::parallel_for("mode_d_pack_round_metadata", Kokkos::RangePolicy<>(0, nt + MODE_D_ROUND_HOST_INTS),
                KOKKOS_LAMBDA(int i) {
                    metadata[i] = (i <= nt) ? per_peer[i] : flags[i - (nt + 1)];
                });
            copy_metadata(counts, metadata, (size_t) (nt + MODE_D_ROUND_HOST_INTS) * sizeof(int));
        } else {
            std::fill_n(counts, nt + 1, 0);
            copy_metadata(host_flags, flags, MODE_D_FLAGS * sizeof(int));
        }
        if(host_flags[MODE_D_FLAG_WALK] || host_flags[MODE_D_FLAG_FILL]) {
            /* The count exchange broadcasts a stop before posting payload. */
            if(!stop_code) {stop_code = host_flags[MODE_D_FLAG_FILL] ? 90001042 : 90001044;}
            if(!host_flags[MODE_D_FLAG_FILL]) {walk_anomaly = host_flags[MODE_D_FLAG_WALK];}
        }
        for(int p = 0; p < nt; p++) {peer_off[p + 1] = peer_off[p] + counts[p];}

#ifdef OTH_P0_SCOREBOARD
        OthSplitScope oth_split_scope(OTH_DENSITY,
                                      std::is_same_v<Spec, DensitySpec> && oth_split_enabled, true);
#endif
        int all_round_flags = 0;
        int round_flags = (a_end < N ? MODE_D_MORE_ACTIVES : 0) | (stop_code ? MODE_D_STOP : 0);
        if(L.window_records) {
            ModeDWindowExchange &W = g_mode_d_window_exchange;
            struct ModeDPinWindowGuard {
                bool active = false;
                void engage() {if(!active) {g_mode_d_pin_windows.in_use = true; active = true;}}
                ~ModeDPinWindowGuard() {if(active) {g_mode_d_pin_windows.in_use = false;}}
            } pin_guard;
            const bool want_pin = mode_d_use_intranode_pin() && mode_d_pin_windows_ensure();
            if(want_pin) {pin_guard.engage();}
            auto *query_send = reinterpret_cast<Envelope *>(L.windows.send[0]);
            auto *query_recv = reinterpret_cast<Envelope *>(L.windows.recv[0]);
            auto *reply_send = reinterpret_cast<Reply *>(L.windows.send[1]);
            auto *reply_recv = reinterpret_cast<Reply *>(L.windows.recv[1]);
            bool parked = false;
            bool first_slice = true;
            do {
                const double count_t0 = measure_split ? MPI_Wtime() : 0.0;
                all_round_flags = first_slice ? W.begin(counts, L.window_records, round_flags)
                                              : W.next(all_round_flags | round_flags);
                if(measure_split) {alltoall_s += MPI_Wtime() - count_t0;}
                if(all_round_flags & MODE_D_STOP) {break;}
                const size_t q_pin_send_b = (size_t) W.pin_sent * q;
                const size_t q_pin_recv_b = (size_t) W.pin_received * q;
                const size_t r_pin_send_b = (size_t) W.pin_received * r;
                const size_t r_pin_recv_b = (size_t) W.pin_sent * r;
                char *pin_send_q = (want_pin && q_pin_send_b > 0 && q_pin_send_b <= g_mode_d_pin_windows.slot_bytes)
                    ? g_mode_d_pin_windows.send : nullptr;
                char *pin_recv_q = (want_pin && q_pin_recv_b > 0 && q_pin_recv_b <= g_mode_d_pin_windows.slot_bytes)
                    ? g_mode_d_pin_windows.recv : nullptr;
                char *pin_send_r = (want_pin && r_pin_send_b > 0 && r_pin_send_b <= g_mode_d_pin_windows.slot_bytes)
                    ? g_mode_d_pin_windows.send : nullptr;
                char *pin_recv_r = (want_pin && r_pin_recv_b > 0 && r_pin_recv_b <= g_mode_d_pin_windows.slot_bytes)
                    ? g_mode_d_pin_windows.recv : nullptr;
                if(measure_split) {
                    ++g_nlr_split.d_win_rounds;
                    g_nlr_split.d_win_bytes += ((unsigned long long) W.sent + W.received) * (q + r);
                    g_nlr_split.d_win_pin_bytes += (pin_send_q ? q_pin_send_b : 0ULL)
                        + (pin_recv_q ? q_pin_recv_b : 0ULL)
                        + (pin_send_r ? r_pin_send_b : 0ULL)
                        + (pin_recv_r ? r_pin_recv_b : 0ULL);
                }

                const int feed = std::max(S, gizmo_gpu_lane_count());
                constexpr bool chunk_locals = nlr_mode_d_iterates_on_device_v<Spec> &&
                    (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly);
                const int with_locals = (!locals_done && (!chunk_locals || N <= feed)) ? N : 0;
                const bool separate_locals = !locals_done && !with_locals && N;
                int async_locals = 0;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
                if constexpr (chunk_locals && nlr_mode_d_evaluates_in_packets_v<Spec>) {
                    /* A pair kernel can be read-only even though batch preparation
                     * drifts P/CellP and updates the leaf mirror. The certificate
                     * makes both walks read-only on particles, mirrors and tree. */
                    if(separate_locals && device_queries && (W.sent || W.received) &&
                       gizmo_full_drift_ti() == All.Ti_Current) {
                        const int tail = N % feed;
                        async_locals = tail && nlr_mode_d_packets_for(tail, 2, true) ? N - tail : N;
                    }
                }
#endif
                /* Resolve dirty mirror rows before either walk starts. The
                 * full-drift certificate keeps this view current for both.
                 * Decline overlap cleanly if mirror preflight throws before posting. */
                GxLeafMirrorView mirror{};
                if(async_locals) {
                    try {
                        mirror = nlr_mode_d_leaf_mirror(true, tree);
                    } catch(...) {
                        async_locals = 0;
                    }
                }
                const GxLeafMirrorView *frozen_mirror = async_locals ? &mirror : nullptr;
                /* Kokkos partitions create ordinary runtime streams. Use the
                 * otherwise idle copy instance for the window work so the
                 * local evaluation never has to serialize with the legacy
                 * default stream. Both instances already belong to staging. */
                const auto &window_exec = async_locals ? copy_space : exec;
                auto window_ready = [&](const char *label) {
                    if(!async_locals) {exchange_fence(exec, label); return;}
                    const double t0 = measure_split ? MPI_Wtime() : 0.0;
                    mode_d_record_copy(metadata_event, window_exec);
                    mode_d_wait_for_copy(metadata_event);
                    if(measure_split) {exchange_gpu_wait_s += MPI_Wtime() - t0;}
                };

                /* The common unsliced case packs one contiguous range. On an
                 * overflow slice each nonempty peer gets its compact window span. */
                const bool whole_send = first_slice && W.sent == peer_off[nt];
                if(W.sent && whole_send) {
                    mode_d_window_pack(window_exec, sorted, A.first_record, n_rec, snapshot, me, 0, W.sent, query_send);
                }
                else {
                    for(const auto &s : W.outgoing) {
                        mode_d_window_pack(window_exec, sorted, A.first_record, n_rec, snapshot, me,
                                           peer_off[s.peer] + s.first, s.count, query_send + s.offset);
                    }
                }
                if(pin_send_q) {mode_d_copy_same_node_slices(window_exec, W.outgoing, query_send, pin_send_q, q, true);}
                if(W.sent) {window_ready("mode_d_window_query_ready");}
                W.post_hybrid(query_send, pin_send_q, query_recv, pin_recv_q, q, false);   /* posts all receives before any send */

                struct LocalEvalGuard {
                    const Kokkos::DefaultExecutionSpace *pending = nullptr;
                    const Kokkos::DefaultExecutionSpace *window_pending = nullptr;
                    ~LocalEvalGuard()
                    {
                        if(!pending) {return;}
                        try {pending->fence("mode_d_window_locals_unwind");} catch(...) {}
                        if(window_pending && window_pending != pending) {
                            try {window_pending->fence("mode_d_window_remote_unwind");} catch(...) {}
                        }
                        gizmo_fatal_hard_exit_reviewed(90009003, "REVIEWED_HARD_MID_PROTOCOL: Mode D window evaluation threw with a payload in flight",
                                                       __FILE__, __LINE__, __FUNCTION__);
                    }
                } local_eval;
                if(async_locals) {
                    const double local_t0 = measure_split ? MPI_Wtime() : 0.0;
                    local_eval.pending = &gx_mode_d_eval_space();
                    local_eval.window_pending = &window_exec;
                    /* Export fill has finished with a zero flag. Lend its word
                     * to the local eval until the join so remote status and its
                     * DMA remain separate. Local outputs never alias replies. */
                    for(int c = 0; c < async_locals;) {
                        const int m = std::min(feed, async_locals - c);
                        NlrModeDBatch<Spec>::evaluate(ctx, cs, tree, type_mask, snapshot + c, m, accums + c,
                                                      nullptr, 0, nullptr, flags + MODE_D_FLAG_FILL, local_eval.pending, frozen_mirror);
                        c += m;
                    }
                    mode_d_copy_async_to_host(*local_eval.pending, host_flags + MODE_D_FLAG_FILL,
                                              flags + MODE_D_FLAG_FILL, sizeof(int));
                    mode_d_record_copy(gx_mode_d_eval_event(0), *local_eval.pending);
                    if(measure_split) {device_eval_walk_s += MPI_Wtime() - local_t0;}
                }
                {
                    double qw = 0.0;
                    W.wait(q, false, measure_split ? &qw : nullptr);
                    if(measure_split) {q_wait_s += qw; progress_s += qw;}
                }
                if(pin_recv_q) {mode_d_copy_same_node_slices(window_exec, W.incoming, query_recv, pin_recv_q, q, false);}

                const bool evaluated = W.received || with_locals;
                const double remote_t0 = measure_split ? MPI_Wtime() : 0.0;
                if(evaluated) {
                    NlrModeDBatch<Spec>::evaluate(ctx, cs, tree, type_mask, snapshot, with_locals, accums,
                                                  query_recv, W.received, reply_send, flags + MODE_D_FLAG_WALK, &window_exec, frozen_mirror);
                }
                if(measure_split) {device_eval_walk_s += MPI_Wtime() - remote_t0;}
                if(evaluated) {
                    if(pin_send_r) {mode_d_copy_same_node_slices(window_exec, W.incoming, reply_send, pin_send_r, r, true);}
                    mode_d_copy_async_to_host(window_exec, host_flags + MODE_D_FLAG_WALK, flags + MODE_D_FLAG_WALK, sizeof(int));
                    window_ready("mode_d_window_reply_ready");
                    if(!async_locals && gizmo_gpu_check_last_error("mode_d_window_evaluate", W.received + with_locals)) {
                        stop_code = 90001044;
                    }
                    walk_anomaly = host_flags[MODE_D_FLAG_WALK];
                    if(walk_anomaly) {stop_code = 90001044;}
                    if(stop_code && W.received) {
                        Kokkos::parallel_for("mode_d_window_bad_reply", Kokkos::RangePolicy<>(window_exec, 0, W.received),
                            KOKKOS_LAMBDA(int k) {
                                reply_send[k].origin_rank = -1;
                                reply_send[k].origin_slot = -1;
                                Spec::zero_accum(reply_send[k].accum);
                            });
                        if(pin_send_r) {mode_d_copy_same_node_slices(window_exec, W.incoming, reply_send, pin_send_r, r, true);}
                        window_ready("mode_d_window_bad_reply_ready");
                    }
                }
                W.post_hybrid(reply_send, pin_send_r, reply_recv, pin_recv_r, r, true);
                /* Finish any packet tail on the window queue with its
                 * original batch shape and workspace. */
                const bool finish_locals = separate_locals && async_locals < N && !stop_code;
                if(finish_locals) {
                    const double local_t0 = measure_split ? MPI_Wtime() : 0.0;
                    for(int c = async_locals; c < N;) {
                        const int m = std::min(feed, N - c);
                        NlrModeDBatch<Spec>::evaluate(ctx, cs, tree, type_mask, snapshot + c, m, accums + c,
                                                      nullptr, 0, nullptr, flags + MODE_D_FLAG_WALK, &window_exec, frozen_mirror);
                        c += m;
                    }
                    if(measure_split) {device_eval_walk_s += MPI_Wtime() - local_t0;}
                    mode_d_copy_async_to_host(window_exec, host_flags + MODE_D_FLAG_WALK, flags + MODE_D_FLAG_WALK, sizeof(int));
                }
                {
                    double rw = 0.0;
                    W.wait(r, true, measure_split ? &rw : nullptr);
                    if(measure_split) {r_wait_s += rw; progress_s += rw;}
                }
                if(finish_locals) {
                    window_ready("mode_d_window_locals_done");
                    walk_anomaly = host_flags[MODE_D_FLAG_WALK];
                    if((!async_locals && gizmo_gpu_check_last_error("mode_d_window_locals", N)) || walk_anomaly) {
                        stop_code = 90001044;
                    }
                }
                if(async_locals) {
                    const double wait_t0 = measure_split ? MPI_Wtime() : 0.0;
                    mode_d_wait_for_copy(gx_mode_d_eval_event(0));
                    local_eval.pending = nullptr;
                    if(measure_split) {exchange_gpu_wait_s += MPI_Wtime() - wait_t0;}
                    /* The device error sentinel is shared by kernels in this
                     * translation unit. Consume it only after both queues join. */
                    if(gizmo_gpu_check_last_error("mode_d_window_overlap", N)) {stop_code = 90001044;}
                    if(host_flags[MODE_D_FLAG_FILL] && !stop_code) {
                        walk_anomaly = host_flags[MODE_D_FLAG_FILL];
                        stop_code = 90001044;
                    }
                }
                locals_done = 1;
                if(pin_recv_r && !stop_code) {mode_d_copy_same_node_slices(exec, W.outgoing, reply_recv, pin_recv_r, r, false);}

                /* When a sender's exports span multiple slices, park replies
                 * at their original envelope offsets and merge once. Thus
                 * slices do not change the per-active floating-point order. */
                if(W.sent && !whole_send && !stop_code) {
                    for(const auto &s : W.outgoing) {
                        char *dst = static_cast<char *>(A.replies) + (peer_off[s.peer] + s.first) * r;
                        char *src = reinterpret_cast<char *>(L.windows.recv[1]) + (size_t) s.offset * r;
                        const size_t bytes = (size_t) s.count * r;
                        Kokkos::deep_copy(exec, ModeDDeviceBytes(dst, bytes), ModeDDeviceBytes(src, bytes));
                    }
                    exchange_fence(exec, "mode_d_window_park_replies");
                    parked = true;
                } else if(pin_recv_r && !stop_code && (all_round_flags & MODE_D_MORE_SLICES)
                          && !(all_round_flags & MODE_D_STOP)) {
                    /* Asymmetric multi-slice guard: another rank overflowed into the next slice,
                     * so drain exec's H2D read of shared pin_recv before slice k+1 posts query Irecvs. */
                    exchange_fence(exec, "mode_d_window_pin_reply_h2d");
                }
                if(stop_code) {round_flags |= MODE_D_STOP;}
                first_slice = false;
            } while(all_round_flags & MODE_D_MORE_SLICES && !(all_round_flags & MODE_D_STOP));
            if(!(all_round_flags & MODE_D_STOP) && !stop_code && n_rec > 0) {
                const double merge_t0 = measure_split ? MPI_Wtime() : 0.0;
                mode_d_merge_replies<Spec>(query_runs, L.run_offsets, a_begin, n_round,
                                           parked ? (const Reply *) A.replies : reply_recv, me, accums,
                                           flags + MODE_D_FLAG_MERGE);
                if(measure_split) {reply_merge_s += MPI_Wtime() - merge_t0;}
                if(defer_stop_vote && !(all_round_flags & MODE_D_MORE_ACTIVES)) {
                    L.iter_merge_pending = true;
                } else {
                    mode_d_copy_async_to_host(exec, host_flags + MODE_D_FLAG_MERGE, flags + MODE_D_FLAG_MERGE, sizeof(int));
                    exchange_fence(exec, "mode_d_window_merge_done");
                    if(host_flags[MODE_D_FLAG_MERGE]) {stop_code = 90001043;}
                }
            }
        }
        Stream &X = L.stream;
        bool run_staged_round = false;
        if(!L.window_records) {
            /* Count exchange also sets up per-peer cursors and posts receives. */
            const double count_t0 = measure_split ? MPI_Wtime() : 0.0;
            run_staged_round = !X.begin_round(round, counts, S, q, r, round_flags, &all_round_flags);
            if(!run_staged_round) {all_round_flags |= MODE_D_STOP;}
            if(measure_split && nt > 1) {alltoall_s += MPI_Wtime() - count_t0;}
        }
        if(run_staged_round) {
            /* What arrives this round is known from the count exchange.  A batch holds what arrives, up to one query
             * per lane of the device (a larger batch adds no parallelism) and never fewer than one staging segment;
             * the second batch is grown only when more arrives than the first holds.  Refused growth leaves a batch
             * as it was: the round then runs in more batches. */
            long long incoming = 0;
            int in_segments = 0, in_taken = 0;
            for(int p = 0; p < nt; p++) {if(p != me) {incoming += X.recv_count(p); in_segments += X.segments_from(p);}}
            {
                const long long lanes = gizmo_gpu_lane_count(), feed = (lanes > S) ? lanes : (long long) S;
                (void) mode_d_batch_grow(&L, 0, (incoming < feed) ? incoming : feed, q, r);
                const long long rest = incoming - L.batch_capacity[0];
                if(rest > 0) {(void) mode_d_batch_grow(&L, 1, (rest < feed) ? rest : feed, q, r);}
            }
            /* the queries out: each destination's segments in order */
            int out_peer = (n_rec > 0) ? 0 : nt, out_index = 0;
            auto next_out = [&](void) {
                while(out_peer < nt && (out_peer == me || out_index >= X.segments_to(out_peer))) {out_peer++; out_index = 0;}
                return out_peer < nt;
            };
            /* the batches of received queries: one being filled, one being evaluated, and those whose replies are still going
             * out, in order */
            struct Batch {int records = 0, segments_sent = 0, state = 0;};   /* state 0 free, 1 filling, 3 evaluating, 2 answered */
            Batch batch[2];
            int filling = 0, answered_order[2] = {-1, -1}, n_answered = 0;
            batch[0].state = 1; L.batch_segments[0].clear(); L.batch_segments[1].clear();
            Stream::Segment held{}; int have_held = 0;
            /* What is being evaluated: nothing, received batch 0 or 1, or a chunk of this rank's own queries (with the batch
             * when they share one launch).  One evaluation at a time.  For a Spec that iterates on the device and whose
             * evaluation writes only its own queries' results (ModeBEvalOMP::BitwiseReadonly) it runs on the evaluation queue
             * while this loop keeps the
             * transport moving, received work goes before this rank's own, and this rank's own queries go in chunks of one
             * batch when they are more than one batch; otherwise every evaluation completes before the loop continues, in
             * today's order, with the queries riding the first batch. */
            constexpr bool overlap = nlr_mode_d_iterates_on_device_v<Spec> && (nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly);
            const Kokkos::DefaultExecutionSpace *eval_queue = overlap ? &gx_mode_d_eval_space() : nullptr;
            const long long local_chunk = gizmo_gpu_lane_count() > S ? gizmo_gpu_lane_count() : (long long) S;
            const bool locals_in_chunks = overlap && !locals_done && (long long) N > local_chunk;
            int running_batch = -1, running_locals = 0, locals_issued = locals_done ? N : 0;
            /* Non-blocking per-slot event tracking on copy_space: eliminates the blocking
             * copy_space.fence() on every poll iteration (which previously fired ~275-680 fences
             * per Mode D step on 1,024 ranks) while preserving exact per-peer FIFO segment order
             * and cross-stream (copy_space <-> eval_queue) visibility. */
            static_assert(Stream::SLOTS == GX_MODE_D_SLOTS_PER_ROLE,
                          "ModeDSegmentStream::SLOTS must match GX_MODE_D_SLOTS_PER_ROLE");
            auto record_copy_ev = [&](GizmoGpuEvent &ev) {mode_d_record_copy(ev, copy_space);};
            int qout_pending[Stream::SLOTS] = {}, qout_dest[Stream::SLOTS] = {}, qout_seg_idx[Stream::SLOTS] = {}, qout_recs[Stream::SLOTS] = {};
            int qout_fifo[Stream::SLOTS] = {}, qout_head = 0, qout_count = 0;
            int qin_pending[Stream::SLOTS] = {}, qin_inflight = 0;
            int batch_fill_pending[2] = {0, 0};
            int *walk_word_host = gx_mode_d_walk_word_host();
            int rout_pending[Stream::SLOTS] = {}, rout_needs_ev[Stream::SLOTS] = {}, rout_batch[Stream::SLOTS] = {};
            int rout_src[Stream::SLOTS] = {}, rout_idx[Stream::SLOTS] = {}, rout_recs[Stream::SLOTS] = {}, rout_status[Stream::SLOTS] = {};
            int rout_fifo[Stream::SLOTS] = {}, rout_head = 0, rout_count = 0;
            int rout_batch_inflight[2] = {0, 0};
            int rin_pending[Stream::SLOTS] = {}, rin_inflight = 0;

            bool host_work = false;
            auto drain_copy_completions = [&]() {
                /* (a) completed query staging copies or device packs -> post MPI_Isend in FIFO order */
                while(qout_count > 0) {
                    const int s = qout_fifo[qout_head];
                    if(mode_d_query_event(gx_mode_d_copy_event(GX_MODE_D_QUERIES_OUT, s)) != GIZMO_GPU_EVENT_COMPLETE) {break;}
                    qout_head = (qout_head + 1) % Stream::SLOTS;
                    qout_count--;
                    host_work = true;
                    qout_pending[s] = 0;
                    X.send_query_segment(s, qout_dest[s], qout_seg_idx[s], qout_recs[s]);
                }
                /* (b/e) drain both inbound roles in one event scan.  Each slot is
                 * released only after its own D2H/H2D copy has completed. */
                for(int s = 0; s < Stream::SLOTS; s++) {
                    if(qin_pending[s] && mode_d_query_event(gx_mode_d_copy_event(GX_MODE_D_QUERIES_IN, s)) == GIZMO_GPU_EVENT_COMPLETE) {
                        host_work = true;
                        qin_pending[s] = 0; qin_inflight--;
                        X.release(Stream::QUERIES_IN, s);
                    }
                    if(rin_pending[s] && mode_d_query_event(gx_mode_d_copy_event(GX_MODE_D_REPLIES_IN, s)) == GIZMO_GPU_EVENT_COMPLETE) {
                        host_work = true;
                        rin_pending[s] = 0; rin_inflight--;
                        X.release(Stream::REPLIES_IN, s);
                    }
                }
                for(int b = 0; b < 2; b++) {
                    if(batch_fill_pending[b] && mode_d_query_event(gx_mode_d_batch_fill_event(b)) == GIZMO_GPU_EVENT_COMPLETE) {
                        host_work = true;
                        batch_fill_pending[b] = 0;
                    }
                }
                /* (d) completed reply staging copies or device packs -> post MPI_Isend in FIFO order and recycle batches */
                while(rout_count > 0) {
                    const int s = rout_fifo[rout_head];
                    if(rout_needs_ev[s] && mode_d_query_event(gx_mode_d_copy_event(GX_MODE_D_REPLIES_OUT, s)) != GIZMO_GPU_EVENT_COMPLETE) {break;}
                    rout_head = (rout_head + 1) % Stream::SLOTS;
                    rout_count--;
                    host_work = true;
                    rout_pending[s] = 0;
                    const int b = rout_batch[s];
                    X.send_reply_segment(s, rout_src[s], rout_idx[s], rout_recs[s], rout_status[s]);
                    rout_batch_inflight[b]--;
                }
                while(n_answered > 0) {
                    const int b = answered_order[0];
                    if(batch[b].segments_sent < (int) L.batch_segments[b].size() || rout_batch_inflight[b] > 0) {break;}
                    batch[b] = Batch{}; L.batch_segments[b].clear();
                    answered_order[0] = answered_order[1]; answered_order[1] = -1;
                    n_answered--;
                    if(filling < 0) {filling = b; batch[b].state = 1;}
                }
                if(n_answered == 2) {
                    const int b = answered_order[1];
                    if(batch[b].segments_sent >= (int) L.batch_segments[b].size() && rout_batch_inflight[b] == 0) {
                        batch[b] = Batch{}; L.batch_segments[b].clear();
                        answered_order[1] = -1;
                        n_answered--;
                        if(filling < 0) {filling = b; batch[b].state = 1;}
                    }
                }
            };

            while(1) {
                if(X.has_pending_mpi()) {
                    const double progress_t0 = measure_split ? MPI_Wtime() : 0.0;
                    X.progress();
                    if(measure_split) {progress_s += MPI_Wtime() - progress_t0;}
                }
                const double poll_t0 = measure_split ? MPI_Wtime() : 0.0;
                host_work = false;
                drain_copy_completions();
                /* (a) queries out, as staging slots free */
                if(out_peer < nt) {
                    int qout_free_k[Stream::SLOTS];
                    const int n_free = X.free_slots(Stream::QUERIES_OUT, qout_free_k);
                    for(int fi = 0; fi < n_free; fi++) {
                        const int s = qout_free_k[fi];
                        if(qout_pending[s]) {continue;}
                        if(!next_out()) {break;}
                        const int recs = X.records_in_segment(X.sent_count(out_peer), out_index);
                        const size_t first_env = (size_t) peer_off[(size_t) out_peer] + (size_t) out_index * (size_t) S;
                        const Envelope *src = (const Envelope *) A.envelopes + first_env;
                        if(X.device_direct()) {
                            X.pack_device<Envelope>(Stream::QUERIES_OUT, s, out_index, recs, 0, KOKKOS_LAMBDA(Envelope *dst, int k) {
                                *dst = src[k];
                            });
                        } else {
                            mode_d_copy_async_to_host(copy_space, X.payload(Stream::QUERIES_OUT, s), src, (size_t) recs * q);
                        }
                        record_copy_ev(gx_mode_d_copy_event(GX_MODE_D_QUERIES_OUT, s));
                        host_work = true;
                        qout_pending[s] = 1; qout_dest[s] = out_peer; qout_seg_idx[s] = out_index; qout_recs[s] = recs;
                        qout_fifo[(qout_head + qout_count) % Stream::SLOTS] = s; qout_count++;
                        out_index++;
                    }
                }
                /* (c') check if the running evaluation (+ trailing 4-byte walk_word D2H on eval_queue) finished */
                if(running_batch >= 0 || running_locals) {
                    const int ev = (running_batch >= 0) ? 1 + running_batch : 0;
                    const int status = overlap ? mode_d_query_event(gx_mode_d_eval_event(ev)) : GIZMO_GPU_EVENT_COMPLETE;
                    host_work = true;
                    if(status == GIZMO_GPU_EVENT_COMPLETE) {
                        if(!overlap) {
                            mode_d_copy_async_to_host(exec, walk_word_host, flags + MODE_D_FLAG_WALK, sizeof(int));
                            exchange_fence(exec, "mode_d_staged_walk_flag");
                        }
                        const int walk_word = *walk_word_host;
                        int device_code = 0, device_line = 0;
                        const int device_stop = gizmo_gpu_consume_device_error(&device_code, &device_line);
                        if(device_stop) {
                            char reason[160];
                            snprintf(reason, sizeof(reason), "a device kernel of a Mode D evaluation stopped (code %d, line %d)", device_code, device_line);
                            gizmo_request_controlled_stop(device_code, reason, __FILE__, __LINE__, __FUNCTION__);
                        }
                        const int unclean = (walk_word || device_stop);
                        if(unclean && !stop_code) {stop_code = 90001044; walk_anomaly = walk_word;}
                        if(running_locals && locals_issued >= N) {locals_done = 1;}
                        running_locals = 0;
                        if(running_batch >= 0) {
                            const int b = running_batch;
                            if(unclean) {for(ModeDCallLease::BatchSegment &g : L.batch_segments[b]) {g.status = 1;}}
                            batch[b].state = 2; answered_order[n_answered++] = b;
                            running_batch = -1;
                        }
                    }
                }
                const bool idle = (running_batch < 0 && !running_locals);
                if(filling >= 0 && in_taken < in_segments) {
                    std::vector<ModeDCallLease::BatchSegment> &segs = L.batch_segments[filling];
                    int enq_qin = 0;
                    while(enq_qin < Stream::SLOTS) {
                        Stream::Segment seg;
                        if(have_held) {seg = held;} else if(!X.next_query_segment(seg)) {break;}
                        /* full: no room for its records, or no room in its (reserved) segment list */
                        if((seg.status == 0 && batch[filling].records + seg.records > L.batch_capacity[filling]) ||
                           segs.size() >= segs.capacity()) {held = seg; have_held = 1; break;}
                        host_work = true;
                        have_held = 0; in_taken++;
                        if(seg.status == 0) {
                            X.copy_received(Stream::QUERIES_IN, seg.slot,
                                            (char *) L.group_queries[filling] + (size_t) batch[filling].records * q, (size_t) seg.records * q);
                            record_copy_ev(gx_mode_d_copy_event(GX_MODE_D_QUERIES_IN, seg.slot));
                            segs.push_back({seg.source, seg.index, seg.records, batch[filling].records, 0});
                            batch[filling].records += seg.records;
                            qin_pending[seg.slot] = 1; qin_inflight++;
                            enq_qin++;
                        } else {
                            /* answered without being evaluated, so it holds no room in the batch */
                            segs.push_back({seg.source, seg.index, seg.records, -1, 1});
                            X.release(Stream::QUERIES_IN, seg.slot);
                        }
                    }
                    if(enq_qin > 0) {
                        record_copy_ev(gx_mode_d_batch_fill_event(filling));
                        batch_fill_pending[filling] = 1;
                    }
                }
                /* (d) replies out, batch by batch in the order they were answered */
                if(n_answered > 0) {
                    int rout_free_k[Stream::SLOTS];
                    const int n_free = X.free_slots(Stream::REPLIES_OUT, rout_free_k);
                    int fi = 0;
                    for(int ai = 0; ai < n_answered; ai++) {
                        const int b = answered_order[ai];
                        const std::vector<ModeDCallLease::BatchSegment> &segs = L.batch_segments[b];
                        while(batch[b].segments_sent < (int) segs.size()) {
                            while(fi < n_free && rout_pending[rout_free_k[fi]]) {fi++;}
                            if(fi >= n_free) {break;}
                            const int s = rout_free_k[fi++];
                            const ModeDCallLease::BatchSegment &g = segs[(size_t) batch[b].segments_sent];
                            const Reply *src = (g.status == 0) ? (const Reply *) L.group_replies[b] + g.offset : nullptr;
                            if(X.device_direct()) {
                                const int origin = g.source;
                                X.pack_device<Reply>(Stream::REPLIES_OUT, s, g.index, g.records, g.status, KOKKOS_LAMBDA(Reply *dst, int k) {
                                    if(src) {*dst = src[k];}
                                    else {dst->origin_slot = 0; dst->origin_rank = origin; Spec::zero_accum(dst->accum);}
                                });
                                record_copy_ev(gx_mode_d_copy_event(GX_MODE_D_REPLIES_OUT, s));
                                rout_needs_ev[s] = 1;
                            } else if(src) {
                                mode_d_copy_async_to_host(copy_space, X.payload(Stream::REPLIES_OUT, s), src, (size_t) g.records * r);
                                record_copy_ev(gx_mode_d_copy_event(GX_MODE_D_REPLIES_OUT, s));
                                rout_needs_ev[s] = 1;
                            } else {
                                /* the rank that asked skips every reply of an erroneous segment; these only have to be well formed */
                                Reply *rep = (Reply *) X.payload(Stream::REPLIES_OUT, s);
                                for(int k = 0; k < g.records; k++) {rep[k].origin_slot = 0; rep[k].origin_rank = g.source; Spec::zero_accum(rep[k].accum);}
                                rout_needs_ev[s] = 0;
                            }
                            host_work = true;
                            rout_pending[s] = 1; rout_batch[s] = b;
                            rout_src[s] = g.source; rout_idx[s] = g.index;
                            rout_recs[s] = g.records; rout_status[s] = g.status;
                            rout_fifo[(rout_head + rout_count) % Stream::SLOTS] = s; rout_count++;
                            batch[b].segments_sent++;
                            rout_batch_inflight[b]++;
                        }
                        if(batch[b].segments_sent < (int) segs.size()) {break;}
                    }
                }
                /* (e) replies in, each to its envelope's place */
                if(n_rec > 0) {
                    Stream::Segment seg;
                    int enq_rin = 0;
                    while(enq_rin < Stream::SLOTS && X.next_reply_segment(seg)) {
                        host_work = true;
                        if(seg.status != 0) {X.release(Stream::REPLIES_IN, seg.slot); continue;}   /* skipped: the stop is already raised */
                        const size_t first_env = (size_t) peer_off[(size_t) seg.source] + (size_t) seg.index * (size_t) S;
                        X.copy_received(Stream::REPLIES_IN, seg.slot, (char *) A.replies + first_env * r, (size_t) seg.records * r);
                        record_copy_ev(gx_mode_d_copy_event(GX_MODE_D_REPLIES_IN, seg.slot));
                        rin_pending[seg.slot] = 1; rin_inflight++;
                        enq_rin++;
                    }
                }
                drain_copy_completions();
                /* Wait for a full batch or the final incoming segment before evaluating. */
                const bool batch_full = (filling >= 0) &&
                    (have_held || batch[filling].records >= L.batch_capacity[filling] ||
                     L.batch_segments[filling].size() >= L.batch_segments[filling].capacity());
                const bool batch_ready = (filling >= 0) &&
                    (batch_full || in_taken == in_segments) &&
                    !batch_fill_pending[filling];
                /* Once this rank has raised a stop nothing more is evaluated: a ready batch is answered as erroneous (the
                 * asking rank skips it), this rank's remaining queries are given up, and the round's stop agreement ends
                 * the call. */
                if(stop_code && idle) {
                    host_work = true;
                    if(batch_ready && !L.batch_segments[filling].empty()) {
                        for(ModeDCallLease::BatchSegment &g : L.batch_segments[filling]) {g.status = 1;}
                        batch[filling].state = 2; answered_order[n_answered++] = filling;
                        const int other = 1 - filling;
                        filling = (batch[other].state == 0) ? other : -1;
                        if(filling >= 0) {batch[filling] = Batch{}; batch[filling].state = 1; L.batch_segments[filling].clear();}
                    }
                    locals_issued = N; locals_done = 1;
                } else if(idle && batch_ready && (!L.batch_segments[filling].empty() || (!locals_in_chunks && !locals_done))) {
                    host_work = true;
                    const int K = batch[filling].records, with_locals = (!locals_in_chunks && !locals_done) ? N : 0;
                    const double eval_t0 = measure_split ? MPI_Wtime() : 0.0;
                    NlrModeDBatch<Spec>::evaluate(ctx, cs, tree, type_mask, with_locals ? snapshot : nullptr, with_locals, accums,
                                                  (const Envelope *) L.group_queries[filling], K, (Reply *) L.group_replies[filling],
                                                  flags + MODE_D_FLAG_WALK, eval_queue);
                    if(measure_split) {device_eval_walk_s += MPI_Wtime() - eval_t0;}
                    if(with_locals) {running_locals = 1; locals_issued = N;}
                    if(!L.batch_segments[filling].empty()) {
                        running_batch = filling; batch[filling].state = 3;
                        const int other = 1 - filling;
                        filling = (batch[other].state == 0) ? other : -1;
                        if(filling >= 0) {batch[filling] = Batch{}; batch[filling].state = 1; L.batch_segments[filling].clear();}
                    }
                    if(overlap) {
                        mode_d_copy_async_to_host(*eval_queue, walk_word_host, flags + MODE_D_FLAG_WALK, sizeof(int));
                        if(gx_mode_d_eval_event(running_batch >= 0 ? 1 + running_batch : 0).record(*eval_queue) != 0) {
                            gizmo_fatal_hard_exit_reviewed(90009003, "REVIEWED_HARD_MID_PROTOCOL: a Mode D evaluation's completion could not be recorded",
                                                           __FILE__, __LINE__, __FUNCTION__);
                        }
                    }
                } else if(idle && locals_in_chunks && locals_issued < N) {
                    host_work = true;
                    const int c0 = locals_issued, m = ((long long) (N - c0) < local_chunk) ? N - c0 : (int) local_chunk;
                    const double eval_t0 = measure_split ? MPI_Wtime() : 0.0;
                    NlrModeDBatch<Spec>::evaluate(ctx, cs, tree, type_mask, snapshot + c0, m, accums + c0, nullptr, 0, nullptr,
                                                  flags + MODE_D_FLAG_WALK, eval_queue);
                    if(measure_split) {device_eval_walk_s += MPI_Wtime() - eval_t0;}
                    running_locals = 1; locals_issued = c0 + m;
                    mode_d_copy_async_to_host(*eval_queue, walk_word_host, flags + MODE_D_FLAG_WALK, sizeof(int));
                    if(gx_mode_d_eval_event(0).record(*eval_queue) != 0) {
                        gizmo_fatal_hard_exit_reviewed(90009003, "REVIEWED_HARD_MID_PROTOCOL: a Mode D evaluation's completion could not be recorded",
                                                       __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                if(measure_split && !host_work &&
                   (qout_count || qin_inflight || rin_inflight || rout_count ||
                    batch_fill_pending[0] || batch_fill_pending[1] || running_batch >= 0 || running_locals)) {
                    exchange_gpu_wait_s += MPI_Wtime() - poll_t0;
                }
                if(locals_done && running_batch < 0 && !running_locals && !have_held && n_answered == 0 &&
                   qout_count == 0 && rout_count == 0 && qin_inflight == 0 && rin_inflight == 0 &&
                   !batch_fill_pending[0] && !batch_fill_pending[1] &&
                   (filling < 0 || L.batch_segments[filling].empty()) && X.round_complete()) {break;}
            }
            /* Progress observed every copy and evaluation event before exiting. */
            if(overlap) {gizmo_gpu_check_last_error("mode_d_round_evaluations", N, -1);}
            if(X.errors_seen() && !stop_code) {stop_code = 90001043;}
            if(!X.errors_seen() && n_rec > 0) {
                const double merge_t0 = measure_split ? MPI_Wtime() : 0.0;
                mode_d_merge_replies<Spec>(query_runs, L.run_offsets, a_begin, n_round, (const Reply *) A.replies, me, accums,
                                           flags + MODE_D_FLAG_MERGE);
                if(measure_split) {reply_merge_s += MPI_Wtime() - merge_t0;}
                if(defer_stop_vote && !stop_code && !(all_round_flags & (MODE_D_MORE_ACTIVES | MODE_D_STOP))) {
                    L.iter_merge_pending = true;
                } else {
                    const double flags_t0 = measure_split ? MPI_Wtime() : 0.0;
                    mode_d_copy_to_host(host_flags, flags, MODE_D_FLAGS * sizeof(int));
                    if(measure_split) {metadata_d2h_sync_s += MPI_Wtime() - flags_t0;}
                    if(host_flags[MODE_D_FLAG_MERGE] && !stop_code) {stop_code = 90001043;}
                    if(host_flags[MODE_D_FLAG_WALK] && !stop_code) {stop_code = 90001044; walk_anomaly = host_flags[MODE_D_FLAG_WALK];}
                }
            }
        }
        a_begin = a_end;
        if(all_round_flags & MODE_D_STOP) {stop = 1; L.stopped = 1; break;}
        if(all_round_flags & MODE_D_MORE_ACTIVES) {continue;}

        /* The count collective already agreed completion. Only errors
         * produced after it need a terminal vote. */
        if(defer_stop_vote) {
            L.exchange_stop_code = stop_code;
        } else {
            int global_stop_code = 0;
            const double mpi_t0 = measure_split ? MPI_Wtime() : 0.0;
            MPI_Allreduce(&stop_code, &global_stop_code, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if(measure_split) {round_vote_s += MPI_Wtime() - mpi_t0;}
            if(global_stop_code) {stop = 1; L.stopped = 1;}
        }
        break;
    }

    /* 4. the results */
    if(!stop && N > 0 && accums_out) {
        mode_d_copy_async_to_host(exec, accums_out, accums, (size_t) N * sizeof(AccumData));
        exchange_fence(exec, "mode_d_exchange_results");
    }
    if(stop && stop_code) {
        printf("[%s] task %d: the device-resident exchange stopped (%s).\n", Spec::loop_name, me,
               stop_code == 90001042 ? "an export fill did not match its count"
               : stop_code == 90001043 ? "a reply or segment did not match what was asked"
               : walk_anomaly ? nlr_walk_anomaly_text(walk_anomaly) : "a device kernel of its evaluation stopped");
        fflush(stdout);
        endrun(stop_code);
    }
    if(measure_split) {
        g_nlr_split.total_rounds += round;
        g_nlr_split.eval_walk_s += device_eval_walk_s;
        g_nlr_split.meta_d2h_s += metadata_d2h_sync_s;
        g_nlr_split.progress_s += progress_s;
        g_nlr_split.q_wait_s += q_wait_s;
        g_nlr_split.r_wait_s += r_wait_s;
        g_nlr_split.round_vote_s += round_vote_s;
        g_nlr_split.alltoall_s += alltoall_s;
        g_nlr_split.merge_s += reply_merge_s;
        const double other_s = MPI_Wtime() - exchange_t0
            - (device_eval_walk_s + metadata_d2h_sync_s + progress_s + round_vote_s + alltoall_s + reply_merge_s);
        g_nlr_split.exchange_other_s += other_s;
        g_nlr_split.exchange_gpu_wait_s += exchange_gpu_wait_s;
        g_nlr_split.exchange_copy_book_s += other_s - exchange_gpu_wait_s;
    }
    return stop != 0;
}

/* ============================================================================
 * nlr_iter_dispatch_subgroup_mode_a<Spec>(drv, sg).
 *
 * Per-iter Mode A dispatch for one subgroup. Cached oversized CSR + rebuild
 * trigger preserve legacy density_gpu.cc:140-220 session semantics.
 *
 * Lifecycle assumptions (set up by run_neighbor_loop_iterative + driver):
 *   - drv.acquire_arena_and_init_ctx_mode_a() ran ONCE before any subgroup
 *     dispatch. drv.ctx.P/CellP point at arena-resident P_gpu/CellP_gpu.
 *   - drv.arena_acquired = true; drv.ctx_initialized = true.
 *
 * Per-iter sequence:
 *   1. If !drv.mode_a_csr_valid[sg]: rebuild CSR with current compacted-
 *      active radii × Spec::mode_a_csr_buffer_factor. Frees old gnl/lookup
 *      (passing SIDX). Populates csr_offset_lookup + csr_buffered_h keyed
 *      on subgroup-slot-at-build-time.
 *   2. ghost_write_detector_begin + ghost_writeback_begin (gated on Spec
 *      traits + path → fires for Mode A iter + uses_ghost_writeback=true,
 *      e.g. ags_density wakeup; no-op for non-j-write Specs / harness).
 *   3. Stage d_actives via Spec::load_active (compacted indices, reused
 *      across serial subgroups/iters and released before any CSR rebuild).
 *   4. Pair-kernel launch over compacted active set, writing directly into
 *      driver-owned accum_uvm[sg][slot].
 *   5. ghost_writeback_end + ghost_write_detector_end.
 * NO apply_active_writeback — final-only at driver level (post-iter-loop).
 *
 * CSR row-key invariant: rows in
 * cached_gnl are in COMPACTED-AT-BUILD-TIME order. csr_offset_lookup[sg]
 * maps subgroup-slot → compacted-build-time row index. Active-set
 * compaction in later iters does NOT re-key rows; converged slots simply
 * aren't walked. Rebuild creates a fresh lookup and discards the old one.
 *
 * Buffer-exceedance rebuild trigger: handled at outer-iter level AFTER
 * after_iter (post-radii mutation on AdjustRadius). Helper just consumes
 * the csr_valid[sg] flag.
 * ========================================================================== */
template <typename Spec>
static void nlr_iter_dispatch_subgroup_mode_a(NlrIterDriver<Spec>& drv, int sg)
{
    using ActiveData   = typename Spec::ActiveData;
    using AccumData    = typename Spec::AccumData;
    using ScatterData  = typename Spec::ScatterData;
    using NeighborData = typename Spec::NeighborData;


    const NlrSubgroup& sgr = drv.args.subgroups[sg];
    const int n_compacted  = drv.active_set_size[sg];

    /* Collective-symmetry: ghost_writeback_begin/end MUST fire on every rank
     * for uses_ghost_writeback Specs — even
     * empty-actives ranks, otherwise reverse-comm deadlocks. Hoist the
     * dispatch hooks outside the n_compacted<=0 short-circuit. The
     * kernel-side work between begin/end is gated on n_compacted > 0. */
    std::vector<int> active_particle_indices_iter(n_compacted > 0 ? n_compacted : 0);
    for (int k = 0; k < n_compacted; k++) {
        int slot = drv.active_set_uvm[sg][k];
        active_particle_indices_iter[k] = sgr.active_indices[slot];
    }
    NeighborLoopPlan plan;
    plan.path              = NeighborLoopPlan::Path::ModeA_GpuNgl;
    neighbor_loop_args sub = drv.args;
    sub.active_list = (n_compacted > 0) ? active_particle_indices_iter.data() : nullptr;
    sub.num_active  = n_compacted;

    /* ===== (1) Build / rebuild CSR if invalid =====
     * The reimport/re-arena lifecycle lives
     * EXCLUSIVELY in the outer pre-dispatch union rebuild (run_neighbor_loop_iterative
     * step a-pre), which uses the union mask across all globally-active
     * subgroups. Inside this helper, when !mode_a_csr_valid[sg], the ghost
     * pool / arena / ctx are already correct (handled by the outer sweep);
     * we just need to free + rebuild the local CSR for this subgroup. */
    gpu_spatial_index_t *sidx = nlr_resolve_sidx_cache(Spec::sidx_cache_kind,
                                                         Spec::loop_name);
    if (!drv.mode_a_csr_valid[sg] && n_compacted > 0) {
        /* Free old cached CSR / lookup state by POINTER STATE (mode_a_csr_valid=false can mean "allocated
         * but invalid, pending rebuild"; check pointers, not flag). */
        if (drv.mode_a_cached_gnl[sg].offsets != nullptr ||
            drv.mode_a_cached_gnl[sg].neighbors != nullptr) {
            gpu_ngb_list_free(&drv.mode_a_cached_gnl[sg]);
            drv.mode_a_cached_gnl[sg] = gpu_neighbor_list_t{};
        }
        if (drv.mode_a_csr_offset_lookup[sg]) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drv.mode_a_csr_offset_lookup[sg]);
            drv.mode_a_csr_offset_lookup[sg] = nullptr;
        }
        if (drv.mode_a_csr_buffered_h[sg]) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drv.mode_a_csr_buffered_h[sg]);
            drv.mode_a_csr_buffered_h[sg] = nullptr;
        }
        /* Release shared staging before CSR construction so peak device HBM
         * never holds both staging and a fresh gpu_ngb_list_build. */
        if (drv.mode_a_d_actives) {
            nlr_active_stage_free(drv.mode_a_d_actives);
            drv.mode_a_d_actives = nullptr;
            drv.mode_a_d_actives_cap = 0;
        }
        if (drv.mode_a_iter_slots) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drv.mode_a_iter_slots);
            drv.mode_a_iter_slots = nullptr;
            drv.mode_a_iter_slots_cap = 0;
        }

        /* Build oversized CSR with CURRENT active set (compacted) and
         * oversized radii × buffer_factor. */
        std::vector<int>    active_particle_indices_host_build(n_compacted);
        std::vector<double> radii_buffered_host_build(n_compacted);
        for (int k = 0; k < n_compacted; k++) {
            int slot = drv.active_set_uvm[sg][k];
            active_particle_indices_host_build[k] = sgr.active_indices[slot];
            radii_buffered_host_build[k]          = drv.radii_uvm[sg][slot] * Spec::mode_a_csr_buffer_factor;
        }
        /* This subgroup's list: the caller's (NlrSubgroup::external_csr; the
         * entry admits it only for a single-pass loop), shown to answer this
         * loop's search and then staged, or built here.  A failure on either
         * side leaves the CSR invalid rather than returning: the ghost-writeback
         * pair below fires on every rank, so a return here would leave the peers
         * waiting on a reverse-comm that never comes -- a hang, which is the one
         * outcome worse than the stop itself. */
        bool listed = false;   /* a list with its row index is in place */
        const nlr_external_csr *caller_list = sgr.external_csr;
        if (caller_list != nullptr) {
            /* The list's rows carry the loop's search radius itself: the buffer
             * factor only pads a list the runner builds for an iteration to grow
             * into, and a caller-built list serves one pass. */
            std::vector<double> radii_host_build(n_compacted);
            for (int k = 0; k < n_compacted; k++) {
                radii_host_build[k] = drv.radii_uvm[sg][drv.active_set_uvm[sg][k]];
            }
            int         csr_code = 0;
            const char *csr_err  = nlr_external_csr_mismatch<Spec>(
                caller_list, active_particle_indices_host_build.data(), n_compacted,
                radii_host_build.data(), sgr.j_type_bitmask, &csr_code);
            if (csr_err != nullptr) {
                fprintf(stderr, "[neighbor_loop_runner rank=%d caller=%s subgroup=%d] external-CSR contract violation: %s\n",
                        ThisTask, Spec::loop_name, sg, csr_err);
                fflush(stderr);
                endrun(csr_code);
            } else if (nlr_stage_external_csr_into_gnl(caller_list, &drv.mode_a_cached_gnl[sg], Spec::loop_name)) {
                listed = true;
            } else {
                gpu_ngb_list_free(&drv.mode_a_cached_gnl[sg]);
                drv.mode_a_cached_gnl[sg] = gpu_neighbor_list_t{};
            }
        } else {
        const size_t radii_oversized_bytes = (size_t) n_compacted * sizeof(double);
        double *radii_oversized_uvm = (double *) nlr_shared_alloc_bytes(radii_oversized_bytes, "modea_radii");
        if (radii_oversized_uvm != NULL) {
        for (int k = 0; k < n_compacted; k++) radii_oversized_uvm[k] = radii_buffered_host_build[k];

        gpu_ngb_list_build(drv.ctx.P, drv.ctx.num_total,
                           active_particle_indices_host_build.data(), n_compacted,
                           Spec::search_mode,
                           (int)sgr.j_type_bitmask,
                           &drv.mode_a_cached_gnl[sg], sidx,
                           1.0, radii_oversized_uvm, nullptr, Spec::loop_name,
                           nlr_spec_symmetric_j_radius_scale<Spec>(),
                           Spec::radius_policy);
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(radii_oversized_uvm);
        /* A build that ran out of memory hands back the empty list and has already
         * asked for the stop. Its row index is absent, which is exactly what the
         * kernel below reads first, so the CSR must not be marked valid. */
        listed = (drv.mode_a_cached_gnl[sg].d_active != nullptr);
        } else {
            nlr_stop_no_staging_memory(Spec::loop_name, "the oversized per-active search radii",
                                       radii_oversized_bytes);
        }
        }   /* list built here */
        if (listed) {

        /* Allocate csr_offset_lookup + csr_buffered_h sized to subgroup max.
         * Lookup keyed on subgroup-slot (invariant):
         *   csr_offset_lookup[slot] = build-time row index (0..n_compacted-1),
         *                              or -1 if slot wasn't in build-time set
         *                              (shouldn't happen — rebuild covers all
         *                              current actives, and converged slots
         *                              never re-enter active_set). */
        const int n_max = sgr.num_active_local;
        const size_t csr_lookup_bytes = (size_t) n_max * sizeof(int);
        const size_t csr_h_bytes      = (size_t) n_max * sizeof(double);
        drv.mode_a_csr_offset_lookup[sg] = (int *) nlr_shared_alloc_bytes(csr_lookup_bytes, "modea_csr_lookup");
        drv.mode_a_csr_buffered_h[sg]    = (double *) nlr_shared_alloc_bytes(csr_h_bytes, "modea_csr_h");
        if (!drv.mode_a_csr_offset_lookup[sg] || !drv.mode_a_csr_buffered_h[sg]) {
            if (drv.mode_a_csr_offset_lookup[sg]) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drv.mode_a_csr_offset_lookup[sg]);
                drv.mode_a_csr_offset_lookup[sg] = nullptr;
            }
            if (drv.mode_a_csr_buffered_h[sg]) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drv.mode_a_csr_buffered_h[sg]);
                drv.mode_a_csr_buffered_h[sg] = nullptr;
            }
            nlr_stop_no_staging_memory(Spec::loop_name, "the CSR row lookup",
                                       csr_lookup_bytes + csr_h_bytes);
        } else {
        for (int s = 0; s < n_max; s++) {
            drv.mode_a_csr_offset_lookup[sg][s] = -1;
            drv.mode_a_csr_buffered_h[sg][s]    = 0.0;
        }
        for (int k = 0; k < n_compacted; k++) {
            int slot = drv.active_set_uvm[sg][k];
            drv.mode_a_csr_offset_lookup[sg][slot] = k;
            drv.mode_a_csr_buffered_h[sg][slot]    = radii_buffered_host_build[k];
        }
        drv.mode_a_csr_valid[sg] = true;
        }   /* CSR row lookup obtained */
        }   /* neighbour list in place */
    }

    /* ===== (2) Ghost write detector + writeback begin =====
     * UNCONDITIONAL: fires on every rank for
     * uses_ghost_writeback Specs, INCLUDING empty-actives ranks, to keep
     * MPI reverse-comm collectives in lockstep with non-empty ranks.
     * Plan.path == ModeA_GpuNgl gates the dispatch hooks via
     * nlr_path_uses_imported_ghosts; uses args (post-import). */
    nlr_dispatch_ghost_write_detector_begin<Spec>(sub, plan);
    nlr_dispatch_ghost_writeback_begin<Spec>(sub, plan);

    /* The CSR is what the kernel walks, so an unbuilt one means no work this
     * iteration -- but the writeback pair above and below still runs. */
    if (n_compacted > 0 && drv.mode_a_csr_valid[sg]) {
        /* ===== (3) Stage d_actives + (4) pair-kernel launch =====
         * CSR ROW LOOKUP USAGE:
         *   slot = active_set[k]
         *   row  = csr_offset_lookup[slot]    (build-time row index)
         *   i    = d_active[row]              (particle index at build-time)
         *   h    = radii_uvm[slot]            (current radius — kernel filter)
         * CSR build uses drv.ctx.num_total (= post-import effective num_total).
         * Walk gnl.offsets[row]..offsets[row+1]. */
        /* Non-throwing on both, matching run_mode_a. The staged actives are
         * device-resident, and device memory is exhausted PER RANK rather than
         * node-wide, so a throw here would escape a single rank while its peers
         * sat in the reverse-comm collectives below -- a hang instead of a
         * reported stop. Failure is handled like a subgroup with nothing left to
         * do: the work below is skipped, the stop is requested, and control falls
         * through to the UNCONDITIONAL writeback_end, so every rank still enters
         * the collectives the same number of times. */
        /* Reuse one driver-owned device staging buffer across serially-dispatched Mode A
         * subgroups and iterations (peak footprint is max_sg rather than sum_sg), and write
         * pair accumulators directly into drv.accum_uvm[sg][slot] to eliminate per-iter
         * d_accums alloc/free fences and the serial host scatter loop. */
        int *dispatch_slots = drv.active_set_uvm[sg];
        int  n_dispatch     = n_compacted;
        if constexpr (nlr_spec_has_is_active_for_iter_v<Spec>) {
            if (drv.mode_a_iter_slots_cap < n_compacted || drv.mode_a_iter_slots == nullptr) {
                if (drv.mode_a_iter_slots != nullptr) {
                    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drv.mode_a_iter_slots);
                    drv.mode_a_iter_slots = nullptr;
                    drv.mode_a_iter_slots_cap = 0;
                }
                int *buf = (int *) nlr_shared_alloc_bytes(
                    (size_t)n_compacted * sizeof(int), "modea_iter_slots");
                if (buf != nullptr) {
                    drv.mode_a_iter_slots = buf;
                    drv.mode_a_iter_slots_cap = n_compacted;
                }
            }
            if (drv.mode_a_iter_slots != nullptr) {
                int *out_slots = drv.mode_a_iter_slots;
                int cnt = 0;
                for (int k = 0; k < n_compacted; k++) {
                    const int slot = drv.active_set_uvm[sg][k];
                    const int i    = sgr.active_indices[slot];
                    if (Spec::is_active_for_iter(drv.args, i, drv.iter_index)) {
                        out_slots[cnt++] = slot;
                    }
                }
                dispatch_slots = out_slots;
                n_dispatch     = cnt;
            }
        }
        if (n_dispatch > 0) {
        if (drv.mode_a_d_actives_cap < n_dispatch || drv.mode_a_d_actives == nullptr) {
            if (drv.mode_a_d_actives != nullptr) {
                nlr_active_stage_free(drv.mode_a_d_actives);
                drv.mode_a_d_actives = nullptr;
                drv.mode_a_d_actives_cap = 0;
            }
            drv.mode_a_d_actives = (ActiveData *) nlr_active_stage_alloc_bytes(
                (size_t)n_dispatch * sizeof(ActiveData), "modea_active_data");
            if (drv.mode_a_d_actives != nullptr) {
                drv.mode_a_d_actives_cap = n_dispatch;
            }
        }
        ActiveData *d_actives = drv.mode_a_d_actives;
        AccumData  *d_accums  = drv.accum_uvm[sg];
        if (d_actives == NULL || d_accums == NULL) {
            gizmo_request_controlled_stop(7711,
                "nlr_iter_dispatch_subgroup_mode_a: per-active staging out of memory "
                "(modea_active_data is device-resident, modea_accum_data is host-visible) "
                "-- reduce the active set; note that adding ranks per node does NOT relieve "
                "device memory, since the ranks on a node share it",
                __FILE__, __LINE__, __FUNCTION__);
        } else {
            auto cs_ref = drv.cs;
            const typename Spec::DeviceContext dctx_local = drv.ctx;
            int    *active_set_arr = dispatch_slots;
            int    *csr_lookup     = drv.mode_a_csr_offset_lookup[sg];
            double *radii_arr      = drv.radii_uvm[sg];
            int     *d_active_arr  = drv.mode_a_cached_gnl[sg].d_active;
            int64_t *offsets       = drv.mode_a_cached_gnl[sg].offsets;
            int     *neighbors     = drv.mode_a_cached_gnl[sg].neighbors;

            const int call_slot_base = drv.call_slot_base[sg];
            /* Enqueue staging and pair kernel back-to-back on the default in-order stream;
             * the pair launch fences and checks device errors for both kernels together.
             * Catch Kokkos launch/query exceptions so the collective ghost hooks below run. */
            try {
                Kokkos::parallel_for("nlr_iter_stage_active", Kokkos::RangePolicy<>(0, n_dispatch), KOKKOS_LAMBDA(int k) {
                    int slot = active_set_arr[k];
                    int row  = csr_lookup[slot];
                    int i    = d_active_arr[row];
                    double h = radii_arr[slot];
                    d_actives[k] = Spec::load_active(dctx_local, call_slot_base + slot, i, h, cs_ref);
                });

                const double t_pair_kernel_start = my_second();
                const struct GxMotionTargetSet motion_targets = gx_motion_target_view();

                /* Same two assignments as the single-pass site; see the commentary
                 * there. The only difference is the extra indirection from the
                 * compacted active set to the build-time CSR row and direct slot accum write. */
                auto flat_kernel = KOKKOS_LAMBDA(int k) {
                    /* Captured outside the `if constexpr` below; see the single-pass site. */
                    const struct GxMotionTargetSet &targets = motion_targets;
                    int slot = active_set_arr[k];
                    int row  = csr_lookup[slot];
                    Spec::zero_accum(d_accums[slot]);
                    const ActiveData& a = d_actives[k];
                    ScatterData s{};
                    int64_t start = offsets[row], end = offsets[row + 1];
                    for (int64_t nn = start; nn < end; nn++) {
                        int j = neighbors[nn];
                        if constexpr (nlr_spec_writes_neighbour_motion_v<Spec> && !nlr_spec_marks_motion_targets_inline_v<Spec>) {gx_motion_target_mark(targets, j);}
                        IdentitySidecar id{};
                        NeighborData nb = Spec::load_neighbor(dctx_local, j, id, a);
                        Spec::pair_kernel(a, nb, d_accums[slot], s, cs_ref);
                    }
                };

                if constexpr (nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::TeamRowReduce) {
                    using TeamKernel = NlrModeATeamPairKernel<Spec, typename Spec::DeviceContext>;
                    TeamKernel fn{dctx_local, d_actives, d_accums, offsets, neighbors,
                                  active_set_arr, csr_lookup, 0, cs_ref, motion_targets};
                    const int team_width = nlr_mode_a_team_width<Spec>(fn);
                    if (team_width > 1) {
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
                        using PackedKernel = NlrModeAPackedTeamPairKernel<Spec, typename Spec::DeviceContext>;
                        PackedKernel pfn{dctx_local, d_actives, d_accums, offsets, neighbors,
                                         active_set_arr, csr_lookup, 0, n_dispatch, 1, cs_ref, motion_targets};
                        const int rpw = nlr_mode_a_packed_rows_per_wg<Spec, typename Spec::DeviceContext>(pfn, team_width);
                        if (rpw > 1) {
                            pfn.rows_per_wg = rpw;
                            const int league = (n_dispatch + rpw - 1) / rpw;
                            nlr_mode_a_packed_vec_launch(Spec::loop_name, league, rpw, team_width, pfn);
                        } else {
                            nlr_mode_a_team_launch(Spec::loop_name, n_dispatch, team_width, fn);
                        }
#else
                        nlr_mode_a_team_launch(Spec::loop_name, n_dispatch, team_width, fn);
#endif
                    } else {
                        gizmo_gpu_kernel_launch(Spec::loop_name, n_dispatch, flat_kernel);
                    }
                } else {
                    gizmo_gpu_kernel_launch(Spec::loop_name, n_dispatch, flat_kernel);
                }
                cpu_charge_child(CPU_PAIR_KERNEL, timediff(t_pair_kernel_start, my_second()));
            } catch(const std::exception &) {
                try { Kokkos::fence("nlr_iter_mode_a_launch_err"); }
                catch(const std::exception &e) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "nlr_iter_mode_a: launch recovery fence failed: %s", e.what());
                    gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
                }
                gizmo_request_controlled_stop(7711, "nlr_iter_mode_a: device staging or pair kernel launch failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
        }
    }

    /* ===== (5) Ghost writeback end + detector end (unconditional) ===== */
    nlr_dispatch_ghost_writeback_end<Spec>(sub, plan);
    nlr_dispatch_ghost_write_detector_end<Spec>(sub, plan);
}

template <typename Spec>
static void nlr_iter_dispatch_subgroup_mode_b_local(NlrIterDriver<Spec>& drv, int sg,
                                                    NlrModeBFixedIterCache *iter_cache = nullptr)
{
    using ActiveData  = typename Spec::ActiveData;
    using AccumData   = typename Spec::AccumData;

    const NlrSubgroup& sgr = drv.args.subgroups[sg];
    const int n_compacted  = drv.active_set_size[sg];
    if (n_compacted <= 0) return;
    if (iter_cache != nullptr) {
        iter_cache->init_once(sgr.num_active_local, nlr_spec_modeb_envelope_iter_cache_v<Spec>);
    }

    std::vector<int> active_particle_indices;
    std::vector<int> call_slots;
    std::vector<int> subgroup_slots;
    std::vector<double> radii_compacted;
    active_particle_indices.reserve(n_compacted);
    call_slots.reserve(n_compacted);
    subgroup_slots.reserve(n_compacted);
    radii_compacted.reserve(n_compacted);
    for (int k = 0; k < n_compacted; k++) {
        int slot = drv.active_set_uvm[sg][k];
        int i    = sgr.active_indices[slot];
        if constexpr (nlr_spec_has_is_active_for_iter_v<Spec>) {
            if (!Spec::is_active_for_iter(drv.args, i, drv.iter_index)) continue;
        }
        active_particle_indices.push_back(i);
        call_slots.push_back(drv.call_slot_base[sg] + slot);
        subgroup_slots.push_back(slot);
        radii_compacted.push_back(drv.radii_uvm[sg][slot]);
    }
    const int n_dispatch = (int)active_particle_indices.size();
    if (n_dispatch <= 0) return;

    neighbor_loop_args sub = drv.args;
    sub.active_list      = active_particle_indices.data();
    sub.active_call_slot = call_slots.data();
    sub.num_active       = n_dispatch;

    std::vector<ActiveData> actives_compacted(n_dispatch);
    build_self_actives_host_pre_drift<Spec>(sub, drv.ctx, radii_compacted.data(),
                                              drv.cs, actives_compacted.data());

    std::vector<AccumData> accums_compacted(n_dispatch);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_dispatch))
#endif
    for (int k = 0; k < n_dispatch; k++) {
        Spec::zero_accum(accums_compacted[k]);
    }

    const bool use_cache = (iter_cache != nullptr && iter_cache->num_slots > 0);
    const bool use_envelope = (use_cache && iter_cache->envelope_mode && nlr_spec_modeb_envelope_iter_cache_v<Spec>);
    std::vector<int> aa_miss_idx;
    std::vector<int> miss_to_aa;
    int n_miss = n_dispatch;
    if (use_cache) {
        aa_miss_idx.assign(n_dispatch, -1);
        miss_to_aa.reserve(n_dispatch);
        for (int k = 0; k < n_dispatch; k++) {
            double pos_q[3];
            if (iter_cache->check_pos) {
                const int i = active_particle_indices[k];
                pos_q[0] = (double)sub.P[i].Pos[0];
                pos_q[1] = (double)sub.P[i].Pos[1];
                pos_q[2] = (double)sub.P[i].Pos[2];
            }
            if (!iter_cache->is_hit(subgroup_slots[k], radii_compacted[k], iter_cache->check_pos ? pos_q : nullptr)) {
                aa_miss_idx[k] = (int)miss_to_aa.size();
                miss_to_aa.push_back(k);
            }
        }
        n_miss = (int)miss_to_aa.size();
    }

    std::vector<double> miss_walk_radii;
    if (n_miss > 0 && use_envelope) {
        miss_walk_radii.resize(n_miss);
        for (int mi = 0; mi < n_miss; mi++) {
            miss_walk_radii[mi] = nlr_mode_b_envelope_radius(radii_compacted[miss_to_aa[mi]], drv.iter_index);
        }
    }

    std::vector<std::vector<int>> cand_modeB;
    if (n_miss > 0) {
        if (use_cache && (n_miss < n_dispatch || use_envelope)) {
            std::vector<int> miss_idx(n_miss);
            std::vector<double> miss_rad(n_miss);
            for (int mi = 0; mi < n_miss; mi++) {
                const int k = miss_to_aa[mi];
                miss_idx[mi] = active_particle_indices[k];
                miss_rad[mi] = use_envelope ? miss_walk_radii[mi] : radii_compacted[k];
            }
            neighbor_loop_args miss_sub = sub;
            miss_sub.active_list = miss_idx.data();
            miss_sub.num_active  = n_miss;
            collect_candidates_pre_drift<Spec>(miss_sub, miss_rad.data(),
                                               (unsigned int)sgr.j_type_bitmask,
                                               DispatchPath::ModeB_HostWalker, cand_modeB);
        } else {
            collect_candidates_pre_drift<Spec>(sub, radii_compacted.data(),
                                               (unsigned int)sgr.j_type_bitmask,
                                               DispatchPath::ModeB_HostWalker, cand_modeB);
        }
        drift_and_filter_candidates<Spec>(cand_modeB, (unsigned int)sgr.j_type_bitmask, [&](int mi, double *pos, double &h_q) {
            const int k = use_cache ? miss_to_aa[mi] : mi;
            const int i = active_particle_indices[k];
            pos[0] = (double)sub.P[i].Pos[0]; pos[1] = (double)sub.P[i].Pos[1]; pos[2] = (double)sub.P[i].Pos[2];
            h_q = use_envelope ? miss_walk_radii[mi] : radii_compacted[k];
        });
        if (use_cache) {
            size_t add_cands = 0;
            size_t budget_rem = (iter_cache->used_bytes < NlrModeBFixedIterCache::kMaxBytes)
                ? (NlrModeBFixedIterCache::kMaxBytes - iter_cache->used_bytes) : 0;
            int n_store = 0;
            std::vector<uint8_t> store_flag(n_miss, 0);
            for (int mi = 0; mi < n_miss; mi++) {
                const int slot = subgroup_slots[miss_to_aa[mi]];
                if (slot < 0 || slot >= iter_cache->num_slots) continue;
                if (!use_envelope && iter_cache->slot_cached[(size_t)slot] != ModeBRowStorage::Missing) continue;
                const size_t need = cand_modeB[mi].size() * sizeof(int);
                if (need <= budget_rem) {
                    budget_rem -= need;
                    add_cands += cand_modeB[mi].size();
                    store_flag[mi] = 1;
                    n_store++;
                }
            }
            if (n_store > 0) {
                const size_t req_cands = iter_cache->cand_data.size() + add_cands;
                iter_cache->cand_data.reserve(req_cands);
                if (iter_cache->total_capacity_bytes() > NlrModeBFixedIterCache::kMaxBytes) {
                    std::vector<int>(iter_cache->cand_data).swap(iter_cache->cand_data);
                    iter_cache->used_bytes = iter_cache->total_capacity_bytes();
                    n_store = 0;
                }
            }
            if (n_store > 0) {
                for (int mi = 0; mi < n_miss; mi++) {
                    if (!store_flag[mi]) continue;
                    const int k = miss_to_aa[mi];
                    const int slot = subgroup_slots[k];
                    const auto& cv = cand_modeB[mi];
                    iter_cache->cand_off[(size_t)slot] = iter_cache->cand_data.size();
                    iter_cache->cand_cnt[(size_t)slot] = (int)cv.size();
                    iter_cache->cand_data.insert(iter_cache->cand_data.end(), cv.begin(), cv.end());
                    iter_cache->cached_radius[(size_t)slot] = use_envelope ? miss_walk_radii[mi] : radii_compacted[k];
                    if (iter_cache->check_pos) {
                        const int i = active_particle_indices[k];
                        iter_cache->cached_pos_x[(size_t)slot] = (double)sub.P[i].Pos[0];
                        iter_cache->cached_pos_y[(size_t)slot] = (double)sub.P[i].Pos[1];
                        iter_cache->cached_pos_z[(size_t)slot] = (double)sub.P[i].Pos[2];
                    }
                    if (iter_cache->slot_cached[(size_t)slot] == ModeBRowStorage::Missing) { ++iter_cache->n_cached_slots; }
                    iter_cache->slot_cached[(size_t)slot] = ModeBRowStorage::HostRows;
                    aa_miss_idx[k] = -1;
                }
                const size_t cap_bytes = iter_cache->total_capacity_bytes();
                const size_t log_bytes = iter_cache->fixed_cap_bytes + iter_cache->cand_data.size() * sizeof(int);
                iter_cache->used_bytes = (cap_bytes > log_bytes) ? cap_bytes : log_bytes;
            }
        }
    }

    evaluate_pairs_post_drift_with_getter<Spec>(
        drv.ctx, actives_compacted.data(), n_dispatch,
        [&](int k) -> std::pair<const int *, int> {
            if (use_cache && aa_miss_idx[k] < 0) {
                const int slot = subgroup_slots[k];
                const int cnt = iter_cache->cand_cnt[(size_t)slot];
                return {cnt > 0 ? &iter_cache->cand_data[iter_cache->cand_off[(size_t)slot]] : nullptr, cnt};
            }
            const int mi = use_cache ? aa_miss_idx[k] : k;
            const auto& v = cand_modeB[mi];
            return {v.data(), (int)v.size()};
        },
        accums_compacted.data(), drv.cs, EvalOMPPolicy::AllowProduction);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_dispatch))
#endif
    for (int k = 0; k < n_dispatch; k++) {
        int slot = subgroup_slots[k];
        drv.accum_uvm[sg][slot] = accums_compacted[k];
    }
}


/* ============================================================================
 * Default on_max_iter_exceeded — runner-supplied bad-stop on max iteration.
 * endrun(1155) is now a soft controlled-stop (post Stage-1 macro flip): the
 * run flags + proceeds with un-converged radii to the next phase-boundary
 * poll, then finalizes cleanly (no MPI_Abort). Matches legacy
 * hydro/density.cc:602 and gravity/ags_rkern.cc:414 stop policy.
 * Specs override via `static void on_max_iter_exceeded(const NlrIterDriver<Spec>&);`
 * only when port's legacy policy differs and Phil approved (rare).
 * ========================================================================== */
template <typename Spec>
static void nlr_default_on_max_iter_exceeded(const NlrIterDriver<Spec>& drv)
{
    if (ThisTask == 0) {
        fprintf(stderr,
            "[%s] FATAL: failed to converge in %d iterations (max_iters=%d). "
            "global_active_total=%lld remained.\n",
            Spec::loop_name, drv.iter_index, Spec::max_iters, drv.global_active_total);
        fflush(stderr);
    }
    endrun(1155);
}

/* ============================================================================
 * nlr_iter_dispatch_subgroup_mode_d<Spec>(drv, sg) — one iteration, one subgroup.
 *
 * Two shapes, chosen by whether this rank has peers.
 *
 * With peers, the queries travel: this rank's own go out, other ranks' come in,
 * and both halves are answered by walking the tree of whichever rank owns the
 * particles.  That runs through the same transport Mode B uses -- same wire,
 * same bounded rounds, same reply merge -- with the fused backend supplying the
 * answers instead of a host walk over a collected list.
 *
 * Alone, there is nothing to exchange, so the transport is skipped entirely and
 * the queries never leave: they are built in the kernel from resident particles
 * rather than up front on the host.
 *
 * There is no ghost pool and no neighbour list on either shape, and their
 * absence is the whole of the difference from Mode A: the same Spec, the same
 * pair kernel, the same accumulator, reached by walking rather than by
 * importing. Staging is reduced rather than gone -- the queries are built where
 * the particles live instead of on the host, but their indices and radii, and
 * the accumulators coming back, are still staged.
 *
 * WHERE DECLINING IS DECIDED.  Whether this rank can answer on the device is
 * settled COLLECTIVELY before dispatch, when the path is chosen, because the
 * three paths enter different collectives and a rank deciding alone would hang
 * rather than answer differently.  The one rank-local fallback left in this
 * function is for a device allocation that fails, and it is reachable only on
 * the single-rank shape, which issues nothing collective -- with peers the
 * function has already returned through the transport before that point.
 * ========================================================================== */
template <typename Spec>
static void nlr_iter_dispatch_subgroup_mode_d(NlrIterDriver<Spec>& drv, int sg)
{
    using AccumData = typename Spec::AccumData;

    const NlrSubgroup& sgr = drv.args.subgroups[sg];
    const int n_compacted  = drv.active_set_size[sg];

    /* ⛔ NO EARLY RETURN ON AN EMPTY LOCAL SET WHEN THERE ARE PEERS.  The peer
     * path below is collective: a rank with nothing of its own still has to
     * enter it, because its peers are waiting to send it queries and to receive
     * their replies.  The local-only path further down may return early, and
     * does, because it issues nothing collective at all. */

    /* The tree was described, and the rank made current, once for the whole
     * call before any discovery round -- not here.  Re-preparing per subgroup
     * per iteration would repeat a decision the path selection has already acted
     * on, and there is nothing to re-establish: nothing this path touches can go
     * stale within the call. */
    const GxDeviceTreeView &tree = drv.mode_d_tree;

    /* Compact the still-active slots, as every other per-iter dispatch does. */
    std::vector<int>    active_particle_indices(n_compacted);
    std::vector<int>    call_slots(n_compacted);
    std::vector<double> radii_compacted(n_compacted);
    for(int k = 0; k < n_compacted; k++) {
        const int slot = drv.active_set_uvm[sg][k];
        active_particle_indices[k] = sgr.active_indices[slot];
        call_slots[k]              = drv.call_slot_base[sg] + slot;
        radii_compacted[k]         = drv.radii_uvm[sg][slot];
    }
    neighbor_loop_args sub = drv.args;
    sub.active_list      = active_particle_indices.data();
    sub.active_call_slot = call_slots.data();
    sub.num_active       = n_compacted;

    /* With peers, the queries travel and the owners answer them: same wire, same
     * reply merge, same bounded rounds as the host walker uses -- only the way a
     * query becomes an accumulator differs, on both halves.  Entered on every
     * rank, including one with no actives of its own. */
    if(NTask > 1) {
        std::vector<AccumData> accums_compacted(n_compacted);
        mode_d_exchange<Spec>(*drv.mode_d_lease, sub, radii_compacted.data(), drv.cs, drv.ctx,
                              (unsigned int)sgr.j_type_bitmask,
                              (n_compacted > 0) ? accums_compacted.data() : nullptr);
        for(int k = 0; k < n_compacted; k++) {
            drv.accum_uvm[sg][drv.active_set_uvm[sg][k]] = accums_compacted[k];
        }
        return;
    }

    /* Single rank: nothing to exchange, so the queries never leave and are built
     * in the kernel from resident particles rather than up front on the host. */
    if(n_compacted <= 0) {return;}

    std::vector<AccumData> accums_compacted(n_compacted);
    const bool evaluated = nlr_mode_d_evaluate_single_rank<Spec>(
        drv.ctx, drv.cs, active_particle_indices.data(), call_slots.data(),
        radii_compacted.data(), n_compacted,
        /* The SUBGROUP's mask, as the peer branch and every other per-subgroup
         * dispatcher use.  A multi-subgroup Spec would otherwise see different
         * neighbours on one rank than on many. */
        (unsigned int)sgr.j_type_bitmask,
        tree, accums_compacted.data());
    if(!evaluated) {
        /* Out of device memory is a reason to answer differently, never a reason
         * to answer less, so the host walker takes this iteration.
         *
         * Reachable on the single-rank shape only -- the peer shape returned
         * above -- which is what keeps this legal: swapping backends mid-call is
         * invisible to peers, and with peers it would be a hang rather than a
         * different answer.  If this branch is ever given a path that has peers,
         * the decision has to move to the collective site where readiness is
         * already decided. */
        nlr_iter_dispatch_subgroup_mode_b_local<Spec>(drv, sg);
        return;
    }
    for(int k = 0; k < n_compacted; k++) {
        drv.accum_uvm[sg][drv.active_set_uvm[sg][k]] = accums_compacted[k];
    }
}

template <typename Spec>
static bool nlr_mode_d_evaluate_single_rank(const typename Spec::DeviceContext& ctx,
                                            const typename Spec::CallScalars& cs,
                                            const int *active_idx_host,
                                            const int *active_slot_host,
                                            const double *radii_host,
                                            int n,
                                            unsigned int supply_mask,
                                            const GxDeviceTreeView& tree,
                                            typename Spec::AccumData *accums_out)
{
    using AccumData = typename Spec::AccumData;
    if(n <= 0) {return true;}

    int       *idx_d     = (int *)    nlr_shared_alloc_bytes((size_t)n * sizeof(int),    "moded_idx");
    int       *slot_d    = (int *)    nlr_shared_alloc_bytes((size_t)n * sizeof(int),    "moded_slot");
    double    *rad_d     = (double *) nlr_shared_alloc_bytes((size_t)n * sizeof(double), "moded_radii");
    AccumData *acc_d     = (AccumData *) nlr_shared_alloc_bytes((size_t)n * sizeof(AccumData), "moded_accum");
    int       *anomaly_d = (int *)    nlr_shared_alloc_bytes(sizeof(int), "moded_anomaly");

    if(!idx_d || !slot_d || !rad_d || !acc_d || !anomaly_d) {
        if(idx_d)     {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(idx_d);}
        if(slot_d)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(slot_d);}
        if(rad_d)     {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(rad_d);}
        if(acc_d)     {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(acc_d);}
        if(anomaly_d) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(anomaly_d);}
        return false;
    }

    for(int k = 0; k < n; k++) {
        idx_d[k]  = active_idx_host[k];
        slot_d[k] = active_slot_host[k];
        rad_d[k]  = radii_host[k];
    }
    *anomaly_d = 0;

    nlr_mode_d_local_reduce<Spec>(ctx, cs, idx_d, slot_d, rad_d, n, supply_mask, tree, acc_d, anomaly_d);

    const int anomaly_seen = *anomaly_d;
    for(int k = 0; k < n; k++) {accums_out[k] = acc_d[k];}

    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(idx_d);
    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(slot_d);
    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(rad_d);
    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(acc_d);
    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(anomaly_d);

    /* The traversal reports the one state the host walk treats as fatal: an
     * index belonging to none of the three classes, which means the tree is
     * malformed.  The host stops the run there and so does this, rather than
     * keep an answer short by an unknown amount.  Requested after the buffers
     * are released, because the stop drains at the next phase boundary rather
     * than here. */
    if(anomaly_seen != 0) {
        if(ThisTask == 0) {
            fprintf(stderr,
                "[%s] FATAL: device walk: %s.\n", Spec::loop_name,
                nlr_walk_anomaly_text(anomaly_seen));
            fflush(stderr);
        }
        endrun(90001025);
    }
    return true;
}

/* ============================================================================
 * A multi-rank Mode D call of a loop that iterates on the device (nlr_mode_d_iterates_on_device_v) keeps each
 * active's iteration state in the call's device storage from its first iteration to its last: the radius, the
 * scratch, the latest result, and the lists of slots still iterating.  All of it is by call slot (the ordered
 * concatenation of the subgroups), and each subgroup's entries of a list start at the subgroup's first call slot, so a
 * subgroup's segment never moves as the lists shrink.  Per iteration each subgroup's exchange builds its queries from
 * its segment and leaves its results at the same offset; after_iter runs on the device for every listed slot, the
 * slots that iterate again are compacted, in order, within their segment of the other list, and the host reads only
 * how many there are in each subgroup -- the counts every rank reduces anyway.  The host's copy of the state (the
 * driver's per-active arrays) is brought up to date only when the call hands over to Mode B or finishes, where the host
 * reads it.  Each subgroup's live count is the driver's active_set_size[sg], kept current on both sides.
 * ========================================================================== */
template <typename Spec>
static void nlr_mode_d_iteration_begin(NlrIterDriver<Spec>& drv)
{
    ModeDCallLease &L = *drv.mode_d_lease;
    const int n = drv.args.num_active;
    L.iter_on = 1; L.iter_which = 0;
    if(n <= 0) {return;}
    const Kokkos::DefaultExecutionSpace &copy_space = gx_mode_d_copy_space();
    int any_copied = 0;
    for(int sg = 0; sg < drv.args.num_subgroups; sg++) {
        const int m = drv.active_set_size[sg], base = drv.call_slot_base[sg];
        if(m <= 0) {continue;}
        if(drv.args.device_active_list && drv.args.active_layout.generation == particle_arena::layout_stamp().generation) {
            using DeviceIds = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using ConstDeviceIds = Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            Kokkos::deep_copy(copy_space, DeviceIds(L.iter_slot_index + base, m),
                              ConstDeviceIds(drv.args.device_active_list + base, m));
        } else {
            mode_d_copy_async_to_device(copy_space, L.iter_slot_index + base, drv.args.subgroups[sg].active_indices, (size_t) m * sizeof(int));
        }
        if(drv.host_radii_seeded) {
            mode_d_copy_async_to_device(copy_space, L.iter_slot_radius + base, drv.radii_uvm[sg], (size_t) m * sizeof(double));
        }
        any_copied = 1;
    }
    /* Zero per-slot scratch and seed L.iter_live[0] in ascending particle-index (= Peano-Hilbert
     * spatial) order per subgroup so adjacent GPU lanes share tree paths and L1/L2 cache lines.
     * Pre-sorted subgroups take the zero-overhead fast path (no sort, no extra fence). Unsorted
     * large subgroups sort directly on device reusing L.iter_live[1] (unused at iteration begin)
     * as the unmanaged key scratch; small unsorted subgroups (or device-sort refusals) fall back
     * to host std::sort or identity order. */
    using IterScratch = typename Spec::IterScratch;
    IterScratch *scratch = (IterScratch *) L.iter_slot_scratch;
    int *live0 = L.iter_live[0];
    int *live1 = L.iter_live[1];
    auto subgroup_is_unsorted = [](const int *act_idx, int m) -> bool {
        if(m <= 1) {return false;}
        if(!act_idx) {return true;}
        for(int k = 1; k < m; k++) {
            if(act_idx[k] < act_idx[k - 1]) {return true;}
        }
        return false;
    };
    bool any_unsorted = false;
    for(int sg = 0; sg < drv.args.num_subgroups; sg++) {
        if(subgroup_is_unsorted(drv.args.subgroups[sg].active_indices, drv.active_set_size[sg])) {
            any_unsorted = true;
            break;
        }
    }
    if(!any_unsorted) {
        if(!drv.host_radii_seeded) {
            if(any_copied) {copy_space.fence("mode_d_iter_begin_inputs");}
            if constexpr (nlr_spec_has_search_radius_device_v<Spec>) {
                const int *slot_idx = L.iter_slot_index;
                double *slot_rad = L.iter_slot_radius;
                const typename Spec::DeviceContext dctx = drv.ctx;
                const typename Spec::CallScalars dcs = drv.cs;
                const bool all_sg_live = (drv.local_active_total == n);
                Kokkos::parallel_for("nlr_mode_d_iteration_begin", Kokkos::RangePolicy<>(0, n),
                                     KOKKOS_LAMBDA(int k) {
                    scratch[k] = IterScratch{};
                    live0[k] = k;
                    if(all_sg_live) {
                        const int pid = slot_idx[k];
                        slot_rad[k] = (pid >= 0 && pid < dctx.num_total) ? Spec::search_radius_device(dctx, k, pid, dcs) : 0.0;
                    } else {
                        slot_rad[k] = 0.0;
                    }
                });
                if(!all_sg_live) {
                    for(int sg = 0; sg < drv.args.num_subgroups; sg++) {
                        const int m = drv.active_set_size[sg], base = drv.call_slot_base[sg];
                        if(m <= 0) {continue;}
                        Kokkos::parallel_for("nlr_mode_d_seed_rad_sg", Kokkos::RangePolicy<>(0, m),
                                             KOKKOS_LAMBDA(int j) {
                            const int k = base + j;
                            const int pid = slot_idx[k];
                            slot_rad[k] = (pid >= 0 && pid < dctx.num_total) ? Spec::search_radius_device(dctx, k, pid, dcs) : 0.0;
                        });
                    }
                }
            }
            return;
        }
        Kokkos::parallel_for("nlr_mode_d_iteration_begin", Kokkos::RangePolicy<>(0, n),
                             KOKKOS_LAMBDA(int k) {scratch[k] = IterScratch{}; live0[k] = k;});
        if(any_copied) {copy_space.fence("mode_d_iter_begin_inputs");}
        return;
    }

    if(any_copied) {copy_space.fence("mode_d_iter_begin_inputs");}
    const Kokkos::DefaultExecutionSpace exec{};
    if(!drv.host_radii_seeded) {
        if constexpr (nlr_spec_has_search_radius_device_v<Spec>) {
            const int *slot_idx = L.iter_slot_index;
            double *slot_rad = L.iter_slot_radius;
            const typename Spec::DeviceContext dctx = drv.ctx;
            const typename Spec::CallScalars dcs = drv.cs;
            const bool all_sg_live = (drv.local_active_total == n);
            Kokkos::parallel_for("nlr_mode_d_iteration_begin", Kokkos::RangePolicy<>(exec, 0, n),
                                 KOKKOS_LAMBDA(int k) {
                scratch[k] = IterScratch{};
                live0[k] = k;
                if(all_sg_live) {
                    const int pid = slot_idx[k];
                    slot_rad[k] = (pid >= 0 && pid < dctx.num_total) ? Spec::search_radius_device(dctx, k, pid, dcs) : 0.0;
                } else {
                    slot_rad[k] = 0.0;
                }
            });
            if(!all_sg_live) {
                for(int sg = 0; sg < drv.args.num_subgroups; sg++) {
                    const int m = drv.active_set_size[sg], base = drv.call_slot_base[sg];
                    if(m <= 0) {continue;}
                    Kokkos::parallel_for("nlr_mode_d_seed_rad_sg", Kokkos::RangePolicy<>(exec, 0, m),
                                         KOKKOS_LAMBDA(int j) {
                        const int k = base + j;
                        const int pid = slot_idx[k];
                        slot_rad[k] = (pid >= 0 && pid < dctx.num_total) ? Spec::search_radius_device(dctx, k, pid, dcs) : 0.0;
                    });
                }
            }
        }
    } else {
        Kokkos::parallel_for("nlr_mode_d_iteration_begin", Kokkos::RangePolicy<>(exec, 0, n),
                             KOKKOS_LAMBDA(int k) {scratch[k] = IterScratch{}; live0[k] = k;});
    }
    const int dev_sort_min = nlr_mode_d_min_actives_per_rank();
    /* exec wrote live0[0..n) in the seed kernel above; fence exec before any copy_space
     * write into live0 to avoid a cross-stream race on HIP/CUDA. Every exec fence goes
     * through fence_exec_checked so an asynchronous device sort error cannot escape
     * uncaught on one rank. */
    int exec_dirty = 1;
    auto fence_exec_checked = [&](const char *label) {
        try {
            exec.fence(label);
            exec_dirty = 0;
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004,
                "nlr_mode_d_iteration_begin: device live-slot sort fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
    };
    std::vector<int> live_host_buf;
    for(int sg = 0; sg < drv.args.num_subgroups; sg++) {
        const int m = drv.active_set_size[sg], base = drv.call_slot_base[sg];
        const int *act_idx = drv.args.subgroups[sg].active_indices;
        if(!subgroup_is_unsorted(act_idx, m)) {continue;}
        int sorted_ok = 0;
        if((m >= dev_sort_min || !act_idx) && live1 != nullptr && L.iter_slot_index != nullptr) {
            try {
                const int *slot_idx_dev = L.iter_slot_index + base;
                int *key_scratch = live1 + base;
                Kokkos::parallel_for("mode_d_live_sort_key_copy", Kokkos::RangePolicy<>(exec, 0, m),
                                     KOKKOS_LAMBDA(int k) {key_scratch[k] = slot_idx_dev[k];});
                Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> key_sub(key_scratch, (size_t) m);
                Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> live_sub(live0 + base, (size_t) m);
                Kokkos::Experimental::sort_by_key(exec, key_sub, live_sub);
                exec_dirty = 1;
                sorted_ok = 1;
            } catch(...) {
                /* L.iter_live[0..1] remain live for the duration of the Mode D lease; fence
                 * before restoring live0 or falling back to host sort. */
                fence_exec_checked("mode_d_live_sort_recover");
                sorted_ok = 0;
            }
        }
        if(!sorted_ok) {
            if(!act_idx) {
                gizmo_request_controlled_stop(90009001, "native iteration live-slot sort failed",
                                              __FILE__, __LINE__, __FUNCTION__);
                return;
            }
            int host_ok = 0;
            try {
                live_host_buf.resize((size_t) m);
                for(int k = 0; k < m; k++) {live_host_buf[(size_t) k] = base + k;}
                std::sort(live_host_buf.begin(), live_host_buf.end(),
                          [act_idx, base](int a, int b) {return act_idx[a - base] < act_idx[b - base];});
                host_ok = 1;
            } catch(const std::bad_alloc &) {
                host_ok = 0;
            }
            if(host_ok) {
                if(exec_dirty) {fence_exec_checked("mode_d_live_seed_pre_host_copy");}
                try {
                    mode_d_copy_async_to_device(copy_space, live0 + base, live_host_buf.data(), (size_t) m * sizeof(int));
                    copy_space.fence();
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009005,
                        "nlr_mode_d_iteration_begin: host-sort copy/fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
            } else {
                Kokkos::parallel_for("nlr_mode_d_live_identity", Kokkos::RangePolicy<>(exec, 0, m),
                                     KOKKOS_LAMBDA(int k) {live0[base + k] = base + k;});
                exec_dirty = 1;
            }
        }
    }
    if(exec_dirty) {fence_exec_checked("mode_d_live_sort_done");}
}

/* The end of a call's device iteration: at its last iteration, or where its remainder goes on to Mode B.  Every slot's
 * state comes off the device once, in segments through two slabs of the call's pinned staging, each segment's copy
 * running while the host works through the one before.  A slot that is still iterating goes back into the driver's
 * arrays (radius, scratch, latest result), for Mode B to continue or for the final writeback at max_iters.  Every other
 * slot has its result now: a Spec whose writeback writes only that active's own rows has it handed straight to the
 * writeback (several host threads) and marked in slot_state (2), so the call's final writeback passes over it; any
 * other Spec's slots go back into the driver's arrays too, for the final writeback in active order. */
template <typename Spec>
static void nlr_mode_d_iteration_end(NlrIterDriver<Spec>& drv, std::vector<unsigned char>& slot_state,
                                     long long global_still_iterating, bool handoff = false)
{
    using AccumData   = typename Spec::AccumData;
    using IterScratch = typename Spec::IterScratch;
    constexpr bool early_writeback = nlr_spec_writeback_writes_only_own_particle_v<Spec>;
    ModeDCallLease &L = *drv.mode_d_lease;
    if(!L.iter_on) {return;}
    L.iter_on = 0;
    const int n_all = drv.args.num_active, n_sg = drv.args.num_subgroups;
    if(n_all <= 0) {return;}
    /* which slots are still iterating (the storage was reserved before admission) */
    if(slot_state.capacity() < (size_t) n_all) {
        gizmo_fatal_hard_exit_reviewed(90009004, "REVIEWED_HARD_MID_PROTOCOL: a Mode D call's per-slot state was not reserved at admission",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    const AccumData *dev_accum = (const AccumData *) L.iter_slot_accum;
    const double *dev_radius = L.iter_slot_radius;
    const IterScratch *dev_scratch = (const IterScratch *) L.iter_slot_scratch;

    /* Optional zero-round-trip device-direct iterative writeback: STRICTLY gated on
     * global_still_iterating == 0 (every rank fully converged, no Mode-B continuation follows,
     * so publishing finalized particle/cell fields directly into canonical HBM cannot mutate
     * j-side neighbor state seen by a peer's remaining iterations). Checked BEFORE materializing
     * deferred host buffers so converged Mode-D calls never allocate/touch host arrays. */
    if constexpr (nlr_spec_has_device_iterative_writeback_v<Spec>) {
        if(global_still_iterating == 0
           && gizmo_particle_storage_device_reads_in_place()
           && !gizmo_gpu_default_space_is_host()
           && Spec::device_iterative_writeback_enabled(drv.args, n_all))
        {
            NlrSplitPhase dev_wb_split(g_nlr_split.dev_wb_s, ThisTask == 0);
            const int dev_wb_rc = Spec::apply_active_writeback_iterative_device(
                drv.args, drv.ctx, L.iter_slot_index, dev_accum, dev_radius, dev_scratch,
                nullptr, n_all);
            if(dev_wb_rc > 0) {
                slot_state.assign((size_t) n_all, 2);
                return;
            }
            if(dev_wb_rc < 0) {
                /* Fatal finalize failure after device launch (controlled stop already requested):
                 * never mark slots as written and never fall back to host writeback. */
                L.stopped = 1;
                return;
            }
            /* dev_wb_rc == 0: declined cleanly before touching P[]/CellP[]; fall through to standard host path. */
        }
    }

    nlr_materialize_iter_active_rows(drv.args);
    NlrSplitPhase materialize_split(handoff ? g_nlr_split.handoff_s : g_nlr_split.host_wb_s, ThisTask == 0);
    if(drv.host_buffers_deferred && !drv.ensure_host_buffers(false)) {
        L.stopped = 1;
        return;
    }
    slot_state.assign((size_t) n_all, 0);
    for(int sg = 0; sg < n_sg; sg++) {
        if(!nlr_iter_allocate_host_state(drv, sg)) {
            nlr_iter_stop_no_host_state<Spec>(drv.args.subgroups[sg].num_active_local);
            drv.active_set_size[sg] = 0;
            L.stopped = 1;
            continue;
        }
        const int m = drv.active_set_size[sg], base = drv.call_slot_base[sg];
        if(m <= 0) {continue;}
        int *list = drv.active_set_uvm[sg];
        mode_d_copy_to_host(list, L.iter_live[L.iter_which] + base, (size_t) m * sizeof(int));
        for(int k = 0; k < m; k++) {slot_state[(size_t) list[k]] = 1; list[k] -= base;}   /* call slot -> the subgroup's slot */
        if(m > 1) {std::sort(list, list + m);}   /* restore original active-slot order for any Mode-B continuation */
    }
    /* a segment: its slots' results, then radii, then scratch, each part on a 64-byte boundary */
    auto up64 = [](size_t b) {return (b + 63) & ~(size_t) 63;};
    const size_t per_slot = sizeof(AccumData) + sizeof(double) + sizeof(IterScratch);
    int seg_slots = (int) ((gx_mode_d_staging_slab_bytes() - 3 * 64) / per_slot);
    if(seg_slots > n_all) {seg_slots = n_all;}
    const size_t off_radius = up64((size_t) seg_slots * sizeof(AccumData));
    const size_t off_scratch = off_radius + up64((size_t) seg_slots * sizeof(double));
    char *slab[2] = {gx_mode_d_staging_slab(GX_MODE_D_REPLIES_IN, 0), gx_mode_d_staging_slab(GX_MODE_D_REPLIES_IN, 1)};
    const Kokkos::DefaultExecutionSpace &copy_space = gx_mode_d_copy_space();

    bool host_wb_ready = true;
    if constexpr (early_writeback && nlr_spec_has_prepare_host_writeback_v<Spec>) {
        if(!Spec::prepare_host_writeback(drv.args, n_all)) {
            host_wb_ready = false;
            L.stopped = 1;
            if(global_still_iterating == 0) {return;}   /* no Mode-B collectives follow; drain stop cleanly */
        }
    }
    auto issue = [&](int seg) {
        const int s0 = seg * seg_slots, m = (n_all - s0 < seg_slots) ? n_all - s0 : seg_slots;
        char *b = slab[seg & 1];
        mode_d_copy_async_to_host(copy_space, b, dev_accum + s0, (size_t) m * sizeof(AccumData));
        mode_d_copy_async_to_host(copy_space, b + off_radius, dev_radius + s0, (size_t) m * sizeof(double));
        mode_d_copy_async_to_host(copy_space, b + off_scratch, dev_scratch + s0, (size_t) m * sizeof(IterScratch));
    };
    const int n_seg = (n_all + seg_slots - 1) / seg_slots;
    const int nthreads = gizmo_host_thread_count();
    issue(0);
    copy_space.fence("mode_d_iteration_end_segment");
    for(int seg = 0; seg < n_seg; seg++) {
        if(seg + 1 < n_seg) {issue(seg + 1);}   /* into the other slab, while this one is read */
        const int s0 = seg * seg_slots, m = (n_all - s0 < seg_slots) ? n_all - s0 : seg_slots;
        const char *b = slab[seg & 1];
        const AccumData *acc = (const AccumData *) b;
        const double *rad = (const double *) (b + off_radius);
        const IterScratch *scr = (const IterScratch *) (b + off_scratch);
        unsigned char *state = slot_state.data();
        /* the segment's slots, subgroup by subgroup: each one's part of it, with that subgroup's argument view, as its
           writeback is called everywhere else */
        for(int sg = 0; sg < n_sg; sg++) {
            const int base = drv.call_slot_base[sg];
            const int n_here = (drv.args.subgroups[sg].num_active_local > 0) ? drv.args.subgroups[sg].num_active_local : 0;
            const int lo = (s0 > base) ? s0 : base, hi = (s0 + m < base + n_here) ? s0 + m : base + n_here;
            if(lo >= hi || !drv.radii_uvm[sg]) {continue;}
            neighbor_loop_args sub = drv.args;
            sub.active_list = drv.args.subgroups[sg].active_indices; sub.num_active = n_here;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nthreads) if(gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, hi - lo))
#endif
            for(int slot = lo; slot < hi; slot++) {
                const int k = slot - s0, sl = slot - base;
                if(state[slot] == 1 || !early_writeback) {
                    drv.radii_uvm[sg][sl] = rad[k];
                    drv.scratch_uvm[sg][sl] = scr[k];
                    drv.accum_uvm[sg][sl] = acc[k];   /* read by Mode B, or by the final writeback */
                    continue;
                }
                if(!host_wb_ready) {continue;}
                if constexpr (nlr_spec_has_apply_active_writeback_iterative_v<Spec>) {
                    Spec::apply_active_writeback_iterative(sub, sl, sub.active_list[sl], acc[k], rad[k], scr[k]);
                } else {
                    Spec::apply_active_writeback(sub, sl, sub.active_list[sl], acc[k]);
                }
                state[slot] = 2;
            }
        }
        if(seg + 1 < n_seg) {copy_space.fence("mode_d_iteration_end_segment");}
    }
}

/* Packed gather record for the existing reply buffer and pinned slab. */
template <typename Spec>
struct NlrModeDTailResult {
    typename Spec::AccumData accum;
    double radius;
    typename Spec::IterScratch scratch;
};

/* Resident density keeps its original device slot array throughout the call.
 * Only the compact Mode B state crosses the host boundary. */
template <typename Spec>
struct NlrResidentTailRow {
    int slot;
    int id;
    NlrModeDTailResult<Spec> result;
};

template <typename Spec>
static bool nlr_resident_tail_transfer(ModeDCallLease &lease,
                                       std::vector<NlrResidentTailRow<Spec>> &rows, bool gather)
{
    using Row = NlrResidentTailRow<Spec>;
    const int count = (int) rows.size();
    if(!count) {return true;}
    try {
        Kokkos::View<Row *, GIZMO_KOKKOS_DEVICE_SPACE> buffer(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "nlr_resident_tail"), count);
        auto *accum = static_cast<typename Spec::AccumData *>(lease.iter_slot_accum);
        auto *scratch = static_cast<typename Spec::IterScratch *>(lease.iter_slot_scratch);
        auto *radii = lease.iter_slot_radius;
        if(gather) {
            const int *live = lease.iter_live[lease.iter_which], *ids = lease.iter_slot_index;
            Kokkos::parallel_for("nlr_resident_tail_gather", count, KOKKOS_LAMBDA(int k) {
                const int slot = live[k];
                buffer(k) = Row{slot, ids[slot], {accum[slot], radii[slot], scratch[slot]}};
            });
            /* The copy is ordered after the gather on the same queue and fences before returning,
               so the error check that follows it sees the completed gather. */
            const bool copied = gizmo_gpu_copy_from_device_staged(rows.data(), buffer.data(), count * sizeof(Row));
            return !gizmo_gpu_check_last_error("nlr_resident_tail_gather", count) && copied;
        }
        if(!gizmo_gpu_copy_to_device_staged(buffer.data(), rows.data(), count * sizeof(Row))) {return false;}
        Kokkos::parallel_for("nlr_resident_tail_scatter", count, KOKKOS_LAMBDA(int k) {
            const int slot = buffer(k).slot;
            accum[slot] = buffer(k).result.accum;
            radii[slot] = buffer(k).result.radius;
            scratch[slot] = buffer(k).result.scratch;
        });
        Kokkos::fence("nlr_resident_tail_scatter");
        return !gizmo_gpu_check_last_error("nlr_resident_tail_scatter", count);
    } catch(const std::exception &) {
        Kokkos::fence("nlr_resident_tail_transfer_error");
        return false;
    }
}

/* Deferred Mode-D -> Mode-B tail handoff: when most slots already converged on Mode D
 * and only a small tail (m < n_all) continues on Mode B, D2H-copy ONLY the m tail slots
 * into drv.{accum,radii,scratch}_uvm and keep L.iter_slot_* resident on device so that
 * once Mode B completes (zero peers reading j-side state), all Mode-D-converged slots
 * finalize directly into canonical HBM P[]/CellP[] on GPU with zero full-call D2H/H2D.
 * Returns true on success (L.iter_on cleared; caller keeps iter_slot_* via
 * release_exchange_keep_iter_slots()), false to fall back cleanly to nlr_mode_d_iteration_end. */
template <typename Spec>
static bool nlr_mode_d_handoff_tail_defer_device_wb(NlrIterDriver<Spec>& drv,
                                                    std::vector<unsigned char>& slot_state)
{
    if constexpr (!nlr_spec_has_device_iterative_writeback_v<Spec>) {
        (void)drv; (void)slot_state;
        return false;
    } else {
        using AccumData = typename Spec::AccumData;
        using IterScratch = typename Spec::IterScratch;
        using TailResult = NlrModeDTailResult<Spec>;
        ModeDCallLease &L = *drv.mode_d_lease;
        const int n_all = drv.args.num_active, n_sg = drv.args.num_subgroups;
        if(!L.iter_on || n_all <= 0 || n_sg != 1) {return false;}
        if(!L.iter_slot_index || !L.iter_slot_accum || !L.iter_slot_radius
           || !L.iter_slot_scratch || !L.iter_keep) {return false;}
        if(!gizmo_particle_storage_device_reads_in_place()
           || gizmo_gpu_default_space_is_host()
           || !Spec::device_iterative_writeback_enabled(drv.args, n_all)) {return false;}
        const int m = drv.active_set_size[0];
        if(m >= n_all || slot_state.capacity() < (size_t) n_all) {return false;}

        slot_state.assign((size_t) n_all, 0);
        if(m > 0) {
            /* The last exchange drained both streams. Borrow its already
             * bounded workspaces while the lease still owns them. */
            const size_t buffer_bytes = std::min((size_t) L.row_bytes[MODE_D_LEASE_GROUP_ROW + 1],
                                                 gx_mode_d_staging_slab_bytes());
            const int chunk = (int) std::min((size_t) m, buffer_bytes / sizeof(TailResult));
            if(chunk == 0 || !nlr_iter_allocate_host_state(drv, 0)) {return false;}
            int *list = drv.active_set_uvm[0];
            mode_d_copy_to_host(list, L.iter_live[L.iter_which], (size_t) m * sizeof(int));
            std::sort(list, list + m);
            if(list[0] < 0 || list[m - 1] >= n_all) {return false;}

            const auto &exec = gx_mode_d_copy_space();
            int *d_slots = L.active_index, *d_mask = L.iter_keep;
            TailResult *d_result = (TailResult *) L.group_replies[0];
            char *staging = gx_mode_d_staging_slab(GX_MODE_D_REPLIES_IN, 0);
            const AccumData *src_acc = (const AccumData *) L.iter_slot_accum;
            const double *src_rad = L.iter_slot_radius;
            const IterScratch *src_scr = (const IterScratch *) L.iter_slot_scratch;
            try {
                mode_d_copy_async_to_device(exec, d_slots, list, (size_t) m * sizeof(int));
                Kokkos::parallel_for("moded_tail_mask_clear", Kokkos::RangePolicy<>(exec, 0, n_all),
                    KOKKOS_LAMBDA(int slot) {d_mask[slot] = 0;});
                for(int first = 0; first < m;) {
                    const int count = std::min(chunk, m - first);
                    Kokkos::parallel_for("moded_tail_gather", Kokkos::RangePolicy<>(exec, 0, count),
                        KOKKOS_LAMBDA(int k) {
                            const int slot = d_slots[first + k];
                            d_result[k].accum = src_acc[slot];
                            d_result[k].radius = src_rad[slot];
                            d_result[k].scratch = src_scr[slot];
                            d_mask[slot] = 1;
                        });
                    mode_d_copy_async_to_host(exec, staging, d_result, (size_t) count * sizeof(TailResult));
                    exec.fence("moded_tail_gather_done");
                    if(gizmo_gpu_check_last_error("moded_tail_gather", count, 0)) {return false;}
                    for(int k = 0; k < count; k++) {
                        TailResult result;
                        memcpy(&result, staging + (size_t) k * sizeof(TailResult), sizeof(TailResult));
                        const int slot = list[first + k];
                        drv.accum_uvm[0][slot] = result.accum;
                        drv.radii_uvm[0][slot] = result.radius;
                        drv.scratch_uvm[0][slot] = result.scratch;
                        slot_state[(size_t) slot] = 1;
                    }
                    first += count;
                }
            } catch(const std::exception &) {
                try {exec.fence("moded_tail_gather_err");}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009005, "Mode D tail gather recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
                return false;
            }
        }
        L.iter_on = 0;
        return true;
    }
}

/* Complete deferred Mode-D device finalize AFTER the Mode-B tail finishes (zero peers reading
 * j-side state). Publishes all Mode-D-converged slots (slot_state[slot] == 0) directly into
 * canonical HBM P[]/CellP[] and marks slot_state[slot] = 2 so the standard post-loop writeback
 * writes ONLY the Mode-B tail slots. On pre-launch refusal (rc == 0), drains the Mode-D slots
 * into drv.*_uvm[0] so standard host finalize covers all n_all slots seamlessly. */
template <typename Spec>
static void nlr_mode_d_deferred_device_finalize(NlrIterDriver<Spec>& drv,
                                                ModeDCallLease& L,
                                                std::vector<unsigned char>& slot_state,
                                                bool any_tail)
{
    if constexpr (!nlr_spec_has_device_iterative_writeback_v<Spec>) {
        (void)drv; (void)L; (void)slot_state; (void)any_tail;
        return;
    } else {
        using AccumData   = typename Spec::AccumData;
        using IterScratch = typename Spec::IterScratch;
        const int n_all = drv.args.num_active;
        if(n_all <= 0 || drv.args.num_subgroups != 1) { return; }
        const AccumData   *dev_accum   = (const AccumData *)   L.iter_slot_accum;
        const double      *dev_radius  = L.iter_slot_radius;
        const IterScratch *dev_scratch = (const IterScratch *) L.iter_slot_scratch;
        NlrSplitPhase dev_wb_split(g_nlr_split.dev_wb_s, ThisTask == 0);
        const int dev_wb_rc = Spec::apply_active_writeback_iterative_device(
            drv.args, drv.ctx, L.iter_slot_index, dev_accum, dev_radius, dev_scratch,
            any_tail ? L.iter_keep : nullptr, n_all);
        if(dev_wb_rc > 0) {
            [[maybe_unused]] int device_finalized = 0;
            for(int slot = 0; slot < n_all; slot++) {
                if(slot_state[(size_t) slot] == 0) {
                    slot_state[(size_t) slot] = 2;
                    if constexpr (std::is_same_v<Spec, DensitySpec>) {++device_finalized;}
                }
            }
            if constexpr (std::is_same_v<Spec, DensitySpec>) {
                if(any_tail) {DensitySpec::note_masked_device_finalized(drv.args, device_finalized);}
            }
            return;
        }
        if(dev_wb_rc < 0) {
            L.stopped = 1;
            return;
        }
        dev_wb_split.finish();
        NlrSplitPhase host_wb_split(g_nlr_split.host_wb_s, ThisTask == 0);
        /* dev_wb_rc == 0 (clean pre-launch refusal, zero writes): drain Mode-D slots to drv.*_uvm[0]
         * so standard post-loop writeback finalizes all n_all slots on host. */
        if(!nlr_iter_allocate_host_state(drv, 0)) {
            nlr_iter_stop_no_host_state<Spec>(n_all);
            L.stopped = 1;
            return;
        }
        std::vector<AccumData>   h_acc;
        std::vector<double>      h_rad;
        std::vector<IterScratch> h_scr;
        try {
            h_acc.resize((size_t) n_all);
            h_rad.resize((size_t) n_all);
            h_scr.resize((size_t) n_all);
            const Kokkos::DefaultExecutionSpace exec;
            Kokkos::deep_copy(exec,
                Kokkos::View<AccumData*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_acc.data(), (size_t) n_all),
                Kokkos::View<const AccumData*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dev_accum, (size_t) n_all));
            Kokkos::deep_copy(exec,
                Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_rad.data(), (size_t) n_all),
                Kokkos::View<const double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dev_radius, (size_t) n_all));
            Kokkos::deep_copy(exec,
                Kokkos::View<IterScratch*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_scr.data(), (size_t) n_all),
                Kokkos::View<const IterScratch*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dev_scratch, (size_t) n_all));
            exec.fence("moded_deferred_fb_d2h");
            for(int slot = 0; slot < n_all; slot++) {
                if(slot_state[(size_t) slot] == 0) {
                    drv.accum_uvm[0][slot]   = h_acc[(size_t) slot];
                    drv.radii_uvm[0][slot]   = h_rad[(size_t) slot];
                    drv.scratch_uvm[0][slot] = h_scr[(size_t) slot];
                }
            }
        } catch(const std::exception &) {
            try { Kokkos::DefaultExecutionSpace().fence("moded_deferred_fb_err"); } catch(...) {}
            L.stopped = 1;
            gizmo_request_controlled_stop(90009006, "nlr_mode_d_deferred_device_finalize: fallback D2H OOM/error",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
    }
}

/* One subgroup's exchange of an iteration: its segment of the live list, queries and results staying on the device,
 * the results at the segment's offset. */
template <typename Spec>
static void nlr_iter_dispatch_subgroup_mode_d_on_device(NlrIterDriver<Spec>& drv, int sg)
{
    ModeDCallLease &L = *drv.mode_d_lease;
    const int base = drv.call_slot_base[sg], m = drv.active_set_size[sg];
    const ModeDDeviceQueries dq{L.iter_live[L.iter_which] + base, m, base, L.iter_slot_index, L.iter_slot_radius,
                                drv.args.num_subgroups == 1};
    neighbor_loop_args sub = drv.args;
    sub.active_list = nullptr; sub.active_call_slot = nullptr; sub.num_active = m;
    mode_d_exchange<Spec>(L, sub, nullptr, drv.cs, drv.ctx, (unsigned int) drv.args.subgroups[sg].j_type_bitmask, nullptr, &dq);
}

struct ModeDIterCompact {
    struct value_type {int next, stop;};
    const int *current;
    int *next;
    const unsigned int *status;
    int *count;
    int n;

    KOKKOS_INLINE_FUNCTION void init(value_type &v) const {v = {0, 0};}
    KOKKOS_INLINE_FUNCTION void join(value_type &a, const value_type &b) const {
        a.next += b.next;
        if(b.stop > a.stop) {a.stop = b.stop;}
    }
    KOKKOS_INLINE_FUNCTION void operator()(int k, value_type &v, bool final) const {
        const int keep = status[k] & 1u;
        const int stop = (int)(status[k] >> 1);
        if(final && keep) {next[v.next] = current[k];}
        join(v, {keep, stop});
        if(final && k == n - 1) {count[0] = v.stop; count[1] = v.next;}
    }
};

/* after_iter for every listed slot, then the slots that iterate again, in order, into their segment of the other list:
 * one launch of each per subgroup with live slots, and one read of the counts.  Returns the iteration's stop code (0:
 * none): the largest any slot raised, for the caller to agree on with every rank. */
template <typename Spec>
static int nlr_mode_d_after_iter_on_device(NlrIterDriver<Spec>& drv)
{
    using AccumData   = typename Spec::AccumData;
    using IterScratch = typename Spec::IterScratch;
    ModeDCallLease &L = *drv.mode_d_lease;
    const bool results_by_slot = L.iteration_only && !L.local_device_walk;
    const int n_sg = drv.args.num_subgroups, n_counts = 2 * n_sg;
    int any = 0, stop_code = 0;
    for(int sg = 0; sg < n_sg; sg++) {any |= (drv.active_set_size[sg] > 0);}
    if(any) {
        const int *cur_all = L.iter_live[L.iter_which];
        int *next_all = L.iter_live[1 - L.iter_which];
        auto *status_all = reinterpret_cast<unsigned int *>(L.iter_keep);
        int *count = L.iter_count;
        const int *merge_flags = L.iter_merge_pending ? L.flags : nullptr;
        const int *index = L.iter_slot_index;
        double *radius = L.iter_slot_radius;
        IterScratch *scratch = (IterScratch *) L.iter_slot_scratch;
        AccumData *slot_accum = (AccumData *) L.iter_slot_accum;
        const AccumData *accums_all = (const AccumData *) L.active_accums;
        struct particle_data *Pp = drv.args.P;
        struct gas_cell_data *Cp = drv.args.CellP;
        const typename Spec::CallScalars cs = drv.cs;
        const typename Spec::DeviceContext dctx = drv.ctx;
        const int iter = drv.iter_index, this_task = ThisTask;
        const Kokkos::DefaultExecutionSpace exec;
        for(int sg = 0; sg < n_sg; sg++) {
            const int n = drv.active_set_size[sg], base = drv.call_slot_base[sg];
            if(n <= 0) {continue;}
            const int *cur = cur_all + base;
            unsigned int *status = status_all + base;
            const AccumData *accums = results_by_slot ? nullptr : accums_all + base;
            gizmo_gpu_kernel_launch_async(exec, "nlr_mode_d_after_iter", n, KOKKOS_LAMBDA(int k) {
                /* The terminal merge and this guard run on the same queue.
                 * Preserve the live slots and skip the hook if the exchange failed. */
                if(merge_flags) {
                    const unsigned int code = merge_flags[MODE_D_FLAG_MERGE] ? 90001043u
                        : (merge_flags[MODE_D_FLAG_WALK] ? 90001044u : 0u);
                    if(code) {status[k] = (code << 1) | 1u; return;}
                }
                const int slot = cur[k];
                const AccumData acc = results_by_slot ? slot_accum[slot] : accums[k];
                if(!results_by_slot) {slot_accum[slot] = acc;}
                int code = 0;
                const NlrDeviceIterContext<Spec> c{Pp, Cp, sg, slot, index[slot], iter, radius[slot], cs, scratch[slot], dctx, this_task, code};
                const IterResult res = Spec::after_iter_device(c, acc);
                if(res.status == IterStatus::AdjustRadius) {radius[slot] = res.new_h_search;}
                else if(res.status != IterStatus::Converged && res.status != IterStatus::NeedsMore) {code = 81206;}   /* an unknown status is a Spec defect */
                const unsigned int keep = res.status == IterStatus::NeedsMore || res.status == IterStatus::AdjustRadius;
                status[k] = (static_cast<unsigned int>(code > 0 ? code : 0) << 1) | keep;
            }, __FILE__, __LINE__);
            Kokkos::parallel_scan("nlr_mode_d_compact", Kokkos::RangePolicy<>(exec, 0, n),
                                 ModeDIterCompact{cur, next_all + base, status, count + 2 * sg, n});
        }
        int *counts_host = L.host_round_metadata ? L.peer_counts : L.iter_counts_host.data();
        mode_d_copy_async_to_host(exec, counts_host, count, (size_t) n_counts * sizeof(int));
        bool waited = false;
        if(L.host_round_metadata) {
            /* Exchange progress has drained this event. Reuse it for the sole
             * continuation readback before the driver posts its count/stop vote;
             * fall back to a stream fence on event failure so every rank still reaches the vote. */
            GizmoGpuEvent &ready = gx_mode_d_batch_fill_event(0);
            if(ready.record(exec) == 0) {
                int st = GIZMO_GPU_EVENT_NOT_READY;
                while((st = ready.query()) == GIZMO_GPU_EVENT_NOT_READY) {}
                if(st == GIZMO_GPU_EVENT_COMPLETE) {
                    OTH_GPU_DEP();
                    waited = true;
                } else if(!stop_code) {
                    stop_code = 90009001;
                }
            }
        }
        if(!waited) {
            exec.fence("nlr_mode_d_after_iter_counts");
        }
        L.iter_merge_pending = false;
        for(int sg = 0; sg < n_sg; ++sg) {
            if(drv.active_set_size[sg] > 0) {
                stop_code = std::max(stop_code, counts_host[2 * sg]);
                drv.active_set_size[sg] = counts_host[2 * sg + 1];
            }
        }
        if(gizmo_gpu_check_last_error("nlr_device_after_iter", drv.local_active_total) && !stop_code) {stop_code = 90009001;}
    }
    L.iter_which = 1 - L.iter_which;
    drv.local_active_total = 0;
    for(int sg = 0; sg < n_sg; sg++) {drv.local_active_per_sg[sg] = drv.active_set_size[sg]; drv.local_active_total += drv.active_set_size[sg];}
    return stop_code;
}

/* Try one sparse Mode D tail without MPI. This is only used when Mode B is
 * disabled: the baseline would otherwise change evaluators at this boundary.
 * A rank evaluates the same batches as a globally export-free exchange,
 * including the usual packet selection and accumulator reduction. Commit
 * only when every rank has demonstrated that its whole tail is export-free.
 * Incoming queries would otherwise be able to change local batch arithmetic. */
template <typename Spec>
static bool nlr_mode_d_try_local_tail(NlrIterDriver<Spec>& drv)
{
    using ActiveData = typename Spec::ActiveData;
    using AccumData = typename Spec::AccumData;
    using IterScratch = typename Spec::IterScratch;
    using Envelope = NlrQueryEnvelope<ActiveData>;
    ModeDCallLease &L = *drv.mode_d_lease;
    const int saved_iter = drv.iter_index, saved_which = L.iter_which;
    const int n = drv.active_set_size[0];
    /* The full-drift certificate keeps the tree and particle inputs fixed
     * on replay. The first receive buffer is idle during the trial. Do not allocate
     * extra HBM, which could change a later packet admission decision. */
    const bool can_try = n > 0 && gizmo_full_drift_ti() == All.Ti_Current &&
        (size_t)n * sizeof(IterScratch) <= (size_t)L.batch_capacity[0] * sizeof(Envelope);
    IterScratch *saved_scratch = can_try ? (IterScratch *)L.group_queries[0] : nullptr;
    int completed = (n == 0);
    try {
        if(saved_scratch) {
            int *saved_slots = L.active_index;
            double *saved_radii = L.active_radius;
            int *original_slots = L.iter_live[saved_which];
            double *radii = L.iter_slot_radius;
            IterScratch *scratch = (IterScratch *)L.iter_slot_scratch;
            const int *index = L.iter_slot_index;
            gizmo_gpu_kernel_launch("nlr_mode_d_epoch_save", n, KOKKOS_LAMBDA(int k) {
                const int slot = original_slots[k];
                saved_slots[k] = slot;
                saved_radii[k] = radii[slot];
                saved_scratch[k] = scratch[slot];
            });
            const auto ctx = drv.ctx;
            const auto cs = drv.cs;
            const auto tree = L.tree;
            ModeDExportStep<MODE_D_EXPORT_COUNT> count;
            count.topo = {L.map, ThisTask};
            ActiveData *queries = (ActiveData *)L.query_snapshot;
            AccumData *accums = (AccumData *)L.active_accums;
            int *walk_error = L.flags + MODE_D_FLAG_WALK;
            const unsigned int mask = drv.args.subgroups[0].j_type_bitmask;
            const long long chunk = std::max<long long>(gizmo_gpu_lane_count(), L.plan.segment_records);
            for(drv.iter_index++; drv.iter_index < Spec::max_iters; drv.iter_index++) {
                const int m = drv.active_set_size[0];
                const int *slots = L.iter_live[L.iter_which];
                Kokkos::parallel_for("nlr_mode_d_epoch_clear", Kokkos::RangePolicy<>(0, 1),
                    KOKKOS_LAMBDA(int) {*walk_error = 0;});
                int remote = 0;
                Kokkos::parallel_reduce("nlr_mode_d_epoch_exports", Kokkos::RangePolicy<>(0, m),
                    KOKKOS_LAMBDA(int k, int &found) {
                        const int slot = slots[k];
                        const auto a = Spec::load_active(ctx, slot, index[slot], radii[slot], cs);
                        queries[k] = a;
                        ModeDExportFlatPolicy<MODE_D_EXPORT_COUNT> policy{&count, {}};
                        count.begin(k, (double)a.h_search, policy.s);
                        gx_device_tree_walk_from_root((double)a.pos[0], (double)a.pos[1], (double)a.pos[2],
                                                      (double)a.h_search, tree, policy, walk_error, 0u);
                        found = (found > 0 || policy.s.nodes > 0) ? 1 : 0;
                    }, Kokkos::Max<int>(remote));
                int anomaly = 0;
                mode_d_copy_to_host(&anomaly, walk_error, sizeof(anomaly));
                if(gizmo_gpu_check_last_error("nlr_mode_d_epoch_exports", m, -1) || remote || anomaly) {break;}
                /* Leave packet workspace admission to the regular exchange if
                 * this trial would have to grow it. */
                if(TREE_QUERY_PACKET_SIZE > 1 && (!g_mode_d_packets.failed_by_reason ||
                   g_mode_d_packets.member_capacity < std::min<long long>(chunk, m))) {break;}
                const auto &eval_space = gx_mode_d_eval_space();
                for(int first = 0; first < m;) {
                    const int size = (int)std::min<long long>(chunk, m - first);
                    NlrModeDBatch<Spec>::evaluate(ctx, cs, tree, mask, queries + first, size, accums + first,
                                                 nullptr, 0, nullptr, walk_error, &eval_space);
                    first += size;
                }
                eval_space.fence("nlr_mode_d_epoch_eval");
                if(gizmo_gpu_check_last_error("nlr_mode_d_epoch_eval", m, -1) ||
                   gizmo_controlled_stop_local_reason()) {break;}
                mode_d_copy_to_host(&anomaly, walk_error, sizeof(anomaly));
                if(anomaly || nlr_mode_d_after_iter_on_device<Spec>(drv)) {break;}
                if(drv.local_active_total == 0) {completed = 1; break;}
            }
        }
    } catch(const std::exception &e) {
        gizmo_request_controlled_stop(90001044, e.what(), __FILE__, __LINE__, __FUNCTION__);
    }
    const int mine[2] = {!completed, gizmo_controlled_stop_local_reason() != nullptr};
    int all[2];
    MPI_Allreduce(mine, all, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(all[1]) {L.stopped = 1; return true;}
    if(all[0]) {
        if(saved_scratch) {
            int *original_slots = L.iter_live[saved_which];
            const int *saved_slots = L.active_index;
            const double *saved_radii = L.active_radius;
            double *radii = L.iter_slot_radius;
            IterScratch *scratch = (IterScratch *)L.iter_slot_scratch;
            try {
                gizmo_gpu_kernel_launch("nlr_mode_d_epoch_restore", n, KOKKOS_LAMBDA(int k) {
                    const int slot = saved_slots[k];
                    original_slots[k] = slot;
                    radii[slot] = saved_radii[k];
                    scratch[slot] = saved_scratch[k];
                });
            } catch(const std::exception &e) {
                gizmo_request_controlled_stop(90001044, e.what(), __FILE__, __LINE__, __FUNCTION__);
            }
            /* These slots will all be evaluated again before their accumulators
             * are read. Slots converged before the attempt were never touched. */
            L.iter_which = saved_which;
            drv.active_set_size[0] = n;
            drv.local_active_total = drv.local_active_per_sg[0] = n;
        }
        const int restore_failed = gizmo_controlled_stop_local_reason() != nullptr;
        MPI_Allreduce(&restore_failed, &L.stopped, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(L.stopped) {return true;}
    }
    drv.iter_index = saved_iter;
    if(!all[0]) {drv.global_active_total = drv.global_active_per_sg[0] = 0;}
    return all[0] == 0;
}

/* ============================================================================
 * run_neighbor_loop_iterative<Spec> — body (step 2b).
 * ========================================================================== */
struct NlrModeBPendingSlot {
    int slot;
    int next_iter;
};

/* The ordered, drifted local row must cover the query. Require zero exports
 * for the entire cached envelope, preserving exchange batching and peer
 * cache admission order when packing accounts for unpruned export nodes. */
template <typename Spec>
static int nlr_mode_b_advance_local_slot(NlrIterDriver<Spec>& drv,
                                        const NlrModeBFixedIterCache& cache, int slot,
                                        const void *local_epoch_entries)
{
    constexpr int sg = 0;
    const int i = drv.args.subgroups[sg].active_indices[slot];
    const int call_slot = drv.call_slot_base[sg] + slot;
    double &radius = drv.radii_uvm[sg][slot];
    auto &accum = drv.accum_uvm[sg][slot];
    int iter = drv.iter_index + 1;
    if(slot >= cache.num_slots || cache.slot_cached[slot] != ModeBRowStorage::HostRows || cache.rec_cnt[slot] != 0 ||
       drv.args.P[i].Ti_current != All.Ti_Current) {return iter;}
    for(; iter < Spec::max_iters; iter++) {
        const auto a = Spec::load_active(drv.ctx, call_slot, i, radius, drv.cs);
        const double h = (double)a.h_search;
        const double pos[3] = {(double)a.pos[0], (double)a.pos[1], (double)a.pos[2]};
        if(!(h > 0.0) || !std::isfinite(h) || !cache.is_hit(slot, h, pos)) {break;}
        const int count = cache.cand_cnt[slot];
        const int *cands = count > 0 ? cache.cand_data.data() + cache.cand_off[slot] : nullptr;
        evaluate_pairs_post_drift_with_getter<Spec>(drv.ctx, &a, 1,
            [&](int) {return std::make_pair(cands, count);},
            &accum, drv.cs, EvalOMPPolicy::ForceSerialReference, nullptr, local_epoch_entries);
        const AfterIterContext<Spec> ctx{
            drv.args, sg, slot, call_slot, i, iter, radius, drv.cs, drv.scratch_uvm[sg][slot], drv.ctx
        };
        const IterResult result = Spec::after_iter(ctx, accum);
        switch(result.status) {
            case IterStatus::Converged: return -1;
            case IterStatus::NeedsMore: break;
            case IterStatus::AdjustRadius: radius = result.new_h_search; break;
            default: endrun(81206); return -1;
        }
    }
    return iter;   /* first iteration that needs the exchange, or exhaustion */
}

/* Device iteration for a one-way, independent-slot Spec with resident input.
 * Mode A retains an oversized CSR. A sparse single-rank call uses the device
 * walk without allocating discovery, halo or MPI exchange storage. */
template <typename Spec>
static void nlr_run_resident_local_or_csr(neighbor_loop_args_iterative &args, bool local_walk)
{
    static_assert(Spec::search_mode == NGB_SEARCH_ONEWAY && !Spec::uses_ghost_writeback);
    using ActiveData = typename Spec::ActiveData;
    using AccumData = typename Spec::AccumData;
    using IterScratch = typename Spec::IterScratch;
    const int n = args.num_active;
    const auto mask = args.subgroups[0].j_type_bitmask;
    const auto cs = Spec::populate_call_scalars(args);
    ModeDCallLease slots;
    slots.iteration_only = true;
    slots.local_device_walk = local_walk;
    slots.plan.iteration_actives = n;
    slots.plan.iteration_subgroups = 1;
    slots.plan.scratch_bytes = sizeof(IterScratch);
    NlrIterDriver<Spec> drv(args, cs, true, true);
    drv.mode_d_lease = &slots;
    drv.acquire_arena_and_init_ctx_mode_d();

    try {
        slots.iter_counts_host.resize(2);
        if(local_walk) {
            slots.epoch_held = (gx_device_fused_walk_prepare(&slots.tree, Spec::loop_name) == 0);
            if(!slots.epoch_held) {
                gizmo_request_controlled_stop(90009001, "resident local iterative tree is unavailable",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
        if(mode_d_take_rows(&slots, n, sizeof(ActiveData), sizeof(AccumData), 0, 0)) {
            gizmo_request_controlled_stop(7711, "resident Mode A iteration state allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        } else if(n) {
            const auto ctx = drv.ctx;
            const int *ids = args.device_active_list;
            int *index = slots.iter_slot_index, *live = slots.iter_live[0];
            double *radii = slots.iter_slot_radius;
            auto *scratch = static_cast<IterScratch *>(slots.iter_slot_scratch);
            Kokkos::parallel_for("nlr_mode_a_seed_slots", n, KOKKOS_LAMBDA(int k) {
                index[k] = ids[k];
                live[k] = k;
                radii[k] = Spec::search_radius_device(ctx, k, ids[k], cs);
                scratch[k] = IterScratch{};
            });
        }
    } catch(const std::exception &e) {
        gizmo_request_controlled_stop(7711, e.what(), __FILE__, __LINE__, __FUNCTION__);
    }
    gizmo_gpu_check_last_error("nlr_resident_iter_seed", n);
    gizmo_exit_bad_stop_if_requested("nlr:resident_iter_seed");

    auto &csr = drv.mode_a_cached_gnl[0];
    auto *actives = static_cast<ActiveData *>(slots.query_snapshot);
    auto *accums = static_cast<AccumData *>(slots.iter_slot_accum);
    const int *index = slots.iter_slot_index;
    const double *radii = slots.iter_slot_radius;
    int *lookup = slots.active_slot, *row_ids = slots.active_index;
    double *row_radii = slots.active_radius;
    bool rebuild = !local_walk;
    for(drv.iter_index = 0; drv.iter_index < Spec::max_iters; ++drv.iter_index) {
        const int m = drv.active_set_size[0];
        const int *live = slots.iter_live[slots.iter_which];
        if(rebuild) {
            gpu_ngb_list_free(&csr);
            try {
                if(m) {
                    Kokkos::parallel_for("nlr_mode_a_csr_rows", m, KOKKOS_LAMBDA(int k) {
                        const int slot = live[k];
                        row_ids[k] = index[slot];
                        const double pair_radius = static_cast<MyFloat>(radii[slot]);
                        row_radii[k] = DMAX(radii[slot], pair_radius) * Spec::mode_a_csr_buffer_factor;
                        lookup[slot] = k;
                    });
                }
            } catch(const std::exception &e) {
                gizmo_request_controlled_stop(7711, e.what(), __FILE__, __LINE__, __FUNCTION__);
            }

            if(NTask > 1) {
                /* Coverage discovery still uses the existing host MPI protocol.
                 * Stage only the one-way query positions and buffered radii.
                 * Active IDs, accumulators and CSR never leave the device. */
                const double t0 = my_second(), child0 = CPU_ChildCharged;
                std::vector<std::array<double, 3>> positions;
                std::vector<double> reaches;
                try {
                    positions.resize(m);
                    reaches.resize(m);
                    if(m && !gizmo_controlled_stop_local_reason()) {
                        auto pos = Kokkos::View<double*[3], Kokkos::LayoutRight, GIZMO_KOKKOS_DEVICE_SPACE>(
                            Kokkos::view_alloc(Kokkos::WithoutInitializing, "modea_coverage_positions"), m);
                        const auto *p = P;
                        Kokkos::parallel_for("nlr_mode_a_coverage_positions", m, KOKKOS_LAMBDA(int k) {
                            for(int d = 0; d < 3; ++d) {pos(k, d) = p[row_ids[k]].Pos[d];}
                        });
                        using HostPos = Kokkos::View<double*[3], Kokkos::LayoutRight, Kokkos::HostSpace,
                                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                        Kokkos::deep_copy(HostPos(positions[0].data(), m), pos);
                        mode_d_copy_to_host(reaches.data(), row_radii, size_t(m) * sizeof(double));
                        OTH_HOT_DEP_IF(true);
                    }
                } catch(const std::exception &e) {
                    gizmo_request_controlled_stop(7711, e.what(), __FILE__, __LINE__, __FUNCTION__);
                }
                gizmo_exit_bad_stop_if_requested("nlr:resident_mode_a_coverage");
                if constexpr (nlr_spec_has_cleanup_device_context_v<Spec>) {
                    Spec::cleanup_device_context(args, drv.ctx);
                }
                drv.ctx_initialized = false;
                gpu_particles_arena_mark_clean_after_scatter(Spec::loop_name);
                drv.arena_acquired = false;
                ghost_exchange_cleanup();
                const auto *qpos = reinterpret_cast<const double (*)[3]>(positions.data());
                const ghost_exchange_spec_t spec{0u, mask, Spec::search_mode, args.ghost_safety_factor,
                                                Spec::loop_name, m, qpos, reaches.data(), Spec::radius_policy, 1.0};
                ghost_exchange_run(&spec);
                drv.ghost_import_done = true;
                args.P = P;
                args.CellP = CellP;
                args.num_total = NumPart;
                drv.acquire_arena_and_init_ctx_mode_d();
                cpu_charge_child(CPU_GHOSTIMPORT, cpu_minus_children(timediff(t0, my_second()), child0));
            }
            try {
                if(m && !gizmo_controlled_stop_local_reason()) {
                    gpu_ngb_list_build_device_rows(drv.ctx.P, drv.ctx.num_total, row_ids, row_radii, m,
                                                   Spec::search_mode, mask, &csr,
                                                   nlr_resolve_sidx_cache(Spec::sidx_cache_kind, Spec::loop_name),
                                                   Spec::loop_name, Spec::radius_policy);
                    if(!csr.offsets) {
                        gizmo_request_controlled_stop(7711, "resident Mode A CSR is missing",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                }
            } catch(const std::exception &e) {
                gizmo_request_controlled_stop(7711, e.what(), __FILE__, __LINE__, __FUNCTION__);
            }
        }

        int stop = 0, exceeded = 0;
        if(m && !gizmo_controlled_stop_local_reason()) {
            try {
                if(local_walk) {
                    const auto ctx = drv.ctx;
                    int *anomaly = slots.iter_count;
                    /* m > 0: the query load clears the walk's anomaly word before the walk reads it. */
                    Kokkos::parallel_for("nlr_local_iter_queries", m, KOKKOS_LAMBDA(int k) {
                        if(k == 0) {*anomaly = 0;}
                        const int slot = live[k];
                        actives[k] = Spec::load_active(ctx, slot, index[slot], radii[slot], cs);
                    });
                    using Batch = NlrModeDBatch<Spec>;
                    Batch::evaluate(ctx, cs, slots.tree, mask, actives, m, static_cast<AccumData *>(slots.active_accums),
                                    nullptr, 0, nullptr, anomaly);
                    int walk_error = 0;
                    mode_d_copy_to_host(&walk_error, anomaly, sizeof(walk_error));
                    if(walk_error) {
                        gizmo_request_controlled_stop(90001025, nlr_walk_anomaly_text(walk_error),
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                } else {
                    const auto ctx = drv.ctx;
                    const auto *offsets = csr.offsets;
                    const auto *neighbors = csr.neighbors;
                    const double pair_start = my_second();
                    Kokkos::parallel_for("nlr_mode_a_resident_queries", m, KOKKOS_LAMBDA(int k) {
                        const int slot = live[k];
                        actives[k] = Spec::load_active(ctx, slot, index[slot], radii[slot], cs);
                    });
                    auto flat = KOKKOS_LAMBDA(int k) {
                        const int slot = live[k], row = lookup[slot];
                        Spec::zero_accum(accums[slot]);
                        typename Spec::ScatterData scatter{};
                        IdentitySidecar id{};
                        const auto &a = actives[k];
                        for(int64_t j = offsets[row]; j < offsets[row + 1]; ++j) {
                            const auto nb = Spec::load_neighbor(ctx, neighbors[j], id, a);
                            Spec::pair_kernel(a, nb, accums[slot], scatter, cs);
                        }
                    };
                    if constexpr (nlr_mode_a_pair_policy<Spec>() == ModeAPairAssignment::TeamRowReduce) {
                        using Team = NlrModeATeamPairKernel<Spec, typename Spec::DeviceContext>;
                        Team fn{ctx, actives, accums, offsets, neighbors, live, lookup, 0, cs, {}};
                        const int width = nlr_mode_a_team_width<Spec>(fn);
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
                        using Packed = NlrModeAPackedTeamPairKernel<Spec, typename Spec::DeviceContext>;
                        Packed packed{ctx, actives, accums, offsets, neighbors, live, lookup, 0, m, 1, cs, {}};
                        const int batch = width > 1 ? nlr_mode_a_packed_rows_per_wg<Spec, typename Spec::DeviceContext>(packed, width) : 1;
                        if(batch > 1) {
                            packed.rows_per_wg = batch;
                            nlr_mode_a_packed_vec_launch(Spec::loop_name, (m + batch - 1) / batch, batch, width, packed);
                        } else
#endif
                        if(width > 1) {nlr_mode_a_team_launch(Spec::loop_name, m, width, fn);}
                        else {gizmo_gpu_kernel_launch(Spec::loop_name, m, flat);}
                    } else {
                        gizmo_gpu_kernel_launch(Spec::loop_name, m, flat);
                    }
                    cpu_charge_child(CPU_PAIR_KERNEL, timediff(pair_start, my_second()));
                }
                if(!gizmo_controlled_stop_local_reason()) {
                    stop = nlr_mode_d_after_iter_on_device<Spec>(drv);
                    if(!local_walk && drv.active_set_size[0]) {
                        const int *next = slots.iter_live[slots.iter_which];
                        Kokkos::parallel_reduce("nlr_mode_a_resident_coverage", drv.active_set_size[0],
                            KOKKOS_LAMBDA(int k, int &outside) {
                                const int slot = next[k];
                                const double pair_radius = static_cast<MyFloat>(radii[slot]);
                                outside |= (DMAX(radii[slot], pair_radius) > row_radii[lookup[slot]]);
                            }, Kokkos::BOr<int>(exceeded));
                        gizmo_gpu_check_last_error("nlr_mode_a_resident_coverage", m);
                    }
                }
            } catch(const std::exception &e) {
                gizmo_request_controlled_stop(7711, e.what(), __FILE__, __LINE__, __FUNCTION__);
            }
        }
        const long long vote[3] = {drv.active_set_size[0], exceeded,
                                   stop ? stop : (gizmo_controlled_stop_local_reason() ? 1 : 0)};
        long long result[3] = {vote[0], vote[1], vote[2]};
        if(NTask > 1) {MPI_Allreduce(vote, result, 1, nlr_count_triple_type(), nlr_count_triple_op(), MPI_COMM_WORLD);}
        if(result[2]) {
            if(result[2] > 1) {endrun((int)result[2]);}
            gizmo_exit_bad_stop_if_requested("nlr:resident_iteration");
            return;
        }
        if(!result[0]) {
            int rc = 1;
            if(n) {
                rc = Spec::apply_active_writeback_iterative_device(args, drv.ctx, index, accums, radii,
                    static_cast<const IterScratch *>(slots.iter_slot_scratch), nullptr, n);
                if(rc == 0) {
                    gizmo_request_controlled_stop(7711, "resident Mode A finalize could not start",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
            }
            if(args.completed_out) {*args.completed_out = (rc > 0);}
            return;
        }
        rebuild = (result[1] != 0);
    }
    endrun(1155);
}

template <typename Spec>
void run_neighbor_loop_iterative(const neighbor_loop_args_iterative& args_in)
{
    /* Everything a Mode D call holds, released on every way out, exactly as in the
     * non-iterative runner.  Declared first so it outlives the driver, which walks the tree
     * the lease prepared.  Without the release the touched-set recorder stays held after the
     * first iterative call and every later fused call is refused, which silently pins the
     * whole run to the fallback path. */
    ModeDCallLease mode_d_lease;
    /* Per slot of a device-iterated call, at the end of its device iteration: 1 still iterating, 2 written back.  Reserved
     * before Mode D's admission vote, so nothing allocates after it. */
    std::vector<unsigned char> device_written;

    /* The one live argument view for this call.  A ghost import can raise the particle
     * capacity and move P[]/CellP[], so the cached base pointers are refreshed in this
     * object as they change; the driver holds a reference to it, so the runner and every
     * hook read the same, current values.  The caller's own copy is left untouched. */
    neighbor_loop_args_iterative args = args_in;

    /* ===== Compile-time spec consistency ===== */
    static_assert(std::is_same_v<typename Spec::IterControl, Iterative>,
                  "run_neighbor_loop_iterative requires Spec::IterControl = Iterative. "
                  "NotIterative Specs must call run_neighbor_loop instead.");
    static_assert(nlr_spec_has_after_iter_v<Spec>,
                  "Iterative Spec is missing `static IterResult after_iter(const AfterIterContext<Spec>&, const AccumData&);`. "
                  "Required when IterControl = Iterative.");
    static_assert(std::is_trivially_copyable_v<typename Spec::IterScratch>,
                  "Spec::IterScratch must be std::is_trivially_copyable_v. "
                  "Use `using IterScratch = NoIterScratch;` for the empty form.");
    static_assert(Spec::max_iters >= 1,
                  "Spec::max_iters must be >= 1.");
    static_assert(Spec::mode_a_csr_buffer_factor >= 1.0,
                  "Spec::mode_a_csr_buffer_factor must be >= 1.0. It oversizes the CSR so an "
                  "iteration that ENLARGES the search radius can reuse the list instead of "
                  "rebuilding it (legacy DENSITY_H_BUFFER_FACTOR = 1.3). A Spec whose radius is "
                  "fixed for the whole call -- no AdjustRadius -- declares 1.0: a larger value "
                  "there is not a buffer, it is a wider import nothing will ever read.");
    /* TRAP-5 carry-forward: same trivially-copyable
     * checks as run_neighbor_loop. Don't let iterative Specs bypass TRAP 5. */
    static_assert(std::is_trivially_copyable_v<typename Spec::CallScalars>,
                  "Spec::CallScalars must be trivially copyable (lambda-captured by value).");
    static_assert(std::is_trivially_copyable_v<typename Spec::ActiveData>,
                  "Spec::ActiveData must be trivially copyable (UVM-staged).");
    static_assert(std::is_trivially_copyable_v<typename Spec::NeighborData>,
                  "Spec::NeighborData must be trivially copyable (built per-pair on device).");
    static_assert(std::is_trivially_copyable_v<typename Spec::AccumData>,
                  "Spec::AccumData must be trivially copyable (UVM-staged).");

    /* ===== Runtime checks BEFORE any state touch ===== */
    if (args.num_subgroups < 1) {
        if (ThisTask == 0) {
            fprintf(stderr,
                "[run_neighbor_loop_iterative<%s>] FATAL: num_subgroups=%d < 1. "
                "Caller must short-circuit when global active total is 0.\n",
                Spec::loop_name, args.num_subgroups);
            fflush(stderr);
        }
        endrun(81200);
        return;   /* before any state touch; symmetric caller-contract failure -> graceful return, drains at next poll */
    }
    if (args.num_subgroups > 1 && !nlr_supports_subgroups<Spec>::value) {
        if (ThisTask == 0) {
            fprintf(stderr,
                "[run_neighbor_loop_iterative<%s>] FATAL: num_subgroups=%d > 1 "
                "but Spec did not declare `using SupportsSubgroups = std::true_type;` (TRAP 9).\n",
                Spec::loop_name, args.num_subgroups);
            fflush(stderr);
        }
        endrun(81201);
        return;   /* before any state touch; symmetric caller-contract failure -> graceful return, drains at next poll */
    }
    /* Caller-built lists (NlrSubgroup::external_csr): every subgroup or none,
     * a single-pass loop only, and Mode A by the caller's own override -- the
     * lists index the caller's ghost pool, so no other path can use them. */
    {
        int with_list = 0;
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            if (args.subgroups[sg].external_csr != nullptr) with_list++;
        }
        const char *why = nullptr;
        if (with_list == 0)                                  {}
        else if (with_list != args.num_subgroups)            {why = "only some subgroups carry a caller-built list";}
        else if (Spec::max_iters != 1)                       {why = "an iterating loop cannot use a list built once";}
        else if (args.dispatch_override != NlrForceMode::A)  {why = "caller-built lists need dispatch_override = A";}
        if (why != nullptr) {
            fprintf(stderr, "[run_neighbor_loop_iterative<%s> rank=%d] caller-built list contract violation: %s\n",
                    Spec::loop_name, ThisTask, why);
            fflush(stderr);
            endrun(7310);
            return;   /* before any state touch; symmetric caller-contract failure -> graceful return, drains at next poll */
        }
    }
    /* Multi-subgroup walker:
     *   - sg.j_type_bitmask threaded through Mode B local + remote collectors
     *     and Mode A NGL build per-subgroup.
     *   - Mode A multi-subgroup ghost import uses union semantics (mask
     *     OR + concatenation of actives/radii across subgroups). Documented
     *     as deliberate over-import for cross-bm cases.
     *   - Per-subgroup global activity tracking via global_active_per_sg[].
     *   - Pre-dispatch invalidation sweep rebuilds CSR caches once per iter
     *     when any subgroup invalidated.
     *   - The caller must fill subgroups[] from the global_bm_presence union
     *     with identical ordering on every rank, and must place each particle
     *     in at most one subgroup.
     * Per-Spec opt-in still REQUIRED via `using SupportsSubgroups = std::true_type;`
     * (runtime abort 81201 above catches missing trait). */


    /* ===== Path selection at iter 0 =====
     * Integrates with the canonical override / threshold dispatch
     * (mirrors the selection in run_neighbor_loop). Path is held across the
     * iterations of one call, with one exception: a Mode D call whose
     * remaining actives fall below Mode D's floor finishes on Mode B (end of
     * the iteration loop).
     *
     * num_active for threshold uses the UNION across all subgroups (base
     * args.num_active per the doc convention). This selection is single-subgroup-only;
     * multi-subgroup walker mask-threading is handled separately. */
    /* Dispatch priority: args.dispatch_override > adaptive threshold
     * (mirrors the non-iterative site). Iterative Specs (density, ags_density,
     * mechfb, etc.) generally won't set dispatch_override since the
     * corridor mode flows through cellcorrections/gradients/hydro_force; preserved
     * here for completeness and future use. */
    const NlrForceMode force_mode = args.dispatch_override;
    const double admit_t0 = (ThisTask == 0 && force_mode != NlrForceMode::A
                            && force_mode != NlrForceMode::B && nlr_spec_mode_d_eligible_v<Spec>) ? MPI_Wtime() : 0.0;
    bool tried_mode_d_admit = false;
    const bool resident_rows = args.active_host_storage != nullptr;
    constexpr bool resident_csr_supported =
        nlr_spec_has_device_iterative_writeback_v<Spec> && nlr_mode_d_iterates_on_device_v<Spec>
        && nlr_spec_mode_d_eligible_v<Spec> && nlr_spec_has_search_radius_device_v<Spec>
        && Spec::search_mode == NGB_SEARCH_ONEWAY && !Spec::uses_ghost_writeback
        && !nlr_spec_actives_partition_by_subgroup_v<Spec>
        && !nlr_spec_has_after_iter_global_v<Spec> && !nlr_spec_has_on_max_iter_exceeded_v<Spec>;
    const bool resident_csr = resident_csr_supported && resident_rows && args.num_subgroups == 1
        && !args.subgroups[0].external_csr;
    DispatchPath path;
    /* Global active-particle sum across all ranks (from the dispatch Allreduce),
     * 64-bit since it can exceed 2^31; -1 = not computed (force-A cheap path).
     * Used for the globally-zero-active no-op below. */
    long long global_active_sum = -1;
    int agreed_d_rank_bound = 0;   /* set on adaptive dispatch and kept across iterations */
    int initial_max_act = 0;       /* communicator-wide iter-0 busiest rank active count */
    bool all_ranks_dev_in_place = false;
    if (force_mode == NlrForceMode::A) {
        path = DispatchPath::ModeA_GPU_NGL;
    } else if (force_mode == NlrForceMode::B) {
        if (!args.global_active_known_nonempty) {
            const long long local_act_64 = args.num_active;
            MPI_Allreduce(&local_act_64, &global_active_sum, 1,
                          MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        }
        path = DispatchPath::ModeB_HostWalker;
    } else {
        long long active_counts[4] = {};
        const double vote_t0 = admit_t0 > 0.0 ? MPI_Wtime() : 0.0;
        nlr_entry_counts(args.num_active, active_counts);
        const double vote_s = vote_t0 > 0.0 ? MPI_Wtime() - vote_t0 : 0.0;
        global_active_sum = active_counts[0];
        initial_max_act = (int)active_counts[1];
        agreed_d_rank_bound = (int)active_counts[2];
        all_ranks_dev_in_place = active_counts[3] == 0;
        const NlrMode mode = nlr_select_mode<Spec>(global_active_sum, initial_max_act, agreed_d_rank_bound);
        path = (mode == NlrMode::B) ? DispatchPath::ModeB_HostWalker : DispatchPath::ModeA_GPU_NGL;
        /* Answered where its neighbours live, never on ghost copies (stated at
         * the single-pass entry, nlr_spec_needs_live_neighbours). */
        if constexpr (nlr_spec_needs_live_neighbours_v<Spec>) {
            path = DispatchPath::ModeB_HostWalker;
        }
        /* Mode D takes the calls nlr_select_mode gives it, for a loop it can
         * serve and every rank can actually answer on the device.  It
         * serves every one-way search whose pair kernel may run concurrently:
         * the neighbours are always the evaluating rank's own particles, so a
         * kernel's neighbour-side writes are local atomics, exactly as they are
         * on the host walker's remote protocol, which this is the device form of.
         *
         * The verdict has to be UNANIMOUS, not merely identical-looking.  Two of
         * the terms are compile-time Spec traits and one is a path already chosen
         * from a collective, so those cannot differ -- but whether a rank's tree
         * can be described to the device is a local fact that genuinely can
         * differ between ranks, and the three paths enter different collectives.
         * A rank deciding alone would not answer differently, it would hang.
         *
         * The preparation runs HERE, once, before any discovery round, and what
         * it establishes holds for every iteration of the call: no particles are
         * imported on this path and the writeback runs after the last iteration,
         * so nothing it certifies can go stale in between.
         *
         * With the peer half in place this now runs at any task count, and the
         * reduction above stops being a formality: a rank that cannot describe
         * its tree to the device pulls the WHOLE call off Mode D, because the
         * alternative is one rank walking while its peers wait for queries that
         * never arrive. */
        /* nlr_select_mode never asks for Mode D on a call with no actives
         * anywhere, and that is not a shortcut: preparing mirrors and sweeps the
         * whole tree, and such a call has no work to justify that -- it is
         * O(Nnodes) on the way to the globally-zero-active no-op below. */
        if(mode == NlrMode::D && resident_csr && NTask == 1) {
            path = DispatchPath::ModeD_DeviceFused;
        } else if(mode == NlrMode::D) {
            tried_mode_d_admit = nlr_spec_mode_d_eligible_v<Spec>;
            if(tried_mode_d_admit && ThisTask == 0) {g_nlr_split.admit_vote_s += vote_s;}
            /* The lease's prepared tree is handed to the driver so every iteration walks the
             * tree the decision was made on.  A refused call holds nothing of Mode D; where it
             * goes is mode_d_admit's verdict. */
            int host_ok = 1;
            if constexpr (nlr_mode_d_iterates_on_device_v<Spec>) {
                NlrSplitPhase lease_split(g_nlr_split.admit_lease_s, ThisTask == 0 && tried_mode_d_admit);
                if(!resident_rows || NTask == 1) {
                    try {device_written.reserve((size_t) (args.num_active > 0 ? args.num_active : 0));}
                    catch(const std::bad_alloc &) {host_ok = 0;}
                }
            }
            const ModeDAdmission verdict = mode_d_admit_for<Spec>(&mode_d_lease, args.num_active, args.num_subgroups, host_ok);
            if(verdict == ModeDAdmission::Admitted) {path = DispatchPath::ModeD_DeviceFused;}
            else {
                if(resident_rows && NTask > 1) {
                    gizmo_request_controlled_stop(90009001, "native iterative device walk admission failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                    gizmo_exit_bad_stop_if_requested("nlr:resident_iter_admission");
                    return;
                }
                std::vector<unsigned char>().swap(device_written);   /* a refused call holds nothing of Mode D */
                if(verdict == ModeDAdmission::StorageRefused && nlr_mode_b_switched_on<Spec>()) {path = DispatchPath::ModeB_HostWalker;}
            }
        }
    }

    /* Globally-zero-active call: do NO neighbor work. global_active_sum comes
     * from the dispatch Allreduce, so it is identical on every rank -> this
     * return is collective-symmetric (all ranks return together, skipping the
     * ghost import / writeback / cleanup as a matched set). This is NOT the
     * banned local num_active==0 early return: the condition is GLOBAL. Without
     * it, a zero-active call falls to Mode A (sum_act>0 gate fails) and fires a
     * spurious request-driven ghost import with nothing to compute. Not fired on
     * the force-A path (global_active_sum stays -1 there). The normal
     * PHASE0/dispatch summary is intentionally skipped for such calls; a distinct
     * rank-0 marker (diag-gated) keeps them observable. */
    if (global_active_sum == 0) {
        return;
    }
    struct NlrIterAdaptiveTimerGuard {
        double t0;
        int on_device;
        ~NlrIterAdaptiveTimerGuard() { gizmo_particle_storage_note_consumer_time(on_device, timediff(t0, my_second())); }
    };
    const int nlr_iter_on_device = (path == DispatchPath::ModeA_GPU_NGL ||
                                    path == DispatchPath::ModeD_DeviceFused) ? 1 : 0;
    NlrIterAdaptiveTimerGuard adaptive_timer_guard{my_second(), nlr_iter_on_device};


    if constexpr (resident_csr_supported) {
        if(resident_csr && (path == DispatchPath::ModeA_GPU_NGL ||
                           (NTask == 1 && force_mode != NlrForceMode::B))) {
            nlr_run_resident_local_or_csr<Spec>(args, path != DispatchPath::ModeA_GPU_NGL);
            return;
        }
    }

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    ModeBNativeRowsLease<Spec> native_rows_lease(NTask > 1 && path != DispatchPath::ModeA_GPU_NGL,
                                                (size_t)args.num_subgroups * 2u);
#endif

    NlrSplitPhase admit_split(g_nlr_split.admit_s, ThisTask == 0 && tried_mode_d_admit, admit_t0);
    const bool measure_mode_d = (ThisTask == 0 && path == DispatchPath::ModeD_DeviceFused);
    const bool measure_admit = (ThisTask == 0 && tried_mode_d_admit);
    NlrSplitPhase driver_setup_split(g_nlr_split.admit_setup_s, measure_admit);
    double writeback_t0 = 0.0, final_release_t0 = 0.0;

    /* ===== CallScalars captured ONCE for whole call ===== */
    typename Spec::CallScalars cs = Spec::populate_call_scalars(args);

    /* ===== Mode B hard-corridor counter snapshot =====
     * Mode B paths MUST NOT enter move_particles / ghost_exchange_impl /
     * gpu_particles_arena_acquire, and MUST NOT mutate NumPart. Always-on
     * enforcement around the iterative call; mirrors non-iter run_neighbor_loop
     * lines 2018-2026 + 2099-2122. Snapshot here; check post-iter-loop.
     * Mode A paths legitimately advance these counters (one ghost_import +
     * one arena_acquire per call); enforcement skipped.  A Mode D call that
     * finishes on Mode B takes the snapshot again where it switches. */
    uint64_t s_drift0 = g_global_drift_counter;
    uint64_t s_ghost0 = g_ghost_import_counter;
    uint64_t s_arena0 = g_gpu_arena_acquire_counter;
    int      s_np0    = NumPart;
    bool iter_stopped = false;
    bool resident_writeback = false;
    bool mode_d_handed_off = false;

    /* ===== Driver lifetime wrapped in inner scope =====
     * Driver destructor runs at scope exit; Mode B hard-corridor check fires
     * AFTER scope exit so the check covers driver cleanup hooks too (defensive
     * — current cleanup_device_context contractually MUST NOT touch
     * drift/ghost/arena globals, but inner-scope wrapping makes the invariant
     * maximally airtight). */
    {
    /* Declared before the driver so it closes after the driver has finished
     * (destructors run in reverse): the raise sees the final velocities.
     * Host-only Mode B never launches device markers so it skips the GPU fence. */
    NlrMotionTargetScope<Spec> motion_target_scope(path == DispatchPath::ModeB_HostWalker ? 0 : 1);
    /* Keep large Mode-D calls with device-direct iterative writeback on device through the sparse
     * tail on coherent-memory GPUs instead of switching mid-call to Mode B. On discrete HBM
     * (e.g. Frontier MI250X), the resident_tail handoff drains only the unconverged tail while
     * avoiding hundreds of extra full-communicator Mode-D GPU+MPI rounds below D_cont=8192.
     * Decision is strictly communicator-wide (agreed initial_max_act + all_ranks_dev_in_place +
     * communicator-agreed nlr_mode_d_discrete_hbm()). */
    const bool keep_mode_d_to_end =
        nlr_mode_d_iterates_on_device_v<Spec>
        && nlr_spec_has_device_iterative_writeback_v<Spec>
        && (path == DispatchPath::ModeD_DeviceFused)
        && (NTask > 1)
        && !nlr_mode_d_discrete_hbm()
        && all_ranks_dev_in_place
        && (agreed_d_rank_bound > 0)
        && (initial_max_act >= 4 * agreed_d_rank_bound);
    const bool skip_host_radii_seed = nlr_mode_d_iterates_on_device_v<Spec>
        && nlr_spec_has_search_radius_device_v<Spec>
        && (path == DispatchPath::ModeD_DeviceFused)
        && (NTask > 1)
        && gizmo_particle_storage_device_reads_in_place()
        && !gizmo_gpu_default_space_is_host();
    if(!skip_host_radii_seed) {nlr_materialize_iter_active_rows(args);}
    NlrIterDriver<Spec> drv(args, cs, path == DispatchPath::ModeA_GPU_NGL, skip_host_radii_seed,
                            skip_host_radii_seed && keep_mode_d_to_end);

    /* ===== Path-specific DeviceContext init =====
     * Mode B: bind ctx.P=args.P/CellP directly (no arena).
     * Mode A: acquire_arena_and_init_ctx_mode_a — arena_acquire ONCE per call
     *         then bind ctx to arena-resident P_gpu/CellP_gpu. */
    if (path == DispatchPath::ModeB_HostWalker) {
        drv.initialize_device_context_mode_b();
    } else if (path == DispatchPath::ModeD_DeviceFused) {
        drv.mode_d_tree = mode_d_lease.tree;
        drv.mode_d_lease = &mode_d_lease;
        drv.acquire_arena_and_init_ctx_mode_d();
        driver_setup_split.finish();
        if constexpr (nlr_spec_has_mode_d_prepare_v<Spec>) {
            NlrSplitPhase mirror_split(g_nlr_split.admit_mirror_s, measure_admit);
            Spec::mode_d_prepare(drv.ctx, args.num_active);
        }
        if constexpr (nlr_mode_d_iterates_on_device_v<Spec>) {
            if(NTask > 1) {
                NlrSplitPhase seed_split(g_nlr_split.admit_setup_s, measure_admit);
                nlr_mode_d_iteration_begin<Spec>(drv);
            }
        }
        if (drv.host_buffers_deferred && (!drv.mode_d_lease || !drv.mode_d_lease->iter_on)) {
            nlr_materialize_iter_active_rows(drv.args);
            (void) drv.ensure_host_buffers(true);
        }
    } else if (path == DispatchPath::ModeA_GPU_NGL) {
        /* Both read P/CellP from the device-resident arena; Mode D differs in
         * how it finds the neighbours, not in where the particles live. */
        drv.acquire_arena_and_init_ctx_mode_a();
    } else {
        /* Future path — not currently reachable. */
        if (ThisTask == 0) {
            fprintf(stderr,
                "[run_neighbor_loop_iterative<%s>] FATAL: unhandled path %d.\n",
                Spec::loop_name, (int)path);
            fflush(stderr);
        }
        /* path is Allreduce-symmetric (see dispatch above) -> all ranks hit this
         * together; soft bad-stop + immediate poll (81203 precedent). */
        endrun(81208); gizmo_exit_bad_stop_if_requested("nlr:unhandled_dispatch");
    }
    /* Drain a soft bad-stop raised inside the path-specific init (Mode-A arena
     * lifecycle 81211/81212 return early without binding ctx) BEFORE any device
     * dispatch. All-rank: Mode-A path is symmetric. */
    driver_setup_split.finish();
    {
        NlrSplitPhase vote_split(g_nlr_split.admit_vote_s, measure_admit);
        gizmo_exit_bad_stop_if_requested("nlr:iter_context_init");
    }
    NlrSplitPhase loop_setup_split(g_nlr_split.admit_setup_s, measure_admit);

    /* ===== Outer iter loop =====
     *
     * INVARIANT: `accum_uvm[sg][slot]` always
     * holds the most recent evaluated AccumData for that slot. Converged
     * slots are NEVER re-touched after they leave active_set; their final
     * iter's result persists in accum_uvm until the post-loop apply_active_writeback
     * reads it.
     *
     * Per-iter zero of AccumData is therefore the dispatch helper's
     * responsibility (it zeroes via Spec::zero_accum on ONLY the compacted
     * active subset before pair_kernel evaluation; see
     * nlr_iter_dispatch_subgroup_mode_b_local).
     * The runner does NOT zero converged slots — doing so would destroy
     * exactly the result apply_active_writeback needs. The earlier "defensive
     * cross-iter zero of all slots" in this position was a bug. */
    /* Partition-by-subgroup contract: record the
     * iter-0 per-subgroup j_type_bitmask values so the per-iter partition
     * assertion below can verify Spec::active_subgroup_key returns the same
     * key for every active in that subgroup on every iter. Only populated
     * when the Spec opts into actives_partition_by_subgroup. Compile-time
     * no-op for Specs that don't. */
    std::vector<unsigned int> partition_expected_bm_key;
    if constexpr (nlr_spec_actives_partition_by_subgroup_v<Spec>) {
        static_assert(nlr_spec_has_active_subgroup_key_v<Spec>,
                      "Spec::actives_partition_by_subgroup=true requires "
                      "Spec::active_subgroup_key(const DeviceContext&, int, "
                      "const CallScalars&) returning int (= bm key).");
        partition_expected_bm_key.resize(args.num_subgroups);
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            partition_expected_bm_key[sg] = args.subgroups[sg].j_type_bitmask;
        }
    }

    if constexpr (nlr_spec_modeb_envelope_iter_cache_v<Spec>) {
        static_assert(Spec::search_mode == MODE_B_SEARCH_ONEWAY &&
                      Spec::radius_policy == MODE_B_RADIUS_DEFAULT &&
                      Spec::write_pattern == WritePattern::ActiveReduceOnly &&
                      nlr_spec_modeb_eval_omp<Spec>() == ModeBEvalOMP::BitwiseReadonly,
                      "modeb_envelope_iter_cache requires a one-way KernelRadiusOnly read-only Spec");
    }
    constexpr bool kModeBFixedIterCache =
        (!nlr_spec_mode_a_rebuild_csr_every_iter_v<Spec> &&
         std::is_same_v<typename Spec::IterScratch, NoIterScratch>) ||
        nlr_spec_modeb_envelope_iter_cache_v<Spec>;
    std::vector<NlrModeBFixedIterCache> mode_b_iter_caches;
    std::vector<NlrModeBPeerIterCache>  mode_b_peer_caches;
    if constexpr (kModeBFixedIterCache) {
        mode_b_iter_caches.resize(args.num_subgroups);
    }
    if constexpr (nlr_spec_modeb_envelope_iter_cache_v<Spec> || nlr_spec_modeb_fixed_iter_peer_cache_v<Spec>) {
        if (NTask > 1) {mode_b_peer_caches.resize(args.num_subgroups);}
    }
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    for(size_t sg = 0; sg < mode_b_iter_caches.size(); ++sg) {
        mode_b_iter_caches[sg].native_owner = native_rows_lease.owner;
        mode_b_iter_caches[sg].native_region = sg * 2u;
    }
    for(size_t sg = 0; sg < mode_b_peer_caches.size(); ++sg) {
        mode_b_peer_caches[sg].native_owner = native_rows_lease.owner;
        mode_b_peer_caches[sg].native_region = sg * 2u + 1u;
    }
#endif

    constexpr bool local_epochs = nlr_local_epochs<Spec>::value;
    if constexpr (local_epochs) {
        static_assert(nlr_spec_modeb_envelope_iter_cache_v<Spec> &&
                      !Spec::uses_ghost_writeback &&
                      !Spec::uses_ghost_write_detector &&
                      !nlr_spec_writes_neighbour_motion_v<Spec> &&
                      std::is_same_v<typename Spec::ScatterData, NoScatter> &&
                      !nlr_spec_has_after_iter_global_v<Spec> &&
                      !nlr_spec_has_reset_per_iter_device_context_v<Spec> &&
                      !nlr_spec_mode_a_rebuild_csr_every_iter_v<Spec> &&
                      !nlr_spec_has_is_active_for_iter_v<Spec> &&
                      !nlr_spec_actives_partition_by_subgroup_v<Spec>,
                      "Local epochs require independent slots and the read-only envelope cache");
    }
    std::vector<NlrModeBPendingSlot> mode_b_pending;
    bool mode_b_epoch_storage_refused = false;
    bool tried_mode_d_tail = false;
    bool deferred_mode_d_device_wb = false;
    bool deferred_mode_d_has_local_tail = false;
    bool resident_tail = false;
    NlrSubgroup tail_subgroup{};
    using ResidentTailRows = std::conditional_t<std::is_same_v<Spec, DensitySpec>,
        std::vector<NlrResidentTailRow<Spec>>, std::vector<unsigned char>>;
    ResidentTailRows tail_rows;
    std::vector<int> tail_ids;
    const bool packed_mode_a_vote = local_epochs && path == DispatchPath::ModeA_GPU_NGL && args.num_subgroups == 1;
    bool rebuild_mode_a = false;
    loop_setup_split.finish();
    admit_split.finish();

    constexpr bool kFusedModeBLocalEpoch = nlr_spec_modeb_fused_local_epoch_eligible_v<Spec>;
    ModeBFusedLocalEpochSlotState<Spec> fused_local_epoch;
    if constexpr (kFusedModeBLocalEpoch) {
        if(args.num_subgroups == 1) {
            fused_local_epoch.slot_radii   = drv.radii_uvm[0];
            fused_local_epoch.slot_scratch = drv.scratch_uvm[0];
            fused_local_epoch.num_slots    = args.subgroups[0].num_active_local;
            fused_local_epoch.this_task    = ThisTask;
            fused_local_epoch.ti_current   = All.Ti_Current;
        }
    }

    for (drv.iter_index = 0; drv.iter_index < Spec::max_iters; drv.iter_index++) {
        if constexpr (kFusedModeBLocalEpoch) {
            fused_local_epoch.reset_for_iter(drv.iter_index);
        }
        if(!nlr_args_view_is_live(args)) {
            if(ThisTask == 0) {
                fprintf(stderr, "[run_neighbor_loop_iterative<%s>] FATAL: the argument view no longer "
                        "describes the live particle storage at iter=%d (P=%p vs %p, num_total=%d vs %d). "
                        "A capacity change during the call was not reflected here.\n",
                        Spec::loop_name, drv.iter_index, (void *) args.P, (void *) P,
                        args.num_total, NumPart);
                fflush(stderr);
            }
            /* Request the stop and stay in lockstep: this loop body holds MPI collectives,
             * so breaking out on one rank alone would hang its peers.  The stop drains at
             * the next phase boundary. */
            endrun(81214);
        }

        /* mode_a_rebuild_csr_every_iter correctness
         * fallback. When the Spec sets
         * this trait true, force-invalidate every subgroup's Mode A CSR
         * cache at the start of every iter > 0, bypassing the buffer-
         * exceedance trigger entirely. The static_assert on
         * mode_a_csr_buffer_factor > 1.0 is unchanged (factor stays a valid
         * number even when unused). Iter 0 is exempt — initial CSR build
         * happens in the per-subgroup dispatch on first invalidation pass. */
        if constexpr (nlr_spec_mode_a_rebuild_csr_every_iter_v<Spec>) {
            if (path == DispatchPath::ModeA_GPU_NGL && drv.iter_index > 0) {
                for (int sg = 0; sg < args.num_subgroups; sg++) {
                    drv.mode_a_csr_valid[sg] = false;
                }
            }
        }

        /* Partition-by-subgroup debug assertion (DEBUG
         * only; zero production overhead). Checks each active's active_subgroup_key
         * against the iter-0 j_type_bitmask; a mismatch routes to the graceful
         * controlled stop below. Host-side, before per-iter dispatch. */
#if defined(DEBUG)
        if constexpr (nlr_spec_actives_partition_by_subgroup_v<Spec>) {
            int local_partition_bad = 0;
            for (int sg = 0; sg < args.num_subgroups && !local_partition_bad; sg++) {
                /* Skip globally-converged subgroups (iter > 0 only). */
                if (drv.iter_index > 0 && drv.global_active_per_sg[sg] <= 0) continue;
                const int n_compacted = drv.active_set_size[sg];
                const NlrSubgroup& sgr = args.subgroups[sg];
                const unsigned int expect = partition_expected_bm_key[sg];
                for (int k = 0; k < n_compacted; k++) {
                    const int slot = drv.active_set_uvm[sg][k];
                    const int i    = sgr.active_indices[slot];
                    const int key  = Spec::active_subgroup_key(drv.ctx, i, drv.cs);
                    if (static_cast<unsigned int>(key) != expect) {
                        printf("[run_neighbor_loop_iterative<%s>] FATAL: "
                               "actives_partition_by_subgroup key drift. "
                               "sg=%d iter=%d slot=%d i=%d expected_bm=%u got_key=%d. "
                               "active_subgroup_key MUST be a pure function of "
                               "state that does not change across iterations.\n",
                               Spec::loop_name, sg, drv.iter_index, slot, i,
                               expect, key); fflush(stdout);
                        local_partition_bad = 1;
                        break;
                    }
                }
            }
            /* Debug-only: collectivize the per-rank assertion result so all ranks
             * reach the controlled stop together BEFORE the per-iter dispatch
             * collectives below (a lone asserting rank would otherwise desync). */
            int global_partition_bad = local_partition_bad;
            if (NTask > 1) {
                MPI_Allreduce(&local_partition_bad, &global_partition_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            }
            if (global_partition_bad) {
                endrun(90001020);
                gizmo_exit_bad_stop_if_requested("nlr:partition_key_drift");
            }
        }
#endif

        /* (a-pre) Mode A pre-dispatch invalidation sweep.
         * If any subgroup's CSR is invalid (set by the buffer-exceedance
         * trigger in last iter's step b.5), call the no-arg union-rebuild
         * method ONCE before any per-subgroup dispatch this iter. Prevents
         * mixing old/new arena pools across subgroup dispatches in the same
         * iter. Skips iter 0 (initial arena
         * acquire was via acquire_arena_and_init_ctx_mode_a). */
        if (packed_mode_a_vote) {
            if(rebuild_mode_a) {drv.rebuild_mode_a_arena_and_ctx_for_current_active_union();}
        } else if (path == DispatchPath::ModeA_GPU_NGL && drv.iter_index > 0) {
            /* The sweep must be COLLECTIVE.
             * mode_a_csr_valid is rank-local; a rank with no actives for a
             * globally-active subgroup never builds CSR locally, so its
             * mode_a_csr_valid[sg] stays false while another rank's is true.
             * Without an Allreduce, one rank enters ghost_exchange_cleanup +
             * reimport collectives while the other skips them => deadlock.
             * Also skip globally-converged subgroups: a sg with
             * global_active_per_sg[sg]==0 may have invalid CSR from an
             * earlier buffer-exceedance trigger but doesn't need a rebuild. */
            int local_needs_rebuild = 0;
            for (int sg = 0; sg < args.num_subgroups; sg++) {
                if (drv.global_active_per_sg[sg] <= 0) continue;
                /* Note: a rank
                 * with zero local actives in this globally-active subgroup
                 * never builds CSR locally, so its mode_a_csr_valid[sg]
                 * stays false. Without this guard, such a rank would vote
                 * "rebuild" every iteration forever — Allreduce would
                 * force a global rebuild that doesn't actually fix the
                 * vote, infinite loop of useless global rebuilds. The rank
                 * still participates collectively in the Allreduce below
                 * (voting 0); it just doesn't request a rebuild for a CSR
                 * it doesn't need. */
                if (drv.active_set_size[sg] <= 0) continue;
                if (!drv.mode_a_csr_valid[sg]) {
                    local_needs_rebuild = 1;
                    break;
                }
            }
            int global_needs_rebuild = local_needs_rebuild;
            if (NTask > 1) {
                MPI_Allreduce(&local_needs_rebuild, &global_needs_rebuild, 1,
                              MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            }
            if (global_needs_rebuild) {
                drv.rebuild_mode_a_arena_and_ctx_for_current_active_union();
            }
        }

        /* (a0) Per-iter Spec hook: reset_per_iter_device_context.
         * Optional. Runs HOST-side on every rank before subgroup dispatch.
         * Use case: ags_density's per_iter_wakeup_detected counter zero.
         * Hook MUST NOT do MPI. */
        if constexpr (nlr_spec_has_reset_per_iter_device_context_v<Spec>) {
            Spec::reset_per_iter_device_context(args, drv.ctx, drv.iter_index);
        }

        /* (a) Per-subgroup dispatch on the call's path (Mode D may have handed over to Mode B). This
         * implements Mode B local (np=1) and Mode B remote (np>1) via the
         * same DispatchPath::ModeB_HostWalker label; the per-subgroup helper
         * picks local vs remote based on NTask. Mode A iter is still
         * hard-stubbed at the path-selection block. */
        ModeBNeighborCacheSnapshot mode_b_snapshot;
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            /* Skip globally-converged subgroups. Saves
             * per-iter no-op collectives. On iter 0 global_active_per_sg
             * is still 0 (not yet Allreduced); use local count as proxy +
             * global presence-of-actives (subgroups[] is filled from
             * global_bm_presence by the caller, so any subgroup present
             * has SOME rank with non-zero actives — entering the dispatch
             * is the correct lockstep collective participation). */
            /* A stop agreed in an earlier exchange of this call ends the call: no rank enters another. */
            if (drv.mode_d_lease && drv.mode_d_lease->stopped) break;
            const bool sg_globally_active = (drv.iter_index == 0)
                ? true   /* iter 0: trust caller's subgroups[] (global union) */
                : (drv.global_active_per_sg[sg] > 0);
            if (!sg_globally_active) continue;

            /* (a) Mode B only (Mode A hard-stubbed at outer entry).
             * Helpers are collective on remote — must be
             * entered on every rank regardless of local n_compacted. */
            const bool split_mode_b = (path == DispatchPath::ModeB_HostWalker);
            const bool measure_split = ThisTask == 0 && (split_mode_b || path == DispatchPath::ModeD_DeviceFused);
            const double split_t0 = measure_split ? MPI_Wtime() : 0.0;
            switch (path) {
                case DispatchPath::ModeB_HostWalker: {
                    NlrModeBFixedIterCache *icache = kModeBFixedIterCache ? &mode_b_iter_caches[sg] : nullptr;
                    NlrModeBPeerIterCache  *pcache = (!mode_b_peer_caches.empty()) ? &mode_b_peer_caches[sg] : nullptr;
                    if (NTask == 1) {
                        nlr_iter_dispatch_subgroup_mode_b_local<Spec>(drv, sg, icache);
                    } else {
                        ModeBNeighborCacheSnapshot *retain = nullptr;
                        ModeBFusedLocalEpochSlotState<Spec> *le_state = nullptr;
#if defined(_OPENMP) && (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP))
                        if constexpr (local_epochs && nlr_mode_b_cache_eligible<Spec>) {
                            if(args.num_subgroups == 1) {retain = &mode_b_snapshot;}
                        }
#endif
                        if constexpr (kFusedModeBLocalEpoch) {
                            if(args.num_subgroups == 1 && !mode_b_epoch_storage_refused &&
                               !gizmo_controlled_stop_local_reason()) {
                                /* Refresh host-state pointers per iteration (lazily allocated
                                 * after a Mode D -> Mode B handoff). */
                                fused_local_epoch.slot_radii   = drv.radii_uvm[0];
                                fused_local_epoch.slot_scratch = drv.scratch_uvm[0];
                                /* Pre-reserve mode_b_pending before GPU local-epoch runs so
                                 * post-dispatch mode_b_pending.resize(n) cannot throw bad_alloc
                                 * after slots have already advanced past drv.iter_index + 1. */
                                if(mode_b_pending.empty() && drv.active_set_size[0] > 0) {
                                    try {
                                        mode_b_pending.reserve((size_t)drv.active_set_size[0]);
                                    } catch(const std::bad_alloc &) {
                                        mode_b_epoch_storage_refused = true;
                                    }
                                }
                                if(!mode_b_epoch_storage_refused) {
                                    le_state = &fused_local_epoch;
                                }
                            }
                        }
                        nlr_iter_dispatch_subgroup_mode_b_remote<Spec>(drv, sg, icache, pcache, retain, le_state);
                    }
                    break;
                }
                case DispatchPath::ModeA_GPU_NGL:
                    nlr_iter_dispatch_subgroup_mode_a<Spec>(drv, sg);
                    break;
                case DispatchPath::ModeD_DeviceFused:
                    if constexpr (nlr_spec_mode_d_eligible_v<Spec>) {
                        bool on_device = false;
                        if constexpr (nlr_mode_d_iterates_on_device_v<Spec>) {
                            if(drv.mode_d_lease && drv.mode_d_lease->iter_on) {nlr_iter_dispatch_subgroup_mode_d_on_device<Spec>(drv, sg); on_device = true;}
                        }
                        if(!on_device) {nlr_iter_dispatch_subgroup_mode_d<Spec>(drv, sg);}
                    }
                    break;
            }
            if(measure_split) {nlr_split_record_dispatch(split_mode_b, split_t0);}
        }

        /* A stop agreed in this iteration's exchange: every rank leaves the iterations here, before any
         * result of it is read, and the stop drains at the run's next poll. */
        if (drv.mode_d_lease && drv.mode_d_lease->stopped) break;
        if constexpr (kFusedModeBLocalEpoch) {
            if (fused_local_epoch.stop_code > 0) {
                if (fused_local_epoch.stop_code == 90001056) {
                    static std::atomic<int> fused_after_iter_nvt_printed{0};
                    if (fused_after_iter_nvt_printed.exchange(1, std::memory_order_relaxed) == 0) {
                        printf("DensitySpec::after_iter: NV_T conditioning failed (task=%d i=%d)\n",
                               ThisTask, fused_local_epoch.stop_particle);
                        fflush(stdout);
                    }
                }
                endrun(fused_local_epoch.stop_code);
            }
        }
        NlrSplitPhase after_iter_split(g_nlr_split.after_iter_s,
                                       measure_mode_d && path == DispatchPath::ModeD_DeviceFused);
        bool after_iter_ready = true;
        /* Mode A: a staging, CSR, or launch failure is rank-local; agree on it here,
         * before after_iter reads accumulators that were never filled. Independent
         * slots can skip the failed rank locally and agree in the end-of-iteration vote. */
        if (path == DispatchPath::ModeA_GPU_NGL) {
            int local_stop = (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0;
            if(packed_mode_a_vote) {
                after_iter_ready = (local_stop == 0);
            } else {
                int global_stop = local_stop;
                if (NTask > 1) {MPI_Allreduce(&local_stop, &global_stop, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);}
                if (global_stop) {iter_stopped = true; break;}
            }
        }

        /* (b) Per-active Spec::after_iter — collect IterStatus, compact
         * active_set per subgroup, mutate radii on AdjustRadius. */
        bool after_on_device = false;
        int iteration_stop_code = drv.mode_d_lease ? drv.mode_d_lease->exchange_stop_code : 0;
        if constexpr (nlr_mode_d_iterates_on_device_v<Spec>) {
            if(drv.mode_d_lease && drv.mode_d_lease->iter_on) {
                if(!iteration_stop_code) {iteration_stop_code = nlr_mode_d_after_iter_on_device<Spec>(drv);}
                after_on_device = true;
            }
        }
        if(!after_on_device && after_iter_ready) {
        drv.local_active_total = 0;
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            int n_compacted   = drv.active_set_size[sg];
            int write_idx     = 0;
            bool ran_parallel = false;
            if constexpr (nlr_mode_d_iterates_on_device_v<Spec> || nlr_spec_after_iter_host_parallel_safe_v<Spec>) {
                if (gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_compacted)) {
                    std::vector<unsigned char> keep_flag_local;
                    std::vector<int> bad_status_local;
                    std::vector<unsigned char> &keep_flag = drv.mode_d_lease ? drv.mode_d_lease->iter_keep_flag : keep_flag_local;
                    std::vector<int> &bad_status = drv.mode_d_lease ? drv.mode_d_lease->iter_bad_status : bad_status_local;
                    keep_flag.resize((size_t) n_compacted);
                    bad_status.resize((size_t) n_compacted);
                    std::fill(keep_flag.begin(), keep_flag.end(), 0u);
                    std::fill(bad_status.begin(), bad_status.end(), 0);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(dynamic, 64)
#endif
                    for (int k = 0; k < n_compacted; k++) {
                        const int slot = drv.active_set_uvm[sg][k];
                        if constexpr (kFusedModeBLocalEpoch) {
                            if (sg == 0 && fused_local_epoch.any_done &&
                                slot < (int)fused_local_epoch.done.size() &&
                                fused_local_epoch.done[(size_t)slot]) {
                                keep_flag[(size_t)k] = (fused_local_epoch.next_iter[(size_t)slot] >= 0) ? 1u : 0u;
                                continue;
                            }
                        }
                        const int i    = args.subgroups[sg].active_indices[slot];
                        AfterIterContext<Spec> ctx{
                            args, sg, slot, drv.call_slot_base[sg] + slot, i, drv.iter_index,
                            drv.radii_uvm[sg][slot],
                            drv.cs,
                            drv.scratch_uvm[sg][slot],
                            drv.ctx
                        };
                        IterResult r = Spec::after_iter(ctx, drv.accum_uvm[sg][slot]);
                        if (r.status == IterStatus::Converged) {
                            keep_flag[(size_t) k] = 0u;
                        } else if (r.status == IterStatus::NeedsMore) {
                            keep_flag[(size_t) k] = 1u;
                        } else if (r.status == IterStatus::AdjustRadius) {
                            drv.radii_uvm[sg][slot] = r.new_h_search;
                            keep_flag[(size_t) k] = 1u;
                        } else {
                            keep_flag[(size_t) k] = 2u;
                            bad_status[(size_t) k] = (int) r.status;
                        }
                    }
                    for (int k = 0; k < n_compacted; k++) {
                        const unsigned char f = keep_flag[(size_t) k];
                        if (f == 1u) {
                            drv.active_set_uvm[sg][write_idx++] = drv.active_set_uvm[sg][k];
                        } else if (f == 2u) {
                            const int slot = drv.active_set_uvm[sg][k];
                            const int i    = args.subgroups[sg].active_indices[slot];
                            if (ThisTask == 0) {
                                fprintf(stderr,
                                    "[run_neighbor_loop_iterative<%s>] FATAL: Spec::after_iter "
                                    "returned unknown IterStatus=%d at iter=%d sg=%d slot=%d "
                                    "(particle index i=%d). Valid values: 0=Converged, "
                                    "1=NeedsMore, 2=AdjustRadius.\n",
                                    Spec::loop_name, bad_status[(size_t) k],
                                    drv.iter_index, sg, slot, i);
                                fflush(stderr);
                            }
                            endrun(81206);
                        }
                    }
                    ran_parallel = true;
                }
            }
            if (!ran_parallel) {
            for (int k = 0; k < n_compacted; k++) {
                int  slot = drv.active_set_uvm[sg][k];
                if constexpr (kFusedModeBLocalEpoch) {
                    if (sg == 0 && fused_local_epoch.any_done &&
                        slot < (int)fused_local_epoch.done.size() &&
                        fused_local_epoch.done[(size_t)slot]) {
                        if (fused_local_epoch.next_iter[(size_t)slot] >= 0) {
                            drv.active_set_uvm[sg][write_idx++] = slot;
                        }
                        continue;
                    }
                }
                int  i    = args.subgroups[sg].active_indices[slot];
                AfterIterContext<Spec> ctx{
                    args, sg, slot, drv.call_slot_base[sg] + slot, i, drv.iter_index,
                    /* h_search_current */ drv.radii_uvm[sg][slot],
                    /* scalars (ref to driver-owned) */ drv.cs,
                    /* scratch (mutable ref) */          drv.scratch_uvm[sg][slot],
                    /* device context (driver-owned) */  drv.ctx
                };
                IterResult r = Spec::after_iter(ctx, drv.accum_uvm[sg][slot]);
                switch (r.status) {
                    case IterStatus::Converged:
                        /* Drop slot from compacted active_set; its accum_uvm
                         * stays so apply_active_writeback can read it post-loop. */
                        break;
                    case IterStatus::NeedsMore:
                        drv.active_set_uvm[sg][write_idx++] = slot;
                        break;
                    case IterStatus::AdjustRadius:
                        drv.radii_uvm[sg][slot] = r.new_h_search;
                        drv.active_set_uvm[sg][write_idx++] = slot;
                        break;
                    default:
                        /* Unknown enum = Spec bug. Soft bad-stop + drop the
                         * slot as converged (do not re-queue): the run still
                         * stops at the next poll, but stays lockstep with
                         * peers through this iteration's collectives. The
                         * stderr above surfaces the bug — not masked. */
                        if (ThisTask == 0) {
                            fprintf(stderr,
                                "[run_neighbor_loop_iterative<%s>] FATAL: Spec::after_iter "
                                "returned unknown IterStatus=%d at iter=%d sg=%d slot=%d "
                                "(particle index i=%d). Valid values: 0=Converged, "
                                "1=NeedsMore, 2=AdjustRadius.\n",
                                Spec::loop_name, (int)r.status,
                                drv.iter_index, sg, slot, i);
                            fflush(stderr);
                        }
                        endrun(81206);
                        break;
                }
            }
            }
            drv.active_set_size[sg]     = write_idx;
            drv.local_active_per_sg[sg] = write_idx;
            drv.local_active_total     += write_idx;
        }
        /* A host after_iter may write state the next iteration's kernels read (a per-active table in the Spec's
         * DeviceContext): ordered here, once per iteration, on every path that runs kernels. */
        if (path != DispatchPath::ModeB_HostWalker && !after_on_device) {Kokkos::fence("nlr_after_iter_host_writes");}
        }


        /* (b.5) Mode A buffer-exceedance rebuild trigger.
         * After radii mutation on AdjustRadius, check if any still-active
         * slot's radius now exceeds its buffered radius (built oversized
         * at last build). If so, invalidate that subgroup's cached CSR;
         * next iter's dispatch will rebuild. Mirrors legacy density_gpu.cc:
         * 152-188 rebuild trigger. */
        if (path == DispatchPath::ModeA_GPU_NGL && after_iter_ready) {
            for (int sg = 0; sg < args.num_subgroups; sg++) {
                if (!drv.mode_a_csr_valid[sg]) continue;
                int n_compacted = drv.active_set_size[sg];
                for (int k = 0; k < n_compacted; k++) {
                    int slot = drv.active_set_uvm[sg][k];
                    if (drv.radii_uvm[sg][slot] > drv.mode_a_csr_buffered_h[sg][slot]) {
                        drv.mode_a_csr_valid[sg] = false;
                        break;
                    }
                }
            }
        }

        /* (c) Spec::after_iter_global — host-only, no-MPI (TRAP 7). */
        if constexpr (nlr_spec_has_after_iter_global_v<Spec>) {
            Spec::after_iter_global(args, drv);
        }

        if constexpr (local_epochs) {
            if(path == DispatchPath::ModeB_HostWalker && NTask > 1 && args.num_subgroups == 1) {
                /* Preserve the logical iteration and slot order of every
                 * exchange. Removed work was already a cache hit with no
                 * exports, so it changes neither cache admissions nor replies. */
                const int n = drv.active_set_size[0];
                int *slots = drv.active_set_uvm[0];
                if(!mode_b_epoch_storage_refused && !gizmo_controlled_stop_local_reason()) {
                    if(mode_b_pending.empty()) {
                        try {
                            mode_b_pending.resize((size_t)n);
                            for(int k = 0; k < n; k++) {mode_b_pending[k] = {slots[k], drv.iter_index};}
                        } catch(const std::bad_alloc &) {
                            /* This rank has no parked slots yet. It can
                             * keep ordinary iterations under the same vote. */
                            mode_b_epoch_storage_refused = true;
                        }
                    } else {
                        /* Reconcile the sorted list of survivors with the
                         * parked list. Slots scheduled later stay in place. */
                        int k = 0;
                        auto keep = mode_b_pending.begin();
                        for(const auto &p : mode_b_pending) {
                            if(p.next_iter != drv.iter_index) {*keep++ = p;}
                            else if(k < n && p.slot == slots[k]) {*keep++ = p; k++;}
                        }
                        mode_b_pending.erase(keep, mode_b_pending.end());
                    }
                    const int pending = (int)mode_b_pending.size();
                    const void *local_epoch_entries = nullptr;
#if defined(_OPENMP) && (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP))
                    /* Packing follows drift. Later peer drifts skip these already-current rows,
                     * and caches rebuilt by a peer batch have their own epoch. The local epoch
                     * changes only slot state, so it can borrow the final packed rows until join. */
                    if(mode_b_snapshot.packed && mode_b_snapshot.epoch == mode_b_neighbor_indices.current_epoch &&
                       !mode_b_neighbor_indices.table.empty()) {
                        local_epoch_entries = mode_b_snapshot.packed;
                    }
#endif
                    mode_b_snapshot = {};
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)n))
#endif
                    for(int k = 0; k < pending; k++) {
                        auto &p = mode_b_pending[k];
                        if(p.next_iter == drv.iter_index) {
                            if constexpr (kFusedModeBLocalEpoch) {
                                if (fused_local_epoch.any_done &&
                                    p.slot < (int)fused_local_epoch.done.size() &&
                                    fused_local_epoch.done[(size_t)p.slot]) {
                                    p.next_iter = fused_local_epoch.next_iter[(size_t)p.slot];
                                    continue;
                                }
                            }
                            p.next_iter = nlr_mode_b_advance_local_slot(drv, mode_b_iter_caches[0], p.slot, local_epoch_entries);
                        }
                    }
                    mode_b_pending.erase(std::remove_if(mode_b_pending.begin(), mode_b_pending.end(),
                        [](const NlrModeBPendingSlot& p) {return p.next_iter < 0;}), mode_b_pending.end());
                }
                int first_iter = Spec::max_iters;
                for(const auto& p : mode_b_pending) {first_iter = std::min(first_iter, p.next_iter);}
                if(mode_b_epoch_storage_refused && n > 0) {first_iter = drv.iter_index + 1;}
                const int remaining = mode_b_epoch_storage_refused ? n : (int)mode_b_pending.size();
                const long long mine[3] = {remaining, Spec::max_iters - first_iter,
                                           gizmo_controlled_stop_local_reason() ? 1 : 0};
                long long all[3];
                MPI_Allreduce(mine, all, 1, nlr_count_triple_type(), nlr_count_triple_op(), MPI_COMM_WORLD);
                if(all[2]) {iter_stopped = true; break;}
                drv.global_active_total = drv.global_active_per_sg[0] = all[0];
                drv.local_active_total = drv.local_active_per_sg[0] = remaining;
                if(drv.iter_index > 10 && ThisTask == 0 && all[0] > 0) {
                    printf("%s iteration %d: %lld still iterating\n", Spec::loop_name, drv.iter_index, all[0]);
                }
                if(all[0] == 0) {break;}
                const int next_iter = Spec::max_iters - (int)all[1];
                int ready = mode_b_epoch_storage_refused ? n : 0;
                for(const auto& p : mode_b_pending) {
                    if(p.next_iter == next_iter) {slots[ready++] = p.slot;}
                }
                drv.active_set_size[0] = ready;
                drv.iter_index = next_iter - 1;   /* the outer loop advances to the next exchange */
                continue;
            }
        }

        /* (d) Per-iter MPI Allreduce on PER-SUBGROUP local_active counts.
         * Single array Allreduce-SUM gives per-sg
         * global activity; sum is global_active_total for the break check.
         * Globally-converged subgroups (global_active_per_sg[sg]==0) skip
         * the per-iter dispatch + collective on the next iteration. */
        /* A one-subgroup Mode D call reduces, in the same one collective, the busiest rank's actives (its floor) and
         * a device iteration's stop code; a multi-subgroup one reduces both in its one maximum. */
        int busiest_rank_actives = drv.local_active_total, agreed_stop_code = iteration_stop_code;
        if(packed_mode_a_vote) {
            /* Keep the CSR generation at the legacy logical boundary. A
             * reimport can reorder rows even on ranks with covered radii. */
            const long long mine[3] = {drv.local_active_per_sg[0],
                drv.active_set_size[0] > 0 && !drv.mode_a_csr_valid[0],
                gizmo_controlled_stop_local_reason() != nullptr};
            long long all[3] = {mine[0], mine[1], mine[2]};
            if(NTask > 1) {MPI_Allreduce(mine, all, 1, nlr_count_triple_type(), nlr_count_triple_op(), MPI_COMM_WORLD);}
            if(all[2]) {iter_stopped = true; break;}
            drv.global_active_per_sg[0] = all[0];
            rebuild_mode_a = (all[1] != 0);
        } else if (NTask > 1 && path == DispatchPath::ModeD_DeviceFused && args.num_subgroups == 1) {
            long long mine[3] = {drv.local_active_per_sg[0], drv.local_active_per_sg[0], iteration_stop_code}, all[3] = {0, 0, 0};
            MPI_Allreduce(mine, all, 1, nlr_count_triple_type(), nlr_count_triple_op(), MPI_COMM_WORLD);
            drv.global_active_per_sg[0] = all[0]; busiest_rank_actives = (int) all[1]; agreed_stop_code = (int) all[2];
        } else if (NTask > 1) {
            MPI_Allreduce(drv.local_active_per_sg.data(),
                          drv.global_active_per_sg.data(),
                          args.num_subgroups, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            if (path == DispatchPath::ModeD_DeviceFused) {
                int mine2[2] = {drv.local_active_total, iteration_stop_code}, all2[2] = {0, 0};
                MPI_Allreduce(mine2, all2, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                busiest_rank_actives = all2[0]; agreed_stop_code = all2[1];
            }
        } else {
            drv.global_active_per_sg = drv.local_active_per_sg;
        }
        /* A stop any rank's device iteration raised: every rank requests it here, together, and leaves the iterations
         * before another exchange; nothing of this call is written back. */
        if (agreed_stop_code) {
            endrun(agreed_stop_code);
            if (drv.mode_d_lease) {drv.mode_d_lease->stopped = 1;}
            break;
        }
        drv.global_active_total = 0;
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            drv.global_active_total += drv.global_active_per_sg[sg];
        }
        /* A long tail of iterations is worth a line: the count every rank has just agreed on. */
        if (drv.iter_index > 10 && ThisTask == 0 && drv.global_active_total > 0) {
            printf("%s iteration %d: %lld still iterating\n", Spec::loop_name, drv.iter_index, drv.global_active_total);
        }
        if (drv.global_active_total == 0) break;

        if constexpr (local_epochs && nlr_mode_d_iterates_on_device_v<Spec>) {
            if(path == DispatchPath::ModeD_DeviceFused && NTask > 1 && args.num_subgroups == 1 &&
               !tried_mode_d_tail && (!nlr_mode_b_switched_on<Spec>() || keep_mode_d_to_end) &&
               busiest_rank_actives <= nlr_mode_d_min_actives_per_rank() && drv.iter_index + 1 < Spec::max_iters) {
                tried_mode_d_tail = true;
                if(nlr_mode_d_try_local_tail(drv)) {break;}
            }
        }

        /* A Mode D call whose busiest rank no longer meets Mode D's bound finishes on Mode B, the path a
         * call that small takes from the start: the converged actives have dropped out and the rest cannot feed the
         * device.  One way only, decided from the count every rank has just reduced, so every rank switches at the same
         * iteration.  Mode D's storage is given back here.  Mode D's context already reads the caller's particle arrays
         * (the arena acquire aliases them, and no ghosts were imported), so Mode B continues from the same state through
         * the same context.  With Mode B switched off the call stays on Mode D, as it was routed. */
        if (path == DispatchPath::ModeD_DeviceFused && !keep_mode_d_to_end &&
            busiest_rank_actives < (nlr_mode_d_discrete_hbm() ? nlr_mode_d_cont_rank_bound() : agreed_d_rank_bound) &&
            nlr_mode_b_switched_on<Spec>() &&
            (!(resident_rows && mode_d_lease.iter_on) || (resident_csr && std::is_same_v<Spec, DensitySpec>))) {
            mode_d_handed_off = true;
            after_iter_split.finish();
            NlrSplitPhase handoff_split(g_nlr_split.writeback_s, measure_mode_d);
            if constexpr (std::is_same_v<Spec, DensitySpec> && resident_csr_supported) {
                if(resident_csr && mode_d_lease.iter_on) {
                    NlrSplitPhase gather_split(g_nlr_split.handoff_s, measure_mode_d);
                    const int m = drv.active_set_size[0];
                    bool ok = false;
                    try {
                        tail_rows.resize(m);
                        tail_ids.resize(m);
                        ok = nlr_resident_tail_transfer<Spec>(mode_d_lease, tail_rows, true);
                    } catch(const std::bad_alloc &) {}
                    if(ok) {
                        tail_subgroup = args.subgroups[0];
                        tail_subgroup.num_active_local = m;
                        tail_subgroup.active_indices = tail_ids.data();
                        args.subgroups = &tail_subgroup;
                        args.num_active = m;
                        args.active_list = tail_ids.data();
                        args.device_active_list = nullptr;
                        args.active_host_storage = nullptr;
                        ok = nlr_iter_allocate_host_state(drv, 0);
                        if(ok) {
                            for(int k = 0; k < m; ++k) {
                                tail_ids[k] = tail_rows[k].id;
                                drv.active_set_uvm[0][k] = k;
                                drv.accum_uvm[0][k] = tail_rows[k].result.accum;
                                drv.radii_uvm[0][k] = tail_rows[k].result.radius;
                                drv.scratch_uvm[0][k] = tail_rows[k].result.scratch;
                            }
                        }
                    }
                    if(!ok) {
                        gizmo_request_controlled_stop(7711, "density: resident Mode B tail staging failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_exit_bad_stop_if_requested("nlr:resident_tail_handoff");
                    if constexpr (nlr_spec_has_mode_d_release_v<Spec>) {Spec::mode_d_release(drv.ctx);}
                    mode_d_lease.release_exchange_keep_iter_slots();
                    drv.mode_d_lease = nullptr;
                    drv.ctx.host_only = 1;
                    resident_tail = true;
                    path = DispatchPath::ModeB_HostWalker;
                    s_drift0 = g_global_drift_counter;
                    s_ghost0 = g_ghost_import_counter;
                    s_arena0 = g_gpu_arena_acquire_counter;
                    s_np0 = NumPart;
                    continue;
                }
            }
            nlr_materialize_iter_active_rows(args);
            bool deferred_ok = false;
            if constexpr (nlr_mode_d_iterates_on_device_v<Spec> && nlr_spec_has_device_iterative_writeback_v<Spec>) {
                NlrSplitPhase gather_split(g_nlr_split.handoff_s, measure_mode_d);
                deferred_ok = nlr_mode_d_handoff_tail_defer_device_wb<Spec>(drv, device_written);
            }
            if(deferred_ok) {
                NlrSplitPhase release_split(g_nlr_split.release_s, measure_mode_d);
                if constexpr (nlr_spec_has_mode_d_release_v<Spec>) {Spec::mode_d_release(drv.ctx);}
                mode_d_lease.release_exchange_keep_iter_slots();
                drv.mode_d_lease = nullptr;
                deferred_mode_d_device_wb = true;
                deferred_mode_d_has_local_tail = drv.active_set_size[0] > 0;
            } else {
                if constexpr (nlr_mode_d_iterates_on_device_v<Spec>) {
                    nlr_mode_d_iteration_end<Spec>(drv, device_written, drv.global_active_total, /*handoff=*/true);
                }
                NlrSplitPhase release_split(g_nlr_split.release_s, measure_mode_d);
                if constexpr (nlr_spec_has_mode_d_release_v<Spec>) {Spec::mode_d_release(drv.ctx);}
                mode_d_lease.release();
                drv.mode_d_lease = nullptr;
            }
            gizmo_exit_bad_stop_if_requested("nlr:mode_d_tail_handoff");
            path = DispatchPath::ModeB_HostWalker;
            s_drift0 = g_global_drift_counter;
            s_ghost0 = g_ghost_import_counter;
            s_arena0 = g_gpu_arena_acquire_counter;
            s_np0    = NumPart;
        }
    }

    if(measure_mode_d) {writeback_t0 = MPI_Wtime();}
    /* A call that iterated on the device to its end: every result written back from the device's copy. */
    if constexpr (nlr_mode_d_iterates_on_device_v<Spec>) {
        if(drv.mode_d_lease && !drv.mode_d_lease->stopped) {
            if constexpr (nlr_spec_has_device_iterative_writeback_v<Spec>) {
                if(resident_rows && mode_d_lease.iter_on) {
                    resident_writeback = true;
                    if(drv.global_active_total == 0 && args.num_active > 0) {
                        const int status = Spec::apply_active_writeback_iterative_device(
                            args, drv.ctx, mode_d_lease.iter_slot_index,
                            static_cast<const typename Spec::AccumData *>(mode_d_lease.iter_slot_accum),
                            mode_d_lease.iter_slot_radius,
                            static_cast<const typename Spec::IterScratch *>(mode_d_lease.iter_slot_scratch),
                            nullptr, args.num_active);
                        if(status == 0) {
                            gizmo_request_controlled_stop(90009001, "native iterative finalize could not start",
                                                          __FILE__, __LINE__, __FUNCTION__);
                        }
                        mode_d_lease.stopped = (status <= 0);
                    }
                }
            }
            if(!resident_writeback) {nlr_mode_d_iteration_end<Spec>(drv, device_written, drv.global_active_total);}
        }
    }

    if constexpr (std::is_same_v<Spec, DensitySpec> && resident_csr_supported) {
        if(resident_tail) {
            resident_writeback = true;
            if(!iter_stopped && drv.global_active_total == 0 && !gizmo_controlled_stop_local_reason()) {
                const int m = (int) tail_rows.size();
                for(int k = 0; k < m; ++k) {
                    tail_rows[k].result = {drv.accum_uvm[0][k], drv.radii_uvm[0][k], drv.scratch_uvm[0][k]};
                }
                int status = 0;
                if(nlr_resident_tail_transfer<Spec>(mode_d_lease, tail_rows, false)) {
                    status = args_in.num_active == 0 ? 1 : Spec::apply_active_writeback_iterative_device(
                        args_in, drv.ctx, mode_d_lease.iter_slot_index,
                        static_cast<const typename Spec::AccumData *>(mode_d_lease.iter_slot_accum),
                        mode_d_lease.iter_slot_radius,
                        static_cast<const typename Spec::IterScratch *>(mode_d_lease.iter_slot_scratch),
                        nullptr, args_in.num_active);
                }
                if(status <= 0) {
                    gizmo_request_controlled_stop(7711, "density: resident Mode B tail finalize failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                    iter_stopped = true;
                }
            }
            mode_d_lease.release();
        }
    }

    if constexpr (nlr_mode_d_iterates_on_device_v<Spec>) {
        if(path == DispatchPath::ModeD_DeviceFused) {
            const int local_stop = (!drv.mode_d_lease || drv.mode_d_lease->stopped
                                    || gizmo_controlled_stop_local_reason() != NULL);
            int any_stop = local_stop;
            if(NTask > 1) {MPI_Allreduce(&local_stop, &any_stop, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);}
            if(any_stop) {
                if(drv.mode_d_lease) {drv.mode_d_lease->stopped = 1;}
                iter_stopped = true;
            }
        }
    }

    /* ===== Max-iter exceeded check (matches legacy density / ags_density endrun(1155)) ===== */
    if (!iter_stopped && !(drv.mode_d_lease && drv.mode_d_lease->stopped) &&
        drv.iter_index >= Spec::max_iters && drv.global_active_total > 0) {
        if(resident_writeback) {
            if(ThisTask == 0) {
                printf("%s: %lld slots still iterating after %d iterations\n",
                       Spec::loop_name, drv.global_active_total, Spec::max_iters);
            }
            endrun(1155);
            iter_stopped = true;
        } else if constexpr (nlr_spec_has_on_max_iter_exceeded_v<Spec>) {
            nlr_materialize_iter_active_rows(args);
            Spec::on_max_iter_exceeded(drv);
        } else {
            nlr_default_on_max_iter_exceeded<Spec>(drv);
        }
        if constexpr (local_epochs) {
            if(path == DispatchPath::ModeB_HostWalker && NTask > 1 && args.num_subgroups == 1) {iter_stopped = true;}
        }
    }

    /* Deferred Mode-D device finalize: all ranks finished Mode-B tail iterations (no peers
     * reading j-side state). Finalize Mode-D-converged slots directly into HBM P[]/CellP[],
     * then retire the kept iter_slot_* buffers unconditionally. */
    bool deferred_wb_failed = false;
    if(deferred_mode_d_device_wb) {
        const bool can_finalize_deferred = !iter_stopped
            && !mode_d_lease.stopped
            && (gizmo_controlled_stop_local_reason() == nullptr)
            && (drv.global_active_total == 0);
        if(can_finalize_deferred) {
            if constexpr (nlr_mode_d_iterates_on_device_v<Spec> && nlr_spec_has_device_iterative_writeback_v<Spec>) {
                nlr_mode_d_deferred_device_finalize<Spec>(drv, mode_d_lease, device_written, deferred_mode_d_has_local_tail);
            }
        }
        deferred_wb_failed = (mode_d_lease.stopped != 0);
        {
            NlrSplitPhase release_split(g_nlr_split.release_s, measure_mode_d);
            mode_d_lease.release();
        }
    }

    /* ===== Final apply_active_writeback (final-only) ===== */
    /* Fires once per active across all subgroups, on the final iteration's
     * accum (whether that iteration was Converged for that slot, or
     * max_iters terminated for everyone). The active_list semantics for
     * apply_active_writeback are the SUBGROUP'S full active_indices —
     * every active particle gets its converged result written back. */
    NlrSplitPhase host_wb_split(g_nlr_split.host_wb_s, measure_mode_d);
    bool all_sg_completed = !(iter_stopped || deferred_wb_failed || (drv.mode_d_lease && drv.mode_d_lease->stopped));
    bool any_host_wb_needed = false;
    if (all_sg_completed && !resident_writeback) {
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            const int n_total = args.subgroups[sg].num_active_local;
            if (n_total <= 0) continue;
            if (!device_written.empty()) {
                const auto first = device_written.begin() + drv.call_slot_base[sg];
                if (std::all_of(first, first + n_total, [](unsigned char state) {return state == 2;})) {continue;}
            }
            if (drv.accum_uvm[sg]) {any_host_wb_needed = true;}
            else {all_sg_completed = false;}
        }
    }
    if (any_host_wb_needed) {
        bool host_wb_ok = true;
        if constexpr (nlr_spec_has_prepare_host_writeback_v<Spec>) {
            host_wb_ok = Spec::prepare_host_writeback(drv.args, drv.args.num_active);
            if (!host_wb_ok) {all_sg_completed = false;}
        }
        if (host_wb_ok) {
        OTH_HOST_ACQ_IF((std::is_same_v<Spec, DensitySpec>));
        OTH_HOT_DEP_IF((std::is_same_v<Spec, DensitySpec>));
        for (int sg = 0; sg < args.num_subgroups; sg++) {
            const NlrSubgroup& sgr = args.subgroups[sg];
            const int n_total = sgr.num_active_local;
            if (n_total <= 0) continue;
            if (drv.accum_uvm[sg] == nullptr) {continue;}
            neighbor_loop_args sub = drv.args;
            sub.active_list = sgr.active_indices;
            sub.num_active  = n_total;
            auto writeback_one = [&](int slot) {
                if (!device_written.empty() && device_written[(size_t) (drv.call_slot_base[sg] + slot)] == 2) return;   /* written at the device iteration's end */
                int i = sgr.active_indices[slot];
                /* If Spec opts into the iterative-variant hook, route the
                 * converged radius + IterScratch through it. Specs that don't
                 * declare the iterative hook fall through to the original. */
                if constexpr (nlr_spec_has_apply_active_writeback_iterative_v<Spec>) {
                    Spec::apply_active_writeback_iterative(
                        sub, slot, i,
                        drv.accum_uvm[sg][slot],
                        drv.radii_uvm[sg][slot],
                        drv.scratch_uvm[sg][slot]);
                } else {
                    Spec::apply_active_writeback(sub, slot, i, drv.accum_uvm[sg][slot]);
                }
            };
            if constexpr (nlr_spec_writeback_writes_only_own_particle_v<Spec>) {
                const bool wb_par = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_total);
                (void) wb_par;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(wb_par)
#endif
                for (int slot = 0; slot < n_total; slot++) {writeback_one(slot);}
            } else {
                for (int slot = 0; slot < n_total; slot++) {writeback_one(slot);}
            }
        }
        }
    }


    if (args.completed_out != nullptr) {*args.completed_out = all_sg_completed;}
    host_wb_split.finish();
    if(measure_mode_d) {final_release_t0 = MPI_Wtime();}

    }  /* end inner scope: driver destructs HERE */

    if(path == DispatchPath::ModeD_DeviceFused) {mode_d_lease.release();}
    if(measure_mode_d) {
        const double now = MPI_Wtime();
        g_nlr_split.release_s += now - final_release_t0;
        g_nlr_split.writeback_s += now - writeback_t0;
    }
    /* Drain an agreed iteration stop or any rank-local deferred-writeback failure on every rank
     * after driver cleanup (both iter_stopped and mode_d_handed_off are rank-uniform),
     * before callers (e.g. density_finalize_post_runner) can read skipped writebacks. */
    if (iter_stopped || mode_d_handed_off) {
        gizmo_exit_bad_stop_if_requested("nlr:iter_stop");
    }

    /* ===== Mode B hard-corridor enforcement =====
     * Check AFTER final apply_active_writeback AND after driver destruction
     * so the invariant covers the FULL Mode B path including writeback hooks
     * and driver cleanup. Mode A paths legitimately advanced counters; skip
     * enforcement. */
    if (path == DispatchPath::ModeB_HostWalker) {
        const bool drift_violation = (g_global_drift_counter      != s_drift0);
        const bool ghost_violation = (g_ghost_import_counter      != s_ghost0);
        const bool arena_violation = (g_gpu_arena_acquire_counter != s_arena0);
        const bool np_violation    = (NumPart != s_np0);
        if (drift_violation || ghost_violation || arena_violation || np_violation) {
            int rank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            fprintf(stderr,
                "[NLR_ITER CORRIDOR ABORT rank=%d caller=%s path=mode_b] Mode B "
                "iterative path violated tiny-N corridor invariant during "
                "run_neighbor_loop_iterative. Counter deltas: drift=%llu "
                "ghost=%llu arena=%llu NumPart_pre=%d NumPart_post=%d\n",
                rank, Spec::loop_name,
                (unsigned long long)(g_global_drift_counter      - s_drift0),
                (unsigned long long)(g_ghost_import_counter      - s_ghost0),
                (unsigned long long)(g_gpu_arena_acquire_counter - s_arena0),
                s_np0, NumPart);
            fflush(stderr);
            /* one-shot self-check at iter-runner end (no loop); function returns next,
             * no intervening collective -- soft bad-stop + fall through, drains at the
             * next phase-boundary poll. */
            endrun(81213);
        }
    }
    /* Driver destructor frees per-subgroup UVM allocations on scope exit. */
}

/* ============================================================================
 * Explicit template instantiations — one per migrated caller.
 *
 * Forgetting an instantiation = clean linker error at the call site. Each
 * Spec must opt in here and is implicitly acknowledging its declared
 * Spec::sidx_cache_kind; cf. nlr_resolve_sidx_cache.
 *
 * ========================================================================== */

#ifdef SINK_PARTICLES
template void run_neighbor_loop<SinkEnv1Spec>(const neighbor_loop_args&);
template void run_neighbor_loop<SinkFeedSpec>(const neighbor_loop_args&);
template void run_neighbor_loop<SinkSwkSpec>(const neighbor_loop_args&);
#if defined(SINK_GRAVACCRETION) && (SINK_GRAVACCRETION == 0)
template void run_neighbor_loop<SinkEnv2Spec>(const neighbor_loop_args&);
#endif
#endif


/* AgsDensitySpec — first production iterative Spec consumer of the
 * runner + partition-by-subgroup + sticky-call-scope wakeup
 * traits. See gravity/ags_density_loop.{h,cc}. */
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
template void run_neighbor_loop_iterative<AgsDensitySpec>(const neighbor_loop_args_iterative&);
/* AgsForceSpec — single-pass-iterative-shaped Spec for
 * non-gas AGS force loop (max_iters=1, after_iter always Converged); uses
 * the iterative path so the multi-subgroup contract is available. See
 * gravity/ags_force_loop.{h,cc}. */
template void run_neighbor_loop_iterative<AgsForceSpec>(const neighbor_loop_args_iterative&);
/* The CBE corridor decides A/B for CBEGrad + AGSForce together, as AGSForce would. */
template NlrMode nlr_select_mode<AgsForceSpec>(long long, int, int);
template void nlr_import_union_ghosts<AgsForceSpec>(unsigned int, const std::vector<int>&,
                                                     const std::vector<double>&, double);
#endif

/* DensitySpec — hydro density runner port.
 * Single gas-only subgroup, no after_iter P/CellP writes,
 * uses apply_active_writeback_iterative for single-valued radius
 * channeling. See hydro/density_loop.{h,cc}. */
template void run_neighbor_loop_iterative<DensitySpec>(const neighbor_loop_args_iterative&);

/* MechFBSpec — mechanical-feedback runner port
 * (physics-complete pair kernel + full state-machine Spec
 * contract). 6-mode iterative state machine over loop_iteration
 * {-2,-1,0,1,2,3}; mode_a_rebuild_csr_every_iter=false preserves the legacy
 * 1-CSR-shared-across-6-modes optimization. Mode A multi-rank ghost-side
 * writes hit a Kokkos::abort; supporting them needs a custom MechFBGasDelta
 * ghost-writeback callback + lazy d_gas_iter, which are not implemented. See
 * galaxy_sf/mechfb_loop.{h,cc}. */
#ifdef GALSF_FB_MECHANICAL
template void run_neighbor_loop_iterative<MechFBSpec>(const neighbor_loop_args_iterative&);
#endif

/* ThermalFBSpec — thermal-feedback runner port.
 * Non-iterative scatter (Type-4 stars → gas neighbors); ActiveReduceOnly +
 * manifest-bundle ghost_writeback; sink_feed pattern. See
 * galaxy_sf/thermal_fb_loop.{h,cc}. The Spec definition is gated on
 * GALSF_FB_THERMAL in thermal_fb_loop.h, so the explicit instantiation must
 * sit inside the same #ifdef (non-thermal Configs would
 * otherwise hit an undefined type at this template instantiation site). */
#ifdef GALSF_FB_THERMAL
template void run_neighbor_loop<ThermalFBSpec>(const neighbor_loop_args&);
#endif

/* single-star gas collection: three one-way Specs over the new stars, evaluated where the donors live.
 * See galaxy_sf/sfr_collect_gas_loop.h. */
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
template void run_neighbor_loop<SscCountSpec>(const neighbor_loop_args&);
template void run_neighbor_loop<SscRequestSpec>(const neighbor_loop_args&);
template void run_neighbor_loop<SscGrantSpec>(const neighbor_loop_args&);
#endif

/* Cellcorrections corridor: CellcorrectionsSpec — first-pass
 * volume corrections (Volume_1 = sum_j Volume_0[j]^2 wk(r, h_j)).
 * NotIterative GasOnly Spec, no j-side writes, no ghost-writeback;
 * first corridor consumer in the chain. See
 * hydro/cellcorrections_loop.{h,cc}. */
#ifdef HYDRO_VOLUME_CORRECTIONS
template void run_neighbor_loop<CellcorrectionsSpec>(const neighbor_loop_args&);
#endif

/* GradientsSpec — runner port of the legacy `gradient_evaluate_gpu`
 * walker. Broad active list (Type==0 && Mass>0) matching the legacy GPU
 * walker; narrow GasGrad_isactive filter stays at the neighbor side inside
 * gradient_accumulate_neighbor. Symmetric gas-gas topology — hydro
 * corridor consumer (after CellcorrectionsSpec, before HydroForceSpec).
 * See hydro/gradients_loop.{h,cc}. */
template void run_neighbor_loop<GradientsSpec>(const neighbor_loop_args&);

#ifdef MHD_CONSTRAINED_GRADIENT
/* GradientsIterSpec — slim variant for the constrained-gradient iterations
 * (grad_iter>0). Accumulates the slim GasGraddata_out_iter_ (FaceDotB +
 * MIDPOINT PhiGrad) instead of the full GasGraddata_out_. Gated with the same
 * #ifdef that gates the Spec definition (guard the instantiation with the
 * Spec's own gate to avoid an undefined type in non-MHD builds). See
 * hydro/gradients_loop.{h,cc}. */
template void run_neighbor_loop<GradientsIterSpec>(const neighbor_loop_args&);
#endif

#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
/* TransportGradientsSpec — the transported-fields-only gradient pass the
 * transport sub-steps run before each sub-step, on their shared list. See
 * hydro/gradients_loop.{h,cc}. */
template void run_neighbor_loop<TransportGradientsSpec>(const neighbor_loop_args&);
#endif

/* HydroForceSpec — runner port of the legacy `hydro_evaluate_gpu` walker.
 * Final hydro-corridor consumer (after CellcorrectionsSpec and
 * GradientsSpec). uses_ghost_writeback=true with a snapshot-diff bundle
 * (PARTICLE_MAX(wakeup) + MFV GAS_ADD(dMass)) for Mode A imported-ghost
 * lifecycle; Mode B direct-owner-rank j-writes via request-driven P2P.
 * See hydro/hydro_force_loop.{h,cc}. */
template void run_neighbor_loop<HydroForceSpec>(const neighbor_loop_args&);

/* RadFBRPSpec — local radiation-pressure winds.
 * Iterative 2-pass (iter 0 wt_sum aggregation; iter 1 kick application).
 * Ghost-writeback bundle with PARTICLE_ADD_VEC3 + new GAS_ADD_VEC3 ops.
 * iter-gating via Aux::iter_index (set in reset_per_iter_device_context);
 * inter-iter wt_sum staged through IterScratch by after_iter_global. See
 * galaxy_sf/radfb_rp_loop.{h,cc}. */
#ifdef GALSF_FB_FIRE_RT_LOCALRP
template void run_neighbor_loop_iterative<RadFBRPSpec>(const neighbor_loop_args_iterative&);
#endif
/* StellaRadpSpec: radiation pressure of single stars, three passes (weights, Sum|q|, kicks); galaxy_sf/stella_radpressure_loop.h */
#ifdef GALSF_RESOLVEDISM_RADPRESSURE
template void run_neighbor_loop_iterative<StellaRadpSpec>(const neighbor_loop_args_iterative&);
#endif

/* DMDispersionSpec — DM velocity dispersion runner port.
 * Gas actives (Type==0) iterate bisection on KernelRadiusDM to enclose
 * 64±48 DM (Type==1) neighbors; accumulates unweighted Vel sums for dispersion.
 * ActiveReduceOnly + SidxCacheKind::None (DM tbm matches neither GasOnly nor
 * AllTypes cache). apply_active_writeback_iterative + Aux finalize pattern
 * mirrors DensitySpec exactly. See galaxy_sf/dm_dispersion_loop.{h,cc}. */
#ifdef DM_DISPERSION_LOOP_ACTIVE
template void run_neighbor_loop_iterative<DMDispersionSpec>(const neighbor_loop_args_iterative&);
#endif

/* CBE gradients corrective architecture pivot
 * (sidm/cbe_integrator_gradients.{h,cc}). CBEGradSpec is non-iterative
 * (paralleling DMGradSpec); the two passes (raw LSQ then pairwise BJ-style
 * conservative limiter) are orchestrated by CBEGrad_gradient_calc() at the
 * toplevel via Aux::loop_iteration. Persistent storage on
 * P[i].Gradients_CBE_basis_moments; standard P[] ghost transport carries
 * gradients across ranks (no scratch, no custom Alltoallv). */
#if (defined(CBE_INTEGRATOR_OWN_MESH) || defined(CBE_INTEGRATOR_RAD_OWN_MESH)) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
#ifdef CBE_INTEGRATOR_OWN_MESH
template void run_neighbor_loop<CBEGradSpec>(const neighbor_loop_args&);
#endif
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
template void run_neighbor_loop<CBERadGradSpec>(const neighbor_loop_args&);
#endif
#endif
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
template void run_neighbor_loop<CbeRadAmbientGatherSpec>(const neighbor_loop_args&);
template void run_neighbor_loop<CbeRadGasReturnSpec>(const neighbor_loop_args&);
#ifdef RT_SOURCE_INJECTION
template void run_neighbor_loop<CbeRadSourceNormSpec>(const neighbor_loop_args&);
#endif
#endif
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
template void run_neighbor_loop<CbeGasGradLimitSpec>(const neighbor_loop_args&);
#endif

/* RtSrcInjectionSpec — radiation source
 * injection runner port. Non-iterative scatter (non-gas sources → gas); the
 * toplevel builds the active list directly (Aux::host_locals) so
 * nlr_build_active_list is not used. SYMMETRIC search matches the legacy GPU
 * evaluator (correctness-required under RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION).
 * Ghost-writeback bundle uses three new generic ops (GAS_ADD_ARRAY,
 * GAS_ADD_2D, GAS_ADD_VEC3_ARRAY); GRAIN_RDI_TESTPROBLEM boundary condition
 * is imposed by an owner-local post-runner fixup in
 * radiation/rt_source_injection.cc (not inside the pair kernel). See
 * radiation/rt_source_injection_loop.{h,cc}. */
#ifdef RT_SOURCE_INJECTION
template void run_neighbor_loop<RtSrcInjectionSpec>(const neighbor_loop_args&);
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
template void run_neighbor_loop<RtSrcInjectionOnewaySpec>(const neighbor_loop_args&);
#endif
#endif

/* difffilter: DiffFilterSpec + DynDiffSpec — TURB_DIFF_DYNAMIC
 * velocity-smoothing + dynamic-Smagorinsky loops. Non-iterative,
 * scaled-symmetric gas-gas (symmetric_neighbor_radius_scale = TurbDynamicDiffFac),
 * pure i-side reduce. See turb/difffilter_loop.{h,cc}. */
#ifdef TURB_DIFF_DYNAMIC
template void run_neighbor_loop<DiffFilterSpec>(const neighbor_loop_args&);
template void run_neighbor_loop<DynDiffSpec>(const neighbor_loop_args&);
#endif

/* dm_fuzzy: DMGradSpec — DM_FUZZY higher-order density-gradient
 * estimator. Non-iterative, one-way DM->DM, fixed radius P[i].AGS_KernelRadius,
 * pure i-side reduce. The toplevel DMGrad_gradient_calc issues one call per
 * (gradient-pass, bm group) with args.neighbor_type_mask_override = bm. See
 * sidm/dm_fuzzy_loop.{h,cc}. */
#ifdef DM_FUZZY
template void run_neighbor_loop<DMGradSpec>(const neighbor_loop_args&);
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION_PER_DIRECTION /* one-way star -> gas: i-side reduce; the second also marks the cells */
template void run_neighbor_loop<PiHistSpec>(const neighbor_loop_args&);
template void run_neighbor_loop<PiMarkSpec>(const neighbor_loop_args&);
#endif

/* grain_physics: GrainBackrxSpec + GrainRTGasSpec + GrainRTGrainSpec.
 * Three independent non-iterative Specs for the grain_physics neighbor loops
 * (grain→gas backreaction with ghost writeback; gas→grain
 * RT opacity, pure i-side; grain→gas radiation acceleration,
 * pure i-side). Replaces grain_backrx_evaluate_gpu +
 * interpolate_fluxes_opacities_gasgrains_evaluate_gpu in
 * solids/grain_physics_gpu.cc (retired in cleanup commit). See
 * solids/grain_physics_loop.{h,cc}. */
#if defined(DO_FLUID_ALTSPECIES_DRAG_CALCULATION) && defined(GRAIN_BACKREACTION)
template void run_neighbor_loop<GrainBackrxSpec>(const neighbor_loop_args&);
#endif
#if defined(DO_FLUID_ALTSPECIES_DRAG_CALCULATION) && defined(RT_OPACITY_FROM_EXPLICIT_GRAINS)
template void run_neighbor_loop<GrainRTGasSpec>(const neighbor_loop_args&);
template void run_neighbor_loop<GrainRTGrainSpec>(const neighbor_loop_args&);
#endif

