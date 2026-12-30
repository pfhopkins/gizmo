/* mechfb_loop.cc — MechFBSpec method bodies + toplevel-facing helpers
 * for the runner-template port of mechanical_fb_evaluate_gpu.
 *
 * Full Spec contract: real host methods, state-machine plumbing,
 * ghost_writeback bundle; real mech_fb_local_fill / mech_fb_apply_aws_out
 * / mech_fb_apply_source_mass_out (promoted from `static` when the
 * legacy mechanical_fb_gpu.cc evaluator still existed; now the sole SSOT
 * for these helpers);
 * real reset_per_iter_device_context (repack + mode-machine advance).
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"       /* get_particle_feedback_timestep_in_physical, for the event draws */
#include "../core/timestep_control.h"         /* step_borrow_active_device */
#if defined(GRAVTREE_SOURCE_LAZY_SUPPORTED)
#define GRAVTREE_SOURCE_DEVICE_TU             /* device-callable stellar-evolution cores ... */
#define MECHFB_EVENTRATES_TU                  /* ... and the event-draw cores (mechfb_eventrates_device) */
#include "stellar_evolution_functions.h"
#undef MECHFB_EVENTRATES_TU
#undef GRAVTREE_SOURCE_DEVICE_TU
#endif
#include "../declarations/gpu_error_check.h"
#include "../mesh/kernel.h"                    /* kernel_main / kernel_hinv referenced inline by mechanical_fb_functions.h */
#include "../mesh/neighbor_loop_runner.h"
#include "../mesh/ghost_writeback.h"
#include "../mesh/ghost_symlist_lifecycle.h"   /* gizmo_ghost_safety_factor() */
#include "galsf_gpu_decls.h"
#include "mechfb_loop.h"

#ifdef GALSF_FB_MECHANICAL

int addFB_evaluate_active_check(int i, int fb_loop_iteration);
static struct MechFBTouchedList mechfb_get_persistent_home_touched(void);

/* ============================================================================
 * mechfb_compute_num_modes — picks 3/4/5/6 modes per FIRE config.
 * Mirrors the per-mode dispatch count of the retired legacy evaluator.
 * ========================================================================== */
int mechfb_compute_num_modes(void) {
    int num_modes = 3;
#if defined(GALSF_FB_FIRE_STELLAREVOLUTION) || defined(GALSF_RESOLVEDISM_MASS_RETURN_EVENTS)
    num_modes = 4;
#if defined(GALSF_FB_FIRE_RPROCESS)
    num_modes = 5;
#endif
#if defined(GALSF_FB_FIRE_AGE_TRACERS)
    num_modes = 6;
#endif
#endif
    return num_modes;
}

/* ============================================================================
 * mechfb_populate_aux_initial — fill Aux from caller-provided pointers.
 * Called from mechanical_fb_calc_toplevel before run_neighbor_loop_iterative.
 * ========================================================================== */
void mechfb_populate_aux_initial(MechFBSpec::Aux& aux,
                                 struct MechFBGasDelta *LocalGasMechFBInfoTemp,
                                 int num_local_gas,
                                 const int *active_modes,
                                 int num_active_modes) {
    const int modes_canonical[6] = {-2, -1, 0, 1, 2, 3};
    if (active_modes && num_active_modes > 0 && num_active_modes <= 6) {
        aux.num_modes = num_active_modes;
        for (int k = 0; k < num_active_modes; ++k) aux.modes[k] = active_modes[k];
        for (int k = num_active_modes; k < 6; ++k) aux.modes[k] = 0;
    } else {
        aux.num_modes = mechfb_compute_num_modes();
        for (int k = 0; k < 6; ++k) aux.modes[k] = modes_canonical[k];
    }
    aux.mode_idx = 0;
    aux.LocalGasMechFBInfoTemp = LocalGasMechFBInfoTemp;
    aux.num_local_gas          = num_local_gas;
    aux.num_local_particles    = ghost_get_num_local();
    aux.d_gas_iter             = nullptr;
    aux.n_ghost_alloc          = 0;
    aux.home_touched           = mechfb_get_persistent_home_touched();
    aux.ghost_touched          = {nullptr, nullptr, 0};
    aux.used_device_path       = 0;
    aux.wb_open                = 0;
    aux.wb_open_num_ghosts     = 0;
    aux.wb_open_pool_epoch     = 0ULL;
}

/* ============================================================================
 * Public mech_fb_* helpers — promoted from `static` when the
 * legacy mechanical_fb_gpu.cc evaluator still existed; now the sole source
 * of truth, used only by the MechFBSpec runner-port.
 * ========================================================================== */

void mech_fb_local_fill(int i, int loop_iteration, struct MechFBLocalIn *loc) {
    struct addFB_evaluate_data_in_ fb;
    fb.Pos = P[i].Pos;
    fb.Vel = P[i].Vel;
    double heff = P[i].KernelRadius / (double)P[i].NumNgb;
    fb.V_i = heff * heff * heff;
    fb.KernelRadius = P[i].KernelRadius;
#ifdef METALS
    for (int k = 0; k < NUM_METAL_SPECIES; ++k) fb.yields[k] = 0.0;
#endif
    for (int k = 0; k < AREA_WEIGHTED_SUM_ELEMENTS; ++k) fb.Area_weighted_sum[k] = P[i].Area_weighted_sum[k];
    fb.Msne = 0; fb.unit_mom_SNe = 0; fb.SNe_v_ejecta = 0;

    if ((P[i].DensityAroundParticle > 0) && (P[i].Mass > 0)) {
        if (loop_iteration < 0) {
            fb.Msne = P[i].Mass;
            if (loop_iteration == -1) {
                /* this pass builds the mass-loading weights 1/(1 + w Msne/m_j), so it needs the ejecta mass the
                 * coupling pass will use: SNe if any this step, else stellar mass loss. A star with both shares
                 * these weights between them; separate ones would cost a neighbour pass per channel. */
                int channel = 0;
#if defined(GALSF_FB_FIRE_STELLAREVOLUTION) || defined(GALSF_RESOLVEDISM_MASS_RETURN_EVENTS)
                channel = (P[i].SNe_ThisTimeStep > 0) ? 0 : ((P[i].MassReturn_ThisTimeStep > 0) ? 1 : -1);
#endif
                if (channel >= 0) {
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
                    const MyFloat unspawned_before = P[i].unspawned_wind_mass; /* the SN routine books the spawned fraction; the coupling pass does that */
                    const MyFloat unspawned_snia_before = P[i].unspawned_snia_mass;
#endif
                    particle2in_addFB_fromstars(&fb, i, channel);
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
                    P[i].unspawned_wind_mass = unspawned_before;
                    P[i].unspawned_snia_mass = unspawned_snia_before;
#endif
                    if (fb.Msne <= 0) {fb.Msne = P[i].Mass;}
                }
            }
            fb.unit_mom_SNe = 1.0e-4;
            fb.SNe_v_ejecta = 1.0e-4;
        } else {
            particle2in_addFB_fromstars(&fb, i, loop_iteration);
            fb.unit_mom_SNe = fb.Msne * fb.SNe_v_ejecta;
        }
    }

    loc->Pos = fb.Pos;
    loc->Vel = fb.Vel;
    loc->Msne = fb.Msne;
    loc->KernelRadius = fb.KernelRadius;
    loc->V_i = fb.V_i;
    loc->SNe_v_ejecta = fb.SNe_v_ejecta;
#ifdef GALSF_RESOLVEDISM_TYPE_IA
    loc->m_ia_convert = (loop_iteration == 0 && fb.Msne > 0) ? single_star_type_ia_converted_gas(i) : 0;
#endif
    loc->TimeBin = P[i].TimeBin;  /* source TimeBin -- for downstream wakeup-mark encoding */
    for (int k = 0; k < AREA_WEIGHTED_SUM_ELEMENTS; ++k) loc->Area_weighted_sum[k] = fb.Area_weighted_sum[k];
#ifdef METALS
    for (int k = 0; k < NUM_METAL_SPECIES; ++k) loc->yields[k] = fb.yields[k];
#endif
}

void mech_fb_apply_aws_out(const struct MechFBOut *out, int i, int loop_iteration) {
    if (P[i].Mass <= 0) return;
    int kmin = 0, kmax = 7;
    if (loop_iteration == -1) { kmin = 7; kmax = AREA_WEIGHTED_SUM_ELEMENTS; }
    for (int k = kmin; k < kmax; ++k) P[i].Area_weighted_sum[k] = out->Area_weighted_sum[k];
}

void mech_fb_apply_source_mass_out(struct particle_data *P_arr,
                                    struct gas_cell_data *CellP_arr,
                                    int i, MyFloat M_coupled) {
    if (P_arr[i].Mass <= 0) return;
    for (int k = 0; k < 3; ++k) P_arr[i].dp[k] -= M_coupled * P_arr[i].Vel[k];
    P_arr[i].Mass -= M_coupled;
    if (P_arr[i].Mass < 0 || P_arr[i].Mass != P_arr[i].Mass) P_arr[i].Mass = 0;
    if (P_arr[i].Type == 0) CellP_arr[i].Mass = P_arr[i].Mass;
#ifdef SINGLE_STAR_FB_WINDS
    P_arr[i].Sink_Mass -= M_coupled;
    if (P_arr[i].Sink_Mass < 0 || P_arr[i].Sink_Mass != P_arr[i].Sink_Mass) P_arr[i].Sink_Mass = 0;
#endif
}

/* ============================================================================
 * Spec method bodies
 * ========================================================================== */

/* is_active — host-side superset active check.
 *
 * CONTRACT: addFB_evaluate_active_check(i, fb_iter)
 * with `fb_iter < 0` is the single canonical "any compiled mechfb mode is
 * active for this source" predicate. The body's per-event branches all
 * accept `fb_loop_iteration < 0` as a wildcard, so this returns true iff at
 * least one of the per-mode active flags would be set for some mode in the
 * compiled mode set. This is the SAME shortcut mechanical_fb.cc uses to
 * build the superset active list (line 253, 268) — keep both call sites in
 * sync; do not replace one with a per-mode loop without updating the other. */
bool MechFBSpec::is_active(int particle_index) {
    return addFB_evaluate_active_check(particle_index, -2) != 0;
}

bool MechFBSpec::is_active_for_iter(const neighbor_loop_args_iterative& args,
                                    int particle_index, int iter_index) {
    const auto *aux = static_cast<const Aux*>(args.aux);
    if (!aux || iter_index < 0 || iter_index >= aux->num_modes) { return true; }
    return addFB_evaluate_active_check(particle_index, aux->modes[iter_index]) != 0;
}

/* search_radius — per-active radius. Mirrors the retired legacy evaluator's
 * `nl_radii[aa] = (double)P[ii].KernelRadius`. The runner uses the radius
 * to drive Mode A CSR construction + Mode B walk extents; mechfb is not
 * radius-iterative so this value is constant across iters. */
double MechFBSpec::search_radius(const neighbor_loop_args& args,
                                 int /*active_slot*/, int i) {
    return (double)args.P[i].KernelRadius;
}

/* populate_call_scalars — immutable per-call scalars (NlrCommonScalars + a
 * few mechfb-specific All.* snapshots). Reads `All` via nlr_host_all_ptr()
 * per the canonical-accessor rule (feedback_all_dev_trap_host_side.md). */
/* Shared builder for MechFBCallScalars. Used by
 * MechFBSpec::populate_call_scalars so cosmology / unit-factor / CR-rigidity
 * values are read from the canonical host All via nlr_host_all_ptr() — no
 * bare All.* inside the kernel-callable helpers. */
void mechfb_fill_call_scalars(struct MechFBCallScalars *scalars) {
    if (!scalars) return;
    const struct global_data_all_processes *host_all = nlr_host_all_ptr();
    scalars->common = nlr_common_scalars_from_all();

    /* Precomputed unit factors — replace UNIT_*_IN_* macro reads (which
     * expand to bare All.* and would bind to the per-TU All_dev mirror
     * inside a GPU TU). Derived directly from host_all->Unit* / HubbleParam
     * via the same arithmetic as declarations/constants.h:115-137. */
    const double unit_length_in_cgs = host_all->UnitLength_in_cm / host_all->HubbleParam;
    const double unit_mass_in_cgs   = host_all->UnitMass_in_g    / host_all->HubbleParam;
    const double unit_vel_in_cgs    = host_all->UnitVelocity_in_cm_per_s;
    const double unit_density_in_cgs = unit_mass_in_cgs /
                                        (unit_length_in_cgs * unit_length_in_cgs * unit_length_in_cgs);
    scalars->unit_length_in_kpc    = unit_length_in_cgs / 3.085678e21;
    scalars->unit_density_in_NHcgs = unit_density_in_cgs / PROTONMASS_CGS;
    scalars->unit_energy_in_cgs    = unit_mass_in_cgs * unit_vel_in_cgs * unit_vel_in_cgs;
    scalars->unit_mass_in_solar    = unit_mass_in_cgs / SOLAR_MASS_CGS;
    scalars->unit_vel_in_kms       = unit_vel_in_cgs / 1.0e5;

#ifdef METALS
    scalars->SolarAbundances0 = host_all->SolarAbundances[0];
#endif
#if defined(CR_DYNAMICAL_INJECTION_IN_SNE)
    /* Gate must match the struct field gate in mechanical_fb_functions.h:46
     * and the upstream All.CosmicRay_SNeFraction gate in
     * global_data_all_struct.h:408 (defined under
     * COSMIC_RAY_FLUID || COSMIC_RAY_SUBGRID_LEBRON). */
    scalars->CosmicRay_SNeFraction = host_all->CosmicRay_SNeFraction;
#endif
#if defined(COSMIC_RAY_FLUID) && defined(GALSF_FB_FIRE_STELLAREVOLUTION) && defined(CRFLUID_EVOLVE_SPECTRUM)
    for (int k = 0; k < N_CR_PARTICLE_BINS; ++k) {
        scalars->CR_global_min_rigidity_in_bin   [k] = host_all->CR_global_min_rigidity_in_bin   [k];
        scalars->CR_global_max_rigidity_in_bin   [k] = host_all->CR_global_max_rigidity_in_bin   [k];
        scalars->CR_global_rigidity_at_bin_center[k] = host_all->CR_global_rigidity_at_bin_center[k];
    }
#endif
#ifdef SINK_WIND_SPAWN
    scalars->SpawnedWindCellID = host_all->SpawnedWindCellID;
#endif
}

MechFBSpec::CallScalars MechFBSpec::populate_call_scalars(
        const neighbor_loop_args& /*args*/) {
    CallScalars scalars;
    mechfb_fill_call_scalars(&scalars);
    return scalars;
}

/* populate_device_context — allocate SharedSpace per_active_local + bind
 * Aux-owned LocalGasMechFBInfoTemp into ctx. d_gas_iter stays nullptr at
 * single-rank scope: Mode A multi-rank ghost-side writes are
 * guarded by pair_kernel's loud abort (see the abort in
 * mechfb_loop.h). Initial loop_iteration/mode_idx values are set here AND
 * overwritten by reset_per_iter_device_context BEFORE iter 0 — the
 * duplication is intentional belt-and-suspenders. */
/* Static backstops: Mode B (ctx.host_only == 1) must stay host-only and Mode D
 * must remain disabled while discrete GPUs back s_mechfb_gas_delta with plain host
 * memory. Both hold because MechFBSpec defines bind_active_to_eval_context and keeps
 * modeb_omp_work_per_active < 64. */
static_assert(nlr_spec_has_bind_active_to_eval_context_v<MechFBSpec>,
              "MechFBSpec must retain bind_active_to_eval_context so Mode B stays host-only and Mode D stays off");
static_assert(MechFBSpec::modeb_omp_work_per_active < 64,
              "Mode B must remain host-only while discrete GPUs back s_mechfb_gas_delta with plain host memory");

static inline bool mechfb_use_discrete_dev_plane(void) {
    return !gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent();
}

struct MechFBIndexedDelta {
    int idx;
    struct MechFBGasDelta delta;
};
static_assert(std::is_trivially_copyable<MechFBIndexedDelta>::value,
              "MechFBIndexedDelta must be trivially copyable for device compaction");

/* Persistent grow-only staging buffers for MechFBSpec so repeated steps do not
 * thrash allocations and full-buffer zero kernels.
 * On discrete non-coherent GPUs, Mode A keeps ALL deposit/touched/local buffers
 * in DeviceSpace HBM (zero HIPManagedSpace HMM page-fault storms) and compacts
 * only touched entries D2H while re-zeroing device slabs in-place; Mode B and
 * host drain use plain host memory. Coherent APUs and CPU OpenMP retain the
 * existing SharedSpace / host-only paths.
 * Invariant: persistent gas-delta / ghost-delta buffers are all-zero between calls.
 * Released before Kokkos::finalize() via mechfb_release_touched_tracker(). */
static const size_t          MECHFB_LOCAL_RETAIN_MAX_BYTES = 16ULL * 1024ULL * 1024ULL;
static const size_t          MECHFB_PACK_RETAIN_MAX_BYTES  = 16ULL * 1024ULL * 1024ULL;
static struct MechFBLocalIn *s_mechfb_local_in = nullptr;
static int                   s_mechfb_local_in_cap = 0;
static struct MechFBLocalIn *s_mechfb_local_in_host = nullptr;
static int                   s_mechfb_local_in_host_cap = 0;
static struct MechFBGasDelta *s_mechfb_d_gas_iter = nullptr;
static int                   s_mechfb_d_gas_iter_cap = 0;
static struct MechFBTouchedList s_mechfb_ghost_touched{nullptr, nullptr, 0};

/* Discrete-GPU DeviceSpace Mode-A deposit plane (never dereferenced on host). */
static struct MechFBGasDelta   *s_mechfb_gas_delta_dev = nullptr;
static int                      s_mechfb_gas_delta_dev_cap = 0;
static struct MechFBTouchedList s_mechfb_home_touched_dev{nullptr, nullptr, 0};
static struct MechFBGasDelta   *s_mechfb_d_gas_iter_dev = nullptr;
static int                      s_mechfb_d_gas_iter_dev_cap = 0;
static struct MechFBTouchedList s_mechfb_ghost_touched_dev{nullptr, nullptr, 0};
static struct MechFBLocalIn    *s_mechfb_local_in_dev = nullptr;
static int                      s_mechfb_local_in_dev_cap = 0;
static struct MechFBLocalIn    *s_mechfb_local_in_pin = nullptr;
static int                      s_mechfb_local_in_pin_cap = 0;
static MechFBIndexedDelta      *s_mechfb_pack_dev = nullptr;
static int                      s_mechfb_pack_dev_cap = 0;
static int                     *s_mechfb_hdr_pin = nullptr; /* [0]=home_cnt,[1]=home_ovf,[2]=ghost_cnt,[3]=ghost_ovf */
static bool                     s_mechfb_modea_dev_active = false;
static int                      s_mechfb_modea_dev_num_local_gas = 0;
static int                      s_mechfb_modea_dev_num_ghosts = 0;
static bool                     s_mechfb_modea_dev_ghosts_drained = false;

static struct MechFBGasDelta   *s_mechfb_gas_delta = nullptr;
static int                      s_mechfb_gas_delta_cap = 0;
static bool                     s_mechfb_gas_delta_is_host = false;
static struct MechFBTouchedList s_mechfb_home_touched{nullptr, nullptr, 0};
static bool                     s_mechfb_home_touched_is_host = false;

static inline int mechfb_touched_usable(const struct MechFBTouchedList &tl) {
    return (tl.indices != nullptr && tl.cap > 0 && tl.count != nullptr && tl.count[1] == 0);
}

static void mechfb_host_clear_applied_home_deltas(void);
static void mechfb_dev_trim_oversized_transient(void);
static bool mechfb_dev_ensure_home_plane(int n_gas);
static bool mechfb_dev_ensure_local_in(int n_act);
static bool mechfb_dev_ensure_ghost_plane(int num_ghosts_now);
static bool mechfb_dev_zero_touched_hdr(int *d_cnt, int *h_pin_pair);
static bool mechfb_dev_read_touched_hdr(const int *d_cnt, int *h_pin_pair);
static bool mechfb_dev_compact_and_zero(struct MechFBGasDelta *d_buf, int buf_len,
                                        struct MechFBTouchedList &d_tl, int *h_hdr,
                                        std::vector<MechFBIndexedDelta> &host_out,
                                        bool want_host_out,
                                        bool hdr_already_read = false);

namespace mechfb_writeback_detail {
KOKKOS_INLINE_FUNCTION static void mechfb_gas_delta_add(struct MechFBGasDelta *dst, const struct MechFBGasDelta *src);
static void cleanup_abandoned_writeback(void);
static void release_touched_flags(void);
}

void MechFBSpec::populate_device_context(const neighbor_loop_args& args,
                                          DeviceContext& ctx) {
    auto *aux = static_cast<Aux*>(args.aux);

    s_mechfb_modea_dev_active = false;
    s_mechfb_modea_dev_num_local_gas = 0;
    s_mechfb_modea_dev_num_ghosts = 0;
    s_mechfb_modea_dev_ghosts_drained = false;

    ctx.mode_idx        = aux ? aux->mode_idx : 0;
    ctx.loop_iteration  = (aux && aux->num_modes > 0) ? aux->modes[ctx.mode_idx] : -2;
    ctx.num_modes       = aux ? aux->num_modes : 3;
    ctx.num_local_gas        = aux ? aux->num_local_gas        : 0;
    ctx.num_local_particles  = aux ? aux->num_local_particles  : 0;
    ctx.n_ghost_alloc        = aux ? aux->n_ghost_alloc        : 0;
    ctx.LocalGasMechFBInfoTemp = aux ? aux->LocalGasMechFBInfoTemp : nullptr;
    ctx.d_gas_iter      = aux ? aux->d_gas_iter : nullptr;
    ctx.home_touched    = aux ? aux->home_touched : MechFBTouchedList{nullptr, nullptr, 0};
    ctx.ghost_touched   = aux ? aux->ghost_touched : MechFBTouchedList{nullptr, nullptr, 0};
    if (aux && !ctx.host_only) { aux->used_device_path = 1; }

    const int N = args.num_active;
    ctx.per_active_local = nullptr;

    /* Discrete GPU Mode A: keep ALL deposit, touched, ghost, and per-active
     * staging buffers in pure DeviceSpace HBM (zero HIPManagedSpace faults). */
    if (!ctx.host_only && mechfb_use_discrete_dev_plane()) {
        const int n_gas = aux ? aux->num_local_gas : 0;
        if (!mechfb_dev_ensure_home_plane(n_gas)
            || !mechfb_dev_ensure_local_in(N)
            || !mechfb_dev_zero_touched_hdr(s_mechfb_home_touched_dev.count, s_mechfb_hdr_pin)) {
            ctx.populate_failed = 1;
            gizmo_request_controlled_stop(7731,
                "mechanical feedback: could not allocate device-HBM deposit buffers; "
                "no feedback is deposited",
                __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        ctx.LocalGasMechFBInfoTemp = s_mechfb_gas_delta_dev;
        ctx.home_touched           = s_mechfb_home_touched_dev;
        ctx.per_active_local       = (N > 0) ? s_mechfb_local_in_dev : nullptr;
        ctx.d_gas_iter             = nullptr;
        ctx.n_ghost_alloc          = 0;
        ctx.ghost_touched          = {nullptr, nullptr, 0};
        s_mechfb_modea_dev_active        = true;
        s_mechfb_modea_dev_num_local_gas = n_gas;
        return;
    }

    if (N > 0) {
        const size_t need_bytes = (size_t) N * sizeof(MechFBLocalIn);
        MechFBLocalIn *uvm = nullptr;
        if (ctx.host_only) {
            if (N > s_mechfb_local_in_host_cap || !s_mechfb_local_in_host) {
                delete[] s_mechfb_local_in_host;
                s_mechfb_local_in_host = new (std::nothrow) MechFBLocalIn[N];
                s_mechfb_local_in_host_cap = s_mechfb_local_in_host ? N : 0;
            }
            uvm = s_mechfb_local_in_host;
        } else if (need_bytes <= MECHFB_LOCAL_RETAIN_MAX_BYTES) {
            if (N > s_mechfb_local_in_cap || !s_mechfb_local_in) {
                if (s_mechfb_local_in) {
                    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_local_in);
                    s_mechfb_local_in = nullptr;
                    s_mechfb_local_in_cap = 0;
                }
                const int max_retain = (int)(MECHFB_LOCAL_RETAIN_MAX_BYTES / sizeof(MechFBLocalIn));
                int new_cap = (N < 256) ? 256 : N;
                if (new_cap > max_retain) {new_cap = N;}
                uvm = (MechFBLocalIn *) gizmo_gpu_alloc_shared((size_t) new_cap * sizeof(MechFBLocalIn), NULL);
                if (!uvm && new_cap > N) {
                    new_cap = N;
                    uvm = (MechFBLocalIn *) gizmo_gpu_alloc_shared(need_bytes, NULL);
                }
                if (uvm) {
                    s_mechfb_local_in = uvm;
                    s_mechfb_local_in_cap = new_cap;
                }
            } else {
                uvm = s_mechfb_local_in;
            }
        } else {
            uvm = (MechFBLocalIn *) gizmo_gpu_alloc_shared(need_bytes, NULL);
        }
        if (!uvm) {
            ctx.populate_failed = 1;
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "mechanical feedback: could not stage %d active sources (%.1f MB); "
                     "no feedback is deposited",
                     N, (double) need_bytes / (1024.0 * 1024.0));
            gizmo_request_controlled_stop(7731, msg, __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        ctx.per_active_local = uvm;
    }
}

/* cleanup_device_context — drains Mode-A device home deltas into the plain-host
 * buffer before verify_and_assign_local_mechfb_integrals() runs, guarantees all
 * persistent device/shared buffers are left zeroed, and never throws (called
 * from NlrDeviceContextCleanupGuard's RAII destructor). */
void MechFBSpec::cleanup_device_context(const neighbor_loop_args& args,
                                         DeviceContext& ctx) {
    auto *aux = static_cast<Aux*>(args.aux);

    if (s_mechfb_modea_dev_active) {
        const bool stop_pending = (gizmo_controlled_stop_local_reason() != NULL) || (ctx.populate_failed != 0);
        bool drain_ok = !stop_pending;
        std::vector<MechFBIndexedDelta> home_compact;
        try {
            Kokkos::DefaultExecutionSpace().fence("mechfb_dev_cleanup");
            if (!s_mechfb_modea_dev_ghosts_drained && s_mechfb_d_gas_iter_dev && s_mechfb_modea_dev_num_ghosts > 0) {
                std::vector<MechFBIndexedDelta> unused_ghost;
                (void) mechfb_dev_compact_and_zero(s_mechfb_d_gas_iter_dev, s_mechfb_modea_dev_num_ghosts,
                                                   s_mechfb_ghost_touched_dev, s_mechfb_hdr_pin + 2,
                                                   unused_ghost, /*want_host_out=*/false);
            }
            if (s_mechfb_gas_delta_dev && s_mechfb_modea_dev_num_local_gas > 0) {
                if (!mechfb_dev_compact_and_zero(s_mechfb_gas_delta_dev, s_mechfb_modea_dev_num_local_gas,
                                                 s_mechfb_home_touched_dev, s_mechfb_hdr_pin,
                                                 home_compact, /*want_host_out=*/!stop_pending)) {
                    drain_ok = false;
                }
            }
        } catch (...) {
            drain_ok = false;
            try { Kokkos::DefaultExecutionSpace().fence("mechfb_dev_cleanup_err"); }
            catch (...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "MechFBSpec::cleanup_device_context: recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        if (drain_ok && !home_compact.empty() && s_mechfb_gas_delta) {
            for (const auto &entry : home_compact) {
                const int j = entry.idx;
                if (j < 0 || j >= s_mechfb_gas_delta_cap || entry.delta.N_injected <= 0) { continue; }
                const int was_zero = (s_mechfb_gas_delta[j].N_injected == 0);
                mechfb_writeback_detail::mechfb_gas_delta_add(&s_mechfb_gas_delta[j], &entry.delta);
                if (was_zero && s_mechfb_gas_delta[j].N_injected > 0 && s_mechfb_home_touched.count) {
                    if (s_mechfb_home_touched.indices && s_mechfb_home_touched.cap > 0) {
                        const int slot = s_mechfb_home_touched.count[0]++;
                        if (slot < s_mechfb_home_touched.cap) { s_mechfb_home_touched.indices[slot] = j; }
                        else                                  { s_mechfb_home_touched.count[1] = 1; }
                    } else {
                        s_mechfb_home_touched.count[1] = 1;
                    }
                }
            }
        } else if (!drain_ok) {
            /* Never leave partial ghost deltas in host buffers when local home
             * deltas could not be folded or a controlled stop is pending. */
            mechfb_host_clear_applied_home_deltas();
            if (!stop_pending) {
                gizmo_request_controlled_stop(7731,
                    "mechanical feedback: could not drain device-HBM home deltas to host",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        mechfb_dev_trim_oversized_transient();
        s_mechfb_modea_dev_active         = false;
        s_mechfb_modea_dev_num_local_gas  = 0;
        s_mechfb_modea_dev_num_ghosts     = 0;
        s_mechfb_modea_dev_ghosts_drained = false;
        if (aux) {
            aux->d_gas_iter    = nullptr;
            aux->n_ghost_alloc = 0;
            aux->ghost_touched = {nullptr, nullptr, 0};
            aux->wb_open       = 0;
            aux->wb_open_num_ghosts = 0;
            aux->wb_open_pool_epoch = 0ULL;
        }
        mechfb_writeback_detail::cleanup_abandoned_writeback();
        ctx.per_active_local       = nullptr;
        ctx.d_gas_iter             = nullptr;
        ctx.n_ghost_alloc          = 0;
        ctx.home_touched           = {nullptr, nullptr, 0};
        ctx.ghost_touched          = {nullptr, nullptr, 0};
        ctx.LocalGasMechFBInfoTemp = nullptr;
        return;
    }

    if (ctx.per_active_local) {
        if (!ctx.host_only && ctx.per_active_local != s_mechfb_local_in) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(
                const_cast<MechFBLocalIn *>(ctx.per_active_local));
        }
    }
    ctx.per_active_local = nullptr;
    if (s_mechfb_d_gas_iter && s_mechfb_d_gas_iter_cap > 0) {
        if (mechfb_touched_usable(s_mechfb_ghost_touched)) {
            int ngt = s_mechfb_ghost_touched.count[0];
            if (ngt > 0) {
                if (ngt > s_mechfb_ghost_touched.cap) {ngt = s_mechfb_ghost_touched.cap;}
                for (int k = 0; k < ngt; ++k) {
                    const int g = s_mechfb_ghost_touched.indices[k];
                    if (g >= 0 && g < s_mechfb_d_gas_iter_cap) {
                        std::memset(&s_mechfb_d_gas_iter[g], 0, sizeof(MechFBGasDelta));
                    }
                }
                s_mechfb_ghost_touched.count[0] = 0;
            }
        } else {
            std::memset(s_mechfb_d_gas_iter, 0, (size_t) s_mechfb_d_gas_iter_cap * sizeof(MechFBGasDelta));
            if (s_mechfb_ghost_touched.count) {
                s_mechfb_ghost_touched.count[0] = 0;
                s_mechfb_ghost_touched.count[1] = 0;
            }
        }
    }
    if (aux) {
        aux->d_gas_iter    = nullptr;
        aux->n_ghost_alloc = 0;
        aux->ghost_touched = {nullptr, nullptr, 0};
        aux->wb_open       = 0;
        aux->wb_open_num_ghosts = 0;
        aux->wb_open_pool_epoch = 0ULL;
    }
    mechfb_writeback_detail::cleanup_abandoned_writeback();
    ctx.d_gas_iter      = nullptr;
    ctx.n_ghost_alloc   = 0;
    ctx.home_touched    = {nullptr, nullptr, 0};
    ctx.ghost_touched   = {nullptr, nullptr, 0};
    ctx.LocalGasMechFBInfoTemp = nullptr;
}

/* apply_active_writeback — NO-OP for MechFBSpec.
 * All source-side P[i] writes (mode -2/-1 Area_weighted_sum writeback;
 * modes >=0 source mass loss) happen in MechFBSpec::after_iter_global
 * (host-side, per-iter). This hook stays declared because the Spec contract
 * requires it, but the runner's final end-of-call writeback loop has nothing
 * left to do. */
void MechFBSpec::apply_active_writeback(const neighbor_loop_args& /*args*/,
                                         int /*active_slot*/, int /*i*/,
                                         const AccumData& /*accum*/) {
    /* Intentionally empty — see banner. */
}


/* after_iter — STATUS-ONLY.
 *
 * An earlier draft applied per-mode source-side host writes here. They live
 * in after_iter_global instead: this hook runs inside the runner's convergence
 * pass, which visits only the slots still in the compacted active set, whereas
 * the source-side writes have to see every slot of the subgroup.
 *
 * Mechfb is not radius-iterative; each iter corresponds to one fixed mode.
 * Convergence is purely a function of iter_index. h_search is unchanged
 * (IterScratch = NoIterScratch). */
IterResult MechFBSpec::after_iter(const AfterIterContext<MechFBSpec>& ctx,
                                   const AccumData& /*accum*/) {
    auto *aux = static_cast<Aux*>(ctx.args.aux);
    const int num_modes = aux ? aux->num_modes : mechfb_compute_num_modes();
    if (ctx.iter_index >= num_modes - 1) {
        return IterResult{IterStatus::Converged, ctx.h_search_current};
    }
    return IterResult{IterStatus::NeedsMore, ctx.h_search_current};
}

/* after_iter_global — production-only per-iter host hook.
 *
 * Runs ONCE per outer iter, after the per-active Spec::after_iter pass has
 * completed for every slot. Mutations here therefore apply exactly once per
 * iter.
 *
 * Per-iter responsibilities:
 *   - For each subgroup-0 slot, read drv.accum_uvm[0][slot].
 *   - mode -2: mech_fb_apply_aws_out  (writes P[i].Area_weighted_sum[0..6])
 *   - mode -1: mech_fb_apply_aws_out  (writes P[i].Area_weighted_sum[7..])
 *   - mode >=0 (gated on accum.M_coupled > 0): mech_fb_apply_source_mass_out
 *
 * Note: `active_set_size[sg]` shrinks after compaction (last iter all
 * Converged → size becomes 0). But accum_uvm[sg][slot] entries persist at
 * their original sg.num_active_local positions (runner.cc:4140-4141 comment),
 * so iterating by sg.num_active_local always reads the correct per-slot
 * accum even on the final iter. */
#ifdef OTH_P0_SCOREBOARD
static double s_mechfb_local_fill_s = 0.0;
static double s_mechfb_after_iter_s = 0.0;
static double s_mechfb_wb_end_s = 0.0;
static unsigned long long s_mechfb_run_calls = 0;
#endif

void MechFBSpec::after_iter_global(const neighbor_loop_args& args,
                                    const NlrIterDriver<MechFBSpec>& drv) {
#ifdef OTH_P0_SCOREBOARD
    const double t0_ai = MPI_Wtime();
#endif
    /* SFINAE detector requires the args parameter to be `const neighbor_loop_args&`
     * (the base type — runner.h:1584-1591). num_subgroups / subgroups live on
     * the derived neighbor_loop_args_iterative; reach them via drv.args. */
    auto *aux = static_cast<Aux*>(args.aux);
    if (!aux || drv.args.num_subgroups < 1) return;

    const int sg = 0;
    const NlrSubgroup &subgroup = drv.args.subgroups[sg];
    const int N = subgroup.num_active_local;
    if (N <= 0) return;

    const int iter_index = drv.iter_index;
    if (iter_index < 0 || iter_index >= aux->num_modes) return;
    const int mode = aux->modes[iter_index];

    if ((int)drv.accum_uvm.size() <= sg || drv.accum_uvm[sg] == nullptr) return;
    const AccumData *accum_arr = drv.accum_uvm[sg];

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) N))
#endif
    for (int slot = 0; slot < N; ++slot) {
        const int i = subgroup.active_indices[slot];
        /* Per-mode active mask — host-side equivalent of the
         * load_active is_active_this_mode flag the device kernel checks.
         * Without this, mode -2/-1 would overwrite P[i].Area_weighted_sum
         * with the (zero) accum of sources not active for this mode under
         * any future addFB_evaluate_active_check semantics where superset
         * membership doesn't imply mode -2/-1 activity. (Current semantics
         * happen to have all superset members active in modes -2/-1; the
         * guard is robust to future changes and exactly matches legacy.) */
        if (!addFB_evaluate_active_check(i, mode)) continue;

        const AccumData &accum = accum_arr[slot];
        if (mode < 0) {
            mech_fb_apply_aws_out(&accum, i, mode);
        } else if (accum.M_coupled > 0) {
            mech_fb_apply_source_mass_out(P, CellP, i, accum.M_coupled);
            host_walk_shadow_update_particle(i);
        }
    }
#ifdef OTH_P0_SCOREBOARD
    s_mechfb_after_iter_s += (MPI_Wtime() - t0_ai);
#endif
}

/* ============================================================================
 * Ghost-writeback bundle.
 *
 * Pattern: custom MechFBGasDelta ghost-writeback callback. Modeled on
 * sinks/sink_swk_loop.cc:194-455, but mechfb does NOT need snapshot-diff
 * because Aux::d_gas_iter is itself a per-iter DELTA accumulator (atomic_adds
 * from the kernel are pre-zeroed and self-contained). The wire format
 * collapses to {home_index, MechFBGasDelta delta} so a single struct copy
 * packs and a single mechfb_gas_delta_add applies. The three field-touch
 * helpers (zero/add/nonzero) are the SSOT — adding a new field to
 * MechFBGasDelta means updating ONLY those three helpers.
 *
 * Lifecycle per call (= one mechfb_run_iterative invocation, 6 iters):
 *   reset_per_iter_device_context  (per iter): lazy grow + zero d_gas_iter.
 *   begin_bundle                    (per iter): mirror Aux→s_ctx; runner snapshot.
 *   kernel launch                   (per iter): atomic_adds into d_gas_iter[g].
 *   ghost_writeback_end             (per iter): fence; bundle scan packs nonzeros
 *                                               via mechfb_gas_delta_nonzero+copy;
 *                                               MPI Alltoallv; apply via _add;
 *                                               cleanup_fn zeros d_gas_iter for
 *                                               the next iter.
 *   cleanup_device_context          (end of call): single free of Aux::d_gas_iter.
 *
 * MA-N validation criterion: Aux::total_ghost_packs
 * is incremented in pack_fn via a pointer stored in Ctx, then MPI_Allreduce-
 * summed at end of mechfb_run_iterative. Nonzero proves the path was
 * exercised — "did not abort" alone is not sufficient evidence. */
namespace mechfb_writeback_detail {

/* SSOT field-touch helpers. Gating mirrored 1:1 against MechFBGasDelta in
 * galaxy_sf/mechanical_fb_types.h. Helpers live TU-local because the runner
 * port is the sole consumer — the legacy mechanical_fb_gpu.cc evaluator and
 * the mesh-side ghost_writeback_mechfb wrapper have both been deleted (mechfb
 * physics does not belong in mesh). KOKKOS_INLINE_FUNCTION = host+device
 * callable. */
KOKKOS_INLINE_FUNCTION
static int mechfb_gas_delta_nonzero(const struct MechFBGasDelta *d) {
    /* Invariant (verified in mechanical_fb_pair_kernel and inject_cosmic_rays_into_delta):
     * every j-side write increments N_injected together with any other delta
     * field write. N_injected > 0 is therefore a sufficient predicate for
     * "this gas cell received any deltas this iter". */
    return (d->N_injected > 0) ? 1 : 0;
}

KOKKOS_INLINE_FUNCTION
static void mechfb_gas_delta_zero(struct MechFBGasDelta *d) {
    d->N_injected         = 0;
    d->max_source_wakeup  = 0;  /* MAX identity */
    d->m_injected  = 0;
    d->KE_injected = 0;
    d->TE_injected = 0;
    for (int k = 0; k < 3; ++k) d->p_injected[k] = 0;
    for (int k = 0; k < NUM_METAL_SPECIES; ++k) d->Z_injected[k] = 0;
#ifdef GALSF_RESOLVEDISM_TYPE_IA
    d->m_ia_converted = 0;
    for (int k = 0; k < NUM_METAL_SPECIES; ++k) d->Z_ia_converted[k] = 0;
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    d->Mass_Where_Dust_Shocked = 0;
#endif
#if defined(COSMIC_RAY_FLUID)
    for (int k = 0; k < N_CR_PARTICLE_BINS; ++k) d->CR_energy_injected[k] = 0;
#if defined(CRFLUID_EVOLVE_SPECTRUM)
    for (int k = 0; k < N_CR_PARTICLE_BINS; ++k) d->CR_number_injected[k] = 0;
#endif
    for (int k = 0; k < 3; ++k) d->CR_dir_weighted[k] = 0;
#endif
}

KOKKOS_INLINE_FUNCTION
static void mechfb_gas_delta_add(struct MechFBGasDelta *dst,
                                 const struct MechFBGasDelta *src) {
    dst->N_injected  += src->N_injected;
    dst->max_source_wakeup = IMAX(dst->max_source_wakeup, src->max_source_wakeup);
    dst->m_injected  += src->m_injected;
    dst->KE_injected += src->KE_injected;
    dst->TE_injected += src->TE_injected;
    for (int k = 0; k < 3; ++k) dst->p_injected[k] += src->p_injected[k];
    for (int k = 0; k < NUM_METAL_SPECIES; ++k) dst->Z_injected[k] += src->Z_injected[k];
#ifdef GALSF_RESOLVEDISM_TYPE_IA
    dst->m_ia_converted += src->m_ia_converted;
    for (int k = 0; k < NUM_METAL_SPECIES; ++k) dst->Z_ia_converted[k] += src->Z_ia_converted[k];
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    dst->Mass_Where_Dust_Shocked += src->Mass_Where_Dust_Shocked;
#endif
#if defined(COSMIC_RAY_FLUID)
    for (int k = 0; k < N_CR_PARTICLE_BINS; ++k) dst->CR_energy_injected[k] += src->CR_energy_injected[k];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
    for (int k = 0; k < N_CR_PARTICLE_BINS; ++k) dst->CR_number_injected[k] += src->CR_number_injected[k];
#endif
    for (int k = 0; k < 3; ++k) dst->CR_dir_weighted[k] += src->CR_dir_weighted[k];
#endif
}

/* Wire format: {home_index, full MechFBGasDelta}. Single struct copy on pack,
 * single mechfb_gas_delta_add on apply — no field-list duplication. */
struct Wire {
    int                   home_index;
    struct MechFBGasDelta delta;
};

/* Callback context. Mirrored from Aux by MechFBSpec::ghost_writeback_begin
 * once per bundle (per iter). All pointers are non-owning. */
struct Ctx {
    struct MechFBGasDelta    *d_gas_iter;          /* mirror of aux->d_gas_iter (never dereferenced when use_compact_ghosts!=0) */
    struct MechFBGasDelta    *home_buf;            /* = aux->LocalGasMechFBInfoTemp (always host-accessible) */
    struct MechFBTouchedList  home_touched;        /* mirror of aux->home_touched (always host-accessible) */
    struct MechFBTouchedList  ghost_touched;       /* mirror of aux->ghost_touched (never dereferenced when use_compact_ghosts!=0) */
    int                       num_local_gas;       /* = aux->num_local_gas (apply bound)   */
    int                       num_ghosts;          /* set by snapshot_fn                   */
    int                       use_compact_ghosts;  /* 1 => read deltas strictly from s_ghost_compact_host/pos */
};
    /* Host-only O(N_touched_ghosts) flag mirror for delta_for_ghost_fn so
     * ghost_writeback_end_bundle never XNACK-scans untouched SharedSpace
     * s_mechfb_d_gas_iter slots across HBM -> host, and compact host staging
     * for discrete DeviceSpace mode (zero host dereferences of device buffers). */
    static std::vector<uint8_t>            s_ghost_touched_flags;
    static std::vector<int>                s_ghost_compact_pos;
    static std::vector<MechFBIndexedDelta> s_ghost_compact_host;
    static int                             s_use_touched_flags = 0;
    static bool                            s_flags_dirty = false;

    static void reset_touched_flags_all(void) {
        if (s_flags_dirty) {
            if (!s_ghost_compact_host.empty()) {
                for (const auto &entry : s_ghost_compact_host) {
                    if (entry.idx >= 0 && (size_t)entry.idx < s_ghost_touched_flags.size()) {
                        s_ghost_touched_flags[(size_t)entry.idx] = 0u;
                    }
                    if (entry.idx >= 0 && (size_t)entry.idx < s_ghost_compact_pos.size()) {
                        s_ghost_compact_pos[(size_t)entry.idx] = -1;
                    }
                }
            } else {
                if (!s_ghost_touched_flags.empty()) {
                    std::fill(s_ghost_touched_flags.begin(), s_ghost_touched_flags.end(), (uint8_t)0u);
                }
                if (!s_ghost_compact_pos.empty()) {
                    std::fill(s_ghost_compact_pos.begin(), s_ghost_compact_pos.end(), -1);
                }
            }
        }
        s_ghost_compact_host.clear();
        s_flags_dirty = false;
        s_use_touched_flags = 0;
    }

    static Ctx s_ctx{nullptr, nullptr, {nullptr, nullptr, 0}, {nullptr, nullptr, 0}, 0, 0, 0};

    static void cleanup_abandoned_writeback(void) {
        reset_touched_flags_all();
        s_ctx.use_compact_ghosts = 0;
        s_ctx.d_gas_iter = nullptr;
        s_ctx.num_ghosts = 0;
    }

    static void release_touched_flags(void) {
        s_ghost_touched_flags.clear();
        s_ghost_touched_flags.shrink_to_fit();
        s_ghost_compact_pos.clear();
        s_ghost_compact_pos.shrink_to_fit();
        s_ghost_compact_host.clear();
        s_ghost_compact_host.shrink_to_fit();
        s_flags_dirty = false;
        s_use_touched_flags = 0;
        s_ctx.use_compact_ghosts = 0;
        s_ctx.d_gas_iter = nullptr;
        s_ctx.num_ghosts = 0;
    }

static void snapshot_fn(void * /*vctx — using static s_ctx*/, int num_ghosts, int /*num_local*/) {
    s_ctx.num_ghosts = num_ghosts;
}

static int delta_for_ghost_fn(void * /*vctx*/, int g, int /*num_local*/) {
    if (s_ctx.use_compact_ghosts) {
        if (g < 0 || (size_t)g >= s_ghost_touched_flags.size()) return 0;
        return s_ghost_touched_flags[(size_t)g] ? 1 : 0;
    }
    if (s_ctx.d_gas_iter == nullptr) return 0;
    if (s_use_touched_flags) {
        if (g < 0 || (size_t)g >= s_ghost_touched_flags.size() || !s_ghost_touched_flags[(size_t)g]) return 0;
        return mechfb_gas_delta_nonzero(&s_ctx.d_gas_iter[g]);
    }
    if (mechfb_touched_usable(s_ctx.ghost_touched) && s_ctx.ghost_touched.count[0] == 0) return 0;
    return mechfb_gas_delta_nonzero(&s_ctx.d_gas_iter[g]);
}

static void pack_fn(void * /*vctx*/, int g, int /*num_local*/, void *out) {
    Wire *w = static_cast<Wire*>(out);
    w->home_index = ghost_get_home_index()[g];
    if (s_ctx.use_compact_ghosts) {
        const int pos = (g >= 0 && (size_t)g < s_ghost_compact_pos.size()) ? s_ghost_compact_pos[(size_t)g] : -1;
        if (pos >= 0 && (size_t)pos < s_ghost_compact_host.size()) {
            w->delta = s_ghost_compact_host[(size_t)pos].delta;
        } else {
            mechfb_gas_delta_zero(&w->delta);
        }
        return;
    }
    w->delta      = s_ctx.d_gas_iter[g];                /* trivially-copyable */
}

static void apply_fn(void * /*vctx*/, const void *in) {
    const Wire *w = static_cast<const Wire*>(in);
    if (s_ctx.home_buf == nullptr) {
        fprintf(stderr, "mechfb apply_fn: s_ctx.home_buf is null on rank %d "
                        "(begin must populate it from Aux).\n", ThisTask);
        endrun(91031);
        return;
    }
    if (w->home_index < 0 || w->home_index >= s_ctx.num_local_gas) {
        fprintf(stderr, "mechfb apply_fn: home_index=%d out of [0,%d) "
                        "on rank %d.\n",
                w->home_index, s_ctx.num_local_gas, ThisTask);
        endrun(91032);
        return;
    }
    const int was_zero = (s_ctx.home_buf[w->home_index].N_injected == 0);
    mechfb_gas_delta_add(&s_ctx.home_buf[w->home_index], &w->delta);
    /* Serial apply callback inside ghost_writeback_end_bundle. */
    if (was_zero && s_ctx.home_buf[w->home_index].N_injected > 0 && s_ctx.home_touched.count) {
        if (s_ctx.home_touched.indices && s_ctx.home_touched.cap > 0) {
            const int slot = s_ctx.home_touched.count[0]++;
            if (slot < s_ctx.home_touched.cap) {s_ctx.home_touched.indices[slot] = w->home_index;}
            else                               {s_ctx.home_touched.count[1] = 1;}
        } else {
            s_ctx.home_touched.count[1] = 1;
        }
    }
}

static void cleanup_fn(void * /*vctx*/) {
    if (s_ctx.use_compact_ghosts) {
        for (const auto &entry : s_ghost_compact_host) {
            if (entry.idx >= 0 && (size_t)entry.idx < s_ghost_touched_flags.size()) {
                s_ghost_touched_flags[(size_t)entry.idx] = 0u;
                s_ghost_compact_pos[(size_t)entry.idx] = -1;
            }
        }
        s_ghost_compact_host.clear();
        s_ctx.use_compact_ghosts = 0;
        s_flags_dirty = false;
        s_use_touched_flags = 0;
        s_ctx.num_ghosts = 0;
        return;
    }
    if (s_ctx.d_gas_iter && s_ctx.num_ghosts > 0) {
        if (mechfb_touched_usable(s_ctx.ghost_touched)) {
            int ngt = s_ctx.ghost_touched.count[0];
            if (ngt > s_ctx.ghost_touched.cap) {ngt = s_ctx.ghost_touched.cap;}
            for (int k = 0; k < ngt; ++k) {
                const int g = s_ctx.ghost_touched.indices[k];
                if (g >= 0 && g < s_ctx.num_ghosts) {
                    mechfb_gas_delta_zero(&s_ctx.d_gas_iter[g]);
                    if (s_use_touched_flags && (size_t)g < s_ghost_touched_flags.size()) {
                        s_ghost_touched_flags[(size_t)g] = 0u;
                    }
                }
            }
            s_ctx.ghost_touched.count[0] = 0;
            s_flags_dirty = false;
            s_use_touched_flags = 0;
        } else {
            MechFBGasDelta *d = s_ctx.d_gas_iter;
            const int n = s_ctx.num_ghosts;
            Kokkos::parallel_for("mechfb_d_gas_iter_zero_cleanup", n,
                                  KOKKOS_LAMBDA(int g) {
                mechfb_gas_delta_zero(&d[g]);
            });
            Kokkos::fence();
            gizmo_gpu_check_last_error("mechfb_d_gas_iter_zero_cleanup", n);
            if (s_ctx.ghost_touched.count) {
                s_ctx.ghost_touched.count[0] = 0;
                s_ctx.ghost_touched.count[1] = 0;
            }
            reset_touched_flags_all();
        }
    } else {
        reset_touched_flags_all();
    }
    s_ctx.num_ghosts = 0;
}

static const struct ghost_writeback_callback callback = {
    sizeof(Wire),
    snapshot_fn,
    delta_for_ghost_fn,
    pack_fn,
    apply_fn,
    cleanup_fn,
    & s_ctx,
};

static const struct ghost_writeback_callback *const raw_cbs[] = { & callback, nullptr };
static const struct ghost_writeback_bundle bundle = { raw_cbs, 1, nullptr };

}  /* namespace mechfb_writeback_detail */

void MechFBSpec::ghost_writeback_begin(const neighbor_loop_args& args,
                                        const NeighborLoopPlan& /*plan*/) {
    auto *aux = static_cast<Aux*>(args.aux);
    /* Modes -2 and -1 are area-weighting passes only; pair_kernel returns
     * before writing LocalGasMechFBInfoTemp or d_gas_iter. Collective-safe:
     * aux->modes[aux->mode_idx] is identical on every rank. Coupling modes
     * (mode >= 0) only atomic-add/max into d_gas_iter without reading it, so
     * open the bundle once on the first coupling mode and accumulate across
     * all coupling modes until the final mode closes it. */
    if (aux && aux->num_modes > 0 && aux->modes[aux->mode_idx] < 0) { return; }
    if (aux && aux->wb_open) { return; }
    if (aux) {
        aux->wb_open            = 1;
        aux->wb_open_num_ghosts = ghost_get_num_ghosts();
        aux->wb_open_pool_epoch = ghost_provenance_epoch();
    }
    mechfb_writeback_detail::s_ctx.d_gas_iter        = aux ? aux->d_gas_iter            : nullptr;
    mechfb_writeback_detail::s_ctx.home_buf          = aux ? aux->LocalGasMechFBInfoTemp : nullptr;
    mechfb_writeback_detail::s_ctx.home_touched      = aux ? aux->home_touched          : MechFBTouchedList{nullptr, nullptr, 0};
    mechfb_writeback_detail::s_ctx.ghost_touched     = aux ? aux->ghost_touched         : MechFBTouchedList{nullptr, nullptr, 0};
    mechfb_writeback_detail::s_ctx.num_local_gas     = aux ? aux->num_local_gas         : 0;
    mechfb_writeback_detail::s_ctx.use_compact_ghosts = s_mechfb_modea_dev_active ? 1 : 0;
    ghost_writeback_begin_bundle(&mechfb_writeback_detail::bundle);
}

void MechFBSpec::ghost_writeback_end(const neighbor_loop_args& args,
                                      const NeighborLoopPlan& /*plan*/) {
    auto *aux = static_cast<Aux*>(args.aux);
    if (aux && aux->num_modes > 0 && aux->modes[aux->mode_idx] < 0) { return; }
    if (aux) {
        if (!aux->wb_open) { return; }
        /* Defer reverse-comm and d_gas_iter zeroing to the final coupling mode
         * (aux->mode_idx and aux->num_modes are identical on every rank). */
        if (aux->mode_idx < aux->num_modes - 1) { return; }
        aux->wb_open = 0;
    }
#ifdef OTH_P0_SCOREBOARD
    const double t0_wb = MPI_Wtime();
#endif
    if (s_mechfb_modea_dev_active) {
        const int ng = mechfb_writeback_detail::s_ctx.num_ghosts;
        int loc_need_wb = 0;
        bool hdr_ok = true;
        if (s_mechfb_d_gas_iter_dev && ng > 0) {
            hdr_ok = mechfb_dev_read_touched_hdr(s_mechfb_ghost_touched_dev.count, s_mechfb_hdr_pin + 2);
            if (!hdr_ok || s_mechfb_hdr_pin[2] > 0 || s_mechfb_hdr_pin[3] != 0) {
                loc_need_wb = 1;
            }
        }
        int glob_need_wb = loc_need_wb;
        if (NTask > 1) {
            MPI_Allreduce(&loc_need_wb, &glob_need_wb, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        }
        if (!glob_need_wb) {
            s_mechfb_modea_dev_ghosts_drained = true;
            ghost_write_detector_register_writeback();
            mechfb_writeback_detail::s_ctx.use_compact_ghosts = 0;
            mechfb_writeback_detail::s_ctx.num_ghosts = 0;
#ifdef OTH_P0_SCOREBOARD
            s_mechfb_wb_end_s += (MPI_Wtime() - t0_wb);
#endif
            return;
        }
        mechfb_writeback_detail::s_ctx.use_compact_ghosts = 1;
        mechfb_writeback_detail::s_ghost_compact_host.clear();
        if (s_mechfb_d_gas_iter_dev && ng > 0) {
            bool pack_ok = hdr_ok
                && mechfb_dev_compact_and_zero(s_mechfb_d_gas_iter_dev, ng,
                                               s_mechfb_ghost_touched_dev, s_mechfb_hdr_pin + 2,
                                               mechfb_writeback_detail::s_ghost_compact_host,
                                               /*want_host_out=*/true,
                                               /*hdr_already_read=*/true);
            s_mechfb_modea_dev_ghosts_drained = true;
            if (!pack_ok) {
                mechfb_writeback_detail::s_ghost_compact_host.clear();
                gizmo_request_controlled_stop(7731,
                    "mechanical feedback: could not pack device-HBM ghost deltas",
                    __FILE__, __LINE__, __FUNCTION__);
            } else {
                try {
                    if ((int)mechfb_writeback_detail::s_ghost_touched_flags.size() < ng) {
                        mechfb_writeback_detail::s_ghost_touched_flags.resize((size_t)ng, (uint8_t)0u);
                    }
                    if ((int)mechfb_writeback_detail::s_ghost_compact_pos.size() < ng) {
                        mechfb_writeback_detail::s_ghost_compact_pos.resize((size_t)ng, -1);
                    }
                    const int n_pack = (int)mechfb_writeback_detail::s_ghost_compact_host.size();
                    if (n_pack > 0) {
                        mechfb_writeback_detail::s_flags_dirty = true;
                        for (int k = 0; k < n_pack; ++k) {
                            const int g = mechfb_writeback_detail::s_ghost_compact_host[(size_t)k].idx;
                            if (g >= 0 && g < ng && mechfb_writeback_detail::s_ghost_compact_host[(size_t)k].delta.N_injected > 0) {
                                mechfb_writeback_detail::s_ghost_touched_flags[(size_t)g] = 1u;
                                mechfb_writeback_detail::s_ghost_compact_pos[(size_t)g] = k;
                            }
                        }
                    }
                } catch (const std::bad_alloc &) {
                    mechfb_writeback_detail::reset_touched_flags_all();
                    gizmo_request_controlled_stop(7731,
                        "mechanical feedback: out of host memory staging compact ghost deltas",
                        __FILE__, __LINE__, __FUNCTION__);
                }
            }
        } else {
            s_mechfb_modea_dev_ghosts_drained = true;
        }
        ghost_writeback_end_bundle(&mechfb_writeback_detail::bundle);
#ifdef OTH_P0_SCOREBOARD
        s_mechfb_wb_end_s += (MPI_Wtime() - t0_wb);
#endif
        return;
    }
    if (NTask > 1) {
        int loc_need_wb = 0;
        if (aux && aux->d_gas_iter) {
            if (!mechfb_touched_usable(aux->ghost_touched) || aux->ghost_touched.count[0] > 0) {
                loc_need_wb = 1;
            }
        }
        int glob_need_wb = 0;
        MPI_Allreduce(&loc_need_wb, &glob_need_wb, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (!glob_need_wb) {
            ghost_write_detector_register_writeback();
            mechfb_writeback_detail::s_ctx.num_ghosts = 0;
#ifdef OTH_P0_SCOREBOARD
            s_mechfb_wb_end_s += (MPI_Wtime() - t0_wb);
#endif
            return;
        }
    }
    /* Populate host-only touched flags from ghost_touched so delta_for_ghost_fn
     * skips untouched SharedSpace d_gas_iter[g] slots without HBM->CPU page faults. */
    mechfb_writeback_detail::s_use_touched_flags = 0;
    if (aux && aux->d_gas_iter && mechfb_writeback_detail::s_ctx.num_ghosts > 0 &&
        mechfb_touched_usable(aux->ghost_touched)) {
        const int ng = mechfb_writeback_detail::s_ctx.num_ghosts;
        int ngt = aux->ghost_touched.count[0];
        if (ngt > aux->ghost_touched.cap) { ngt = aux->ghost_touched.cap; }
        try {
            if ((int)mechfb_writeback_detail::s_ghost_touched_flags.size() < ng) {
                mechfb_writeback_detail::s_ghost_touched_flags.resize((size_t)ng, (uint8_t)0u);
            }
            if (ngt > 0) {
                mechfb_writeback_detail::s_flags_dirty = true;
                for (int k = 0; k < ngt; ++k) {
                    const int g = aux->ghost_touched.indices[k];
                    if (g >= 0 && g < ng) {
                        mechfb_writeback_detail::s_ghost_touched_flags[(size_t)g] = 1u;
                    }
                }
            }
            mechfb_writeback_detail::s_use_touched_flags = 1;
        } catch (const std::bad_alloc &) {
            mechfb_writeback_detail::reset_touched_flags_all();
        }
    }
    ghost_writeback_end_bundle(&mechfb_writeback_detail::bundle);
#ifdef OTH_P0_SCOREBOARD
    s_mechfb_wb_end_s += (MPI_Wtime() - t0_wb);
#endif
}

void MechFBSpec::reset_per_iter_device_context(
        const neighbor_loop_args_iterative& args_iter,
        DeviceContext& ctx, int iter_index) {
    auto *aux = static_cast<Aux*>(args_iter.aux);
    if (!aux) return;

    const int num_modes = aux->num_modes;
    const int idx_clamped = (iter_index >= 0 && iter_index < num_modes) ? iter_index : 0;
    aux->mode_idx       = idx_clamped;
    ctx.mode_idx        = idx_clamped;
    ctx.loop_iteration  = aux->modes[idx_clamped];

    /* Fill per_active_local directly for active stars in this mode.
     * Parallelized with OpenMP except under GALSF_FB_MECHANICAL_SNE_SPAWN where
     * particle2in_addFB_SNe updates the shared Max_Unspawned_MassUnits_fromSink. */
#ifdef OTH_P0_SCOREBOARD
    const double t0_lf = MPI_Wtime();
#endif
    const int N = args_iter.num_active;
    if (N > 0 && ctx.per_active_local != nullptr && args_iter.active_list != nullptr) {
        MechFBLocalIn *dst = s_mechfb_modea_dev_active
            ? s_mechfb_local_in_pin
            : const_cast<MechFBLocalIn*>(ctx.per_active_local);
        if (dst != nullptr) {
#if defined(_OPENMP) && !defined(GALSF_FB_MECHANICAL_SNE_SPAWN)
            const int fill_thr = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) N);
            const int fill_chunk = gizmo_omp_particle_chunk((long long) N);
#pragma omp parallel for schedule(dynamic, fill_chunk) if(fill_thr)
#endif
            for (int k = 0; k < N; ++k) {
                const int i = args_iter.active_list[k];
                if (addFB_evaluate_active_check(i, ctx.loop_iteration)) {
                    mech_fb_local_fill(i, ctx.loop_iteration, &dst[k]);
                }
            }
            if (s_mechfb_modea_dev_active) {
                try {
                    const Kokkos::DefaultExecutionSpace exec;
                    Kokkos::deep_copy(
                        exec,
                        Kokkos::View<MechFBLocalIn*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            s_mechfb_local_in_dev, (size_t)N),
                        Kokkos::View<const MechFBLocalIn*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            s_mechfb_local_in_pin, (size_t)N));
                    exec.fence("mechfb_local_in_h2d");
                } catch (...) {
                    gizmo_request_controlled_stop(7731,
                        "mechanical feedback: could not upload per-mode source inputs to device",
                        __FILE__, __LINE__, __FUNCTION__);
                }
            }
        }
    }
#ifdef OTH_P0_SCOREBOARD
    s_mechfb_local_fill_s += (MPI_Wtime() - t0_lf);
#endif

    /* Persistent grow-only d_gas_iter + ghost_touched pool: allocated and zeroed
     * only when num_ghosts_now exceeds prior high-water capacity. When a Mode-A
     * coupling writeback is already open across modes >= 0, the ghost pool must
     * remain invariant (mode_a_rebuild_csr_every_iter = false); never free or
     * re-index live accumulated deltas. */
    const int num_ghosts_now = ghost_get_num_ghosts();
    if (s_mechfb_modea_dev_active) {
        if (aux->wb_open) {
            const unsigned long long epoch_now = ghost_provenance_epoch();
            if (num_ghosts_now != aux->wb_open_num_ghosts ||
                epoch_now != aux->wb_open_pool_epoch ||
                (num_ghosts_now > 0 && (!s_mechfb_d_gas_iter_dev || num_ghosts_now > s_mechfb_d_gas_iter_dev_cap))) {
                aux->d_gas_iter    = nullptr;
                aux->n_ghost_alloc = 0;
                aux->ghost_touched = {nullptr, nullptr, 0};
                ctx.d_gas_iter     = nullptr;
                ctx.n_ghost_alloc  = 0;
                ctx.ghost_touched  = {nullptr, nullptr, 0};
                mechfb_writeback_detail::s_ctx.d_gas_iter = nullptr;
                mechfb_writeback_detail::s_ctx.num_ghosts = 0;
                gizmo_request_controlled_stop(7731,
                    "mechanical feedback: ghost pool changed while coupling writeback was open",
                    __FILE__, __LINE__, __FUNCTION__);
                return;
            }
            aux->d_gas_iter    = (num_ghosts_now > 0) ? s_mechfb_d_gas_iter_dev : nullptr;
            aux->n_ghost_alloc = (num_ghosts_now > 0) ? s_mechfb_d_gas_iter_dev_cap : 0;
            aux->ghost_touched = (num_ghosts_now > 0) ? s_mechfb_ghost_touched_dev : MechFBTouchedList{nullptr, nullptr, 0};
            ctx.d_gas_iter     = aux->d_gas_iter;
            ctx.n_ghost_alloc  = aux->n_ghost_alloc;
            ctx.ghost_touched  = aux->ghost_touched;
            return;
        }
        if (num_ghosts_now > 0) {
            if (!mechfb_dev_ensure_ghost_plane(num_ghosts_now)
                || !mechfb_dev_zero_touched_hdr(s_mechfb_ghost_touched_dev.count, s_mechfb_hdr_pin + 2)) {
                aux->d_gas_iter    = nullptr;
                aux->n_ghost_alloc = 0;
                aux->ghost_touched = {nullptr, nullptr, 0};
                ctx.d_gas_iter     = nullptr;
                ctx.n_ghost_alloc  = 0;
                ctx.ghost_touched  = {nullptr, nullptr, 0};
                gizmo_request_controlled_stop(7731,
                    "mechanical feedback: could not allocate device-HBM ghost deposit buffer; "
                    "no ghost feedback is deposited",
                    __FILE__, __LINE__, __FUNCTION__);
                return;
            }
            s_mechfb_modea_dev_num_ghosts     = num_ghosts_now;
            s_mechfb_modea_dev_ghosts_drained = false;
            aux->d_gas_iter    = s_mechfb_d_gas_iter_dev;
            aux->n_ghost_alloc = s_mechfb_d_gas_iter_dev_cap;
            aux->ghost_touched = s_mechfb_ghost_touched_dev;
        } else {
            s_mechfb_modea_dev_num_ghosts     = 0;
            s_mechfb_modea_dev_ghosts_drained = true;
            aux->d_gas_iter    = nullptr;
            aux->n_ghost_alloc = 0;
            aux->ghost_touched = {nullptr, nullptr, 0};
        }
        ctx.d_gas_iter    = aux->d_gas_iter;
        ctx.n_ghost_alloc = aux->n_ghost_alloc;
        ctx.ghost_touched = aux->ghost_touched;
        return;
    }
    if (aux->wb_open) {
        const unsigned long long epoch_now = ghost_provenance_epoch();
        if (num_ghosts_now != aux->wb_open_num_ghosts ||
            epoch_now != aux->wb_open_pool_epoch ||
            (num_ghosts_now > 0 && (!s_mechfb_d_gas_iter || num_ghosts_now > s_mechfb_d_gas_iter_cap))) {
            /* Detach stale ghost buffers immediately so no subsequent kernel or
             * pack callback indexes against the old ghost pool before the stop drains,
             * while keeping wb_open=1 so ghost_writeback_end still joins collectives. */
            aux->d_gas_iter    = nullptr;
            aux->n_ghost_alloc = 0;
            aux->ghost_touched = {nullptr, nullptr, 0};
            ctx.d_gas_iter     = nullptr;
            ctx.n_ghost_alloc  = 0;
            ctx.ghost_touched  = {nullptr, nullptr, 0};
            mechfb_writeback_detail::s_ctx.d_gas_iter = nullptr;
            mechfb_writeback_detail::s_ctx.num_ghosts = 0;
            gizmo_request_controlled_stop(7731,
                "mechanical feedback: ghost pool changed while coupling writeback was open",
                __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        aux->d_gas_iter    = (num_ghosts_now > 0) ? s_mechfb_d_gas_iter : nullptr;
        aux->n_ghost_alloc = (num_ghosts_now > 0) ? s_mechfb_d_gas_iter_cap : 0;
        aux->ghost_touched = (num_ghosts_now > 0) ? s_mechfb_ghost_touched : MechFBTouchedList{nullptr, nullptr, 0};
        ctx.d_gas_iter     = aux->d_gas_iter;
        ctx.n_ghost_alloc  = aux->n_ghost_alloc;
        ctx.ghost_touched  = aux->ghost_touched;
        return;
    }
    if (num_ghosts_now > 0) {
        bool grew_ghost_buf = false;
        if (num_ghosts_now > s_mechfb_d_gas_iter_cap || !s_mechfb_d_gas_iter) {
            if (s_mechfb_d_gas_iter) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_d_gas_iter);
                s_mechfb_d_gas_iter = nullptr;
                s_mechfb_d_gas_iter_cap = 0;
            }
            const size_t d_gas_bytes = (size_t) num_ghosts_now * sizeof(MechFBGasDelta);
            s_mechfb_d_gas_iter = (MechFBGasDelta *) gizmo_gpu_alloc_shared(d_gas_bytes, "mechfb_d_gas_iter");
            s_mechfb_d_gas_iter_cap = s_mechfb_d_gas_iter ? num_ghosts_now : 0;
            if (!s_mechfb_d_gas_iter) {
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "mechanical feedback: could not allocate ghost deposit buffer for %d ghosts (%.1f MB); "
                         "no ghost feedback is deposited",
                         num_ghosts_now, (double) d_gas_bytes / (1024.0 * 1024.0));
                gizmo_request_controlled_stop(7731, msg, __FILE__, __LINE__, __FUNCTION__);
            }
            grew_ghost_buf = (s_mechfb_d_gas_iter != nullptr);

            const int want_cap = num_ghosts_now;
            if (want_cap > s_mechfb_ghost_touched.cap) {
                if (s_mechfb_ghost_touched.indices) {
                    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_ghost_touched.indices);
                    s_mechfb_ghost_touched.indices = nullptr;
                }
                if (!s_mechfb_ghost_touched.count) {
                    s_mechfb_ghost_touched.count = (int *) gizmo_gpu_alloc_shared(2 * sizeof(int), "mechfb_ghost_touched_hdr");
                }
                const size_t gt_bytes = (size_t) want_cap * sizeof(int);
                s_mechfb_ghost_touched.indices = (int *) gizmo_gpu_alloc_shared(gt_bytes, "mechfb_ghost_touched");
                s_mechfb_ghost_touched.cap = (s_mechfb_ghost_touched.indices && s_mechfb_ghost_touched.count) ? want_cap : 0;
            }
            if (s_mechfb_ghost_touched.count) {
                s_mechfb_ghost_touched.count[0] = 0;
                s_mechfb_ghost_touched.count[1] = 0;
            }
        }
        if (grew_ghost_buf) {
            MechFBGasDelta *d = s_mechfb_d_gas_iter;
            Kokkos::parallel_for("mechfb_d_gas_iter_zero", num_ghosts_now,
                                  KOKKOS_LAMBDA(int g) {
                mechfb_writeback_detail::mechfb_gas_delta_zero(&d[g]);
            });
            Kokkos::fence();
            gizmo_gpu_check_last_error("mechfb_d_gas_iter_zero", num_ghosts_now);
        }
        aux->d_gas_iter    = s_mechfb_d_gas_iter;
        aux->n_ghost_alloc = s_mechfb_d_gas_iter_cap;
        aux->ghost_touched = s_mechfb_ghost_touched;
    } else {
        aux->d_gas_iter    = nullptr;
        aux->n_ghost_alloc = 0;
        aux->ghost_touched = {nullptr, nullptr, 0};
    }
    ctx.d_gas_iter    = aux->d_gas_iter;
    ctx.n_ghost_alloc = aux->n_ghost_alloc;
    ctx.ghost_touched = aux->ghost_touched;
}

static void mechfb_host_clear_applied_home_deltas(void) {
    if (!s_mechfb_gas_delta || s_mechfb_gas_delta_cap <= 0) {
        if (s_mechfb_home_touched.count) {
            s_mechfb_home_touched.count[0] = 0;
            s_mechfb_home_touched.count[1] = 0;
        }
        return;
    }
    if (mechfb_touched_usable(s_mechfb_home_touched)) {
        int n = s_mechfb_home_touched.count[0];
        if (n > s_mechfb_home_touched.cap) { n = s_mechfb_home_touched.cap; }
        for (int k = 0; k < n; ++k) {
            const int j = s_mechfb_home_touched.indices[k];
            if (j >= 0 && j < s_mechfb_gas_delta_cap) {
                mechfb_writeback_detail::mechfb_gas_delta_zero(&s_mechfb_gas_delta[j]);
            }
        }
    } else {
        for (int j = 0; j < s_mechfb_gas_delta_cap; ++j) {
            mechfb_writeback_detail::mechfb_gas_delta_zero(&s_mechfb_gas_delta[j]);
        }
    }
    if (s_mechfb_home_touched.count) {
        s_mechfb_home_touched.count[0] = 0;
        s_mechfb_home_touched.count[1] = 0;
    }
}

static bool mechfb_dev_ensure_hdr_pin(void) {
    if (s_mechfb_hdr_pin) { return true; }
    s_mechfb_hdr_pin = (int *) gizmo_gpu_alloc_pinned_host(4u * sizeof(int), "mechfb_hdr_pin");
    if (!s_mechfb_hdr_pin) { return false; }
    gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, (long long)(4u * sizeof(int)));
    for (int k = 0; k < 4; ++k) { s_mechfb_hdr_pin[k] = 0; }
    return true;
}

static bool mechfb_dev_zero_touched_hdr(int *d_cnt, int *h_pin_pair) {
    if (!d_cnt || !h_pin_pair) { return false; }
    h_pin_pair[0] = 0;
    h_pin_pair[1] = 0;
    try {
        const Kokkos::DefaultExecutionSpace exec;
        Kokkos::deep_copy(
            exec,
            Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt, 2),
            Kokkos::View<const int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_pin_pair, 2));
        return true;
    } catch (...) {
        return false;
    }
}

static bool mechfb_dev_read_touched_hdr(const int *d_cnt, int *h_pin_pair) {
    if (!d_cnt || !h_pin_pair) { return false; }
    try {
        const Kokkos::DefaultExecutionSpace exec;
        Kokkos::deep_copy(
            exec,
            Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_pin_pair, 2),
            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt, 2));
        exec.fence("mechfb_hdr_d2h");
        return true;
    } catch (...) {
        return false;
    }
}

static bool mechfb_dev_ensure_home_plane(int n_gas) {
    if (!mechfb_dev_ensure_hdr_pin()) { return false; }
    const int n = (n_gas > 0) ? n_gas : 1;
    const int headroom = ((n >> 3) > 8192) ? (n >> 3) : 8192;
    int grow_n = (n <= INT_MAX - headroom) ? (n + headroom) : n;
    if (All.MaxPartGas > n && grow_n > All.MaxPartGas) { grow_n = All.MaxPartGas; }

    if (n > s_mechfb_gas_delta_dev_cap || !s_mechfb_gas_delta_dev) {
        if (s_mechfb_gas_delta_dev) {
            try { Kokkos::DefaultExecutionSpace().fence("mechfb_gas_delta_dev_regrow"); } catch (...) {}
            gizmo_gpu_free_device_unfenced(s_mechfb_gas_delta_dev);
            s_mechfb_gas_delta_dev = nullptr;
            s_mechfb_gas_delta_dev_cap = 0;
        }
        int alloc_n = grow_n;
        auto *buf = (struct MechFBGasDelta *) gizmo_gpu_alloc_device((size_t)alloc_n * sizeof(struct MechFBGasDelta), "mechfb_gas_delta_dev");
        if (!buf && alloc_n > n) {
            alloc_n = n;
            buf = (struct MechFBGasDelta *) gizmo_gpu_alloc_device((size_t)alloc_n * sizeof(struct MechFBGasDelta), "mechfb_gas_delta_dev");
        }
        if (!buf) { return false; }
        try {
            const Kokkos::DefaultExecutionSpace exec;
            Kokkos::parallel_for("mechfb_gas_delta_dev_zero", Kokkos::RangePolicy<>(exec, 0, alloc_n),
                KOKKOS_LAMBDA(const int j) {
                    mechfb_writeback_detail::mechfb_gas_delta_zero(&buf[j]);
                });
            exec.fence("mechfb_gas_delta_dev_zero");
            if (gizmo_gpu_check_last_error("mechfb_gas_delta_dev_zero", alloc_n, 0)) {
                gizmo_gpu_free_device_unfenced(buf);
                return false;
            }
        } catch (...) {
            try { Kokkos::DefaultExecutionSpace().fence("mechfb_gas_delta_dev_zero_err"); } catch (...) {}
            gizmo_gpu_free_device_unfenced(buf);
            return false;
        }
        s_mechfb_gas_delta_dev     = buf;
        s_mechfb_gas_delta_dev_cap = alloc_n;
    }

    if (!s_mechfb_home_touched_dev.count) {
        s_mechfb_home_touched_dev.count = (int *) gizmo_gpu_alloc_device(2u * sizeof(int), "mechfb_home_touched_dev_hdr");
        if (!s_mechfb_home_touched_dev.count) { return false; }
    }
    if (n > s_mechfb_home_touched_dev.cap || !s_mechfb_home_touched_dev.indices) {
        if (s_mechfb_home_touched_dev.indices) {
            try { Kokkos::DefaultExecutionSpace().fence("mechfb_home_touched_dev_regrow"); } catch (...) {}
            gizmo_gpu_free_device_unfenced(s_mechfb_home_touched_dev.indices);
            s_mechfb_home_touched_dev.indices = nullptr;
            s_mechfb_home_touched_dev.cap = 0;
        }
        int ht_alloc_n = grow_n;
        int *idx = (int *) gizmo_gpu_alloc_device((size_t)ht_alloc_n * sizeof(int), "mechfb_home_touched_dev");
        if (!idx && ht_alloc_n > n) {
            ht_alloc_n = n;
            idx = (int *) gizmo_gpu_alloc_device((size_t)ht_alloc_n * sizeof(int), "mechfb_home_touched_dev");
        }
        if (!idx) { return false; }
        s_mechfb_home_touched_dev.indices = idx;
        s_mechfb_home_touched_dev.cap     = ht_alloc_n;
    }
    return true;
}

static bool mechfb_dev_ensure_local_in(int n_act) {
    if (n_act <= 0) { return true; }
    const int max_retain = (int)(MECHFB_LOCAL_RETAIN_MAX_BYTES / sizeof(MechFBLocalIn));
    int want = (n_act < 256) ? 256 : n_act;
    if (want > max_retain && n_act <= max_retain) { want = max_retain; }
    if (n_act > s_mechfb_local_in_dev_cap || !s_mechfb_local_in_dev) {
        if (s_mechfb_local_in_dev) {
            try { Kokkos::DefaultExecutionSpace().fence("mechfb_local_in_dev_grow"); } catch (...) {}
            gizmo_gpu_free_device_unfenced(s_mechfb_local_in_dev);
            s_mechfb_local_in_dev = nullptr;
            s_mechfb_local_in_dev_cap = 0;
        }
        int alloc_n = want;
        auto *d = (MechFBLocalIn *) gizmo_gpu_alloc_device((size_t)alloc_n * sizeof(MechFBLocalIn), "mechfb_local_in_dev");
        if (!d && alloc_n > n_act) {
            alloc_n = n_act;
            d = (MechFBLocalIn *) gizmo_gpu_alloc_device((size_t)alloc_n * sizeof(MechFBLocalIn), "mechfb_local_in_dev");
        }
        if (!d) { return false; }
        s_mechfb_local_in_dev     = d;
        s_mechfb_local_in_dev_cap = alloc_n;
    }
    if (n_act > s_mechfb_local_in_pin_cap || !s_mechfb_local_in_pin) {
        if (s_mechfb_local_in_pin) {
            try { Kokkos::DefaultExecutionSpace().fence("mechfb_local_in_pin_grow"); } catch (...) {}
            gizmo_gpu_free_pinned_host(s_mechfb_local_in_pin);
            gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)((size_t)s_mechfb_local_in_pin_cap * sizeof(MechFBLocalIn)));
            s_mechfb_local_in_pin = nullptr;
            s_mechfb_local_in_pin_cap = 0;
        }
        int alloc_n = want;
        auto *h = (MechFBLocalIn *) gizmo_gpu_alloc_pinned_host((size_t)alloc_n * sizeof(MechFBLocalIn), "mechfb_local_in_pin");
        if (!h && alloc_n > n_act) {
            alloc_n = n_act;
            h = (MechFBLocalIn *) gizmo_gpu_alloc_pinned_host((size_t)alloc_n * sizeof(MechFBLocalIn), "mechfb_local_in_pin");
        }
        if (!h) { return false; }
        s_mechfb_local_in_pin     = h;
        s_mechfb_local_in_pin_cap = alloc_n;
        gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, (long long)((size_t)alloc_n * sizeof(MechFBLocalIn)));
    }
    return true;
}

static bool mechfb_dev_ensure_ghost_plane(int num_ghosts_now) {
    if (!mechfb_dev_ensure_hdr_pin()) { return false; }
    if (num_ghosts_now <= 0) { return true; }
    if (num_ghosts_now > s_mechfb_d_gas_iter_dev_cap || !s_mechfb_d_gas_iter_dev) {
        if (s_mechfb_d_gas_iter_dev) {
            try { Kokkos::DefaultExecutionSpace().fence("mechfb_d_gas_iter_dev_grow"); } catch (...) {}
            gizmo_gpu_free_device_unfenced(s_mechfb_d_gas_iter_dev);
            s_mechfb_d_gas_iter_dev = nullptr;
            s_mechfb_d_gas_iter_dev_cap = 0;
        }
        auto *buf = (MechFBGasDelta *) gizmo_gpu_alloc_device((size_t)num_ghosts_now * sizeof(MechFBGasDelta), "mechfb_d_gas_iter_dev");
        if (!buf) { return false; }
        try {
            const Kokkos::DefaultExecutionSpace exec;
            Kokkos::parallel_for("mechfb_d_gas_iter_dev_zero", Kokkos::RangePolicy<>(exec, 0, num_ghosts_now),
                KOKKOS_LAMBDA(const int g) {
                    mechfb_writeback_detail::mechfb_gas_delta_zero(&buf[g]);
                });
            exec.fence("mechfb_d_gas_iter_dev_zero");
            if (gizmo_gpu_check_last_error("mechfb_d_gas_iter_dev_zero", num_ghosts_now, 0)) {
                gizmo_gpu_free_device_unfenced(buf);
                return false;
            }
        } catch (...) {
            try { Kokkos::DefaultExecutionSpace().fence("mechfb_d_gas_iter_dev_zero_err"); } catch (...) {}
            gizmo_gpu_free_device_unfenced(buf);
            return false;
        }
        s_mechfb_d_gas_iter_dev     = buf;
        s_mechfb_d_gas_iter_dev_cap = num_ghosts_now;
    }
    if (!s_mechfb_ghost_touched_dev.count) {
        s_mechfb_ghost_touched_dev.count = (int *) gizmo_gpu_alloc_device(2u * sizeof(int), "mechfb_ghost_touched_dev_hdr");
        if (!s_mechfb_ghost_touched_dev.count) { return false; }
    }
    if (num_ghosts_now > s_mechfb_ghost_touched_dev.cap || !s_mechfb_ghost_touched_dev.indices) {
        if (s_mechfb_ghost_touched_dev.indices) {
            try { Kokkos::DefaultExecutionSpace().fence("mechfb_ghost_touched_dev_grow"); } catch (...) {}
            gizmo_gpu_free_device_unfenced(s_mechfb_ghost_touched_dev.indices);
            s_mechfb_ghost_touched_dev.indices = nullptr;
            s_mechfb_ghost_touched_dev.cap = 0;
        }
        int *idx = (int *) gizmo_gpu_alloc_device((size_t)num_ghosts_now * sizeof(int), "mechfb_ghost_touched_dev");
        if (!idx) { return false; }
        s_mechfb_ghost_touched_dev.indices = idx;
        s_mechfb_ghost_touched_dev.cap     = num_ghosts_now;
    }
    return true;
}

static bool mechfb_dev_ensure_pack(int n_need) {
    if (n_need <= 0) { return true; }
    if (s_mechfb_pack_dev && s_mechfb_pack_dev_cap >= n_need) { return true; }
    if (s_mechfb_pack_dev) {
        try { Kokkos::DefaultExecutionSpace().fence("mechfb_pack_dev_grow"); } catch (...) {}
        gizmo_gpu_free_device_unfenced(s_mechfb_pack_dev);
        s_mechfb_pack_dev = nullptr;
        s_mechfb_pack_dev_cap = 0;
    }
    int want = (n_need < 1024) ? 1024 : n_need;
    const int max_retain = (int)(MECHFB_PACK_RETAIN_MAX_BYTES / sizeof(MechFBIndexedDelta));
    if (want > max_retain && n_need <= max_retain) { want = max_retain; }
    auto *p = (MechFBIndexedDelta *) gizmo_gpu_alloc_device((size_t)want * sizeof(MechFBIndexedDelta), "mechfb_pack_dev");
    if (!p && want > n_need) {
        want = n_need;
        p = (MechFBIndexedDelta *) gizmo_gpu_alloc_device((size_t)want * sizeof(MechFBIndexedDelta), "mechfb_pack_dev");
    }
    if (!p) { return false; }
    s_mechfb_pack_dev     = p;
    s_mechfb_pack_dev_cap = want;
    return true;
}

static void mechfb_dev_trim_oversized_transient(void) {
    if (s_mechfb_pack_dev && (size_t)s_mechfb_pack_dev_cap * sizeof(MechFBIndexedDelta) > MECHFB_PACK_RETAIN_MAX_BYTES) {
        gizmo_gpu_free_device_unfenced(s_mechfb_pack_dev);
        s_mechfb_pack_dev = nullptr;
        s_mechfb_pack_dev_cap = 0;
    }
    if (s_mechfb_local_in_dev && (size_t)s_mechfb_local_in_dev_cap * sizeof(MechFBLocalIn) > MECHFB_LOCAL_RETAIN_MAX_BYTES) {
        gizmo_gpu_free_device_unfenced(s_mechfb_local_in_dev);
        s_mechfb_local_in_dev = nullptr;
        s_mechfb_local_in_dev_cap = 0;
    }
    if (s_mechfb_local_in_pin && (size_t)s_mechfb_local_in_pin_cap * sizeof(MechFBLocalIn) > MECHFB_LOCAL_RETAIN_MAX_BYTES) {
        gizmo_gpu_free_pinned_host(s_mechfb_local_in_pin);
        gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)((size_t)s_mechfb_local_in_pin_cap * sizeof(MechFBLocalIn)));
        s_mechfb_local_in_pin = nullptr;
        s_mechfb_local_in_pin_cap = 0;
    }
}

static bool mechfb_dev_compact_and_zero(struct MechFBGasDelta *d_buf, int buf_len,
                                        struct MechFBTouchedList &d_tl, int *h_hdr,
                                        std::vector<MechFBIndexedDelta> &host_out,
                                        bool want_host_out,
                                        bool hdr_already_read) {
    host_out.clear();
    if (!d_buf || buf_len <= 0 || !d_tl.count || !h_hdr) { return true; }
    const Kokkos::DefaultExecutionSpace exec;
    auto zero_full_recovery = [&]() {
        try {
            Kokkos::parallel_for("mechfb_dev_zero_all_rec", Kokkos::RangePolicy<>(exec, 0, buf_len),
                KOKKOS_LAMBDA(const int j) {
                    mechfb_writeback_detail::mechfb_gas_delta_zero(&d_buf[j]);
                });
            (void) mechfb_dev_zero_touched_hdr(d_tl.count, h_hdr);
            exec.fence("mechfb_dev_zero_all_rec");
        } catch (...) {}
    };

    if (!hdr_already_read && !mechfb_dev_read_touched_hdr(d_tl.count, h_hdr)) {
        zero_full_recovery();
        return false;
    }
    const int cnt = h_hdr[0];
    const int ovf = h_hdr[1];
    if (cnt == 0 && ovf == 0) { return true; }

    const bool use_touched = (!ovf && cnt > 0 && cnt <= d_tl.cap && d_tl.indices != nullptr);
    const int *d_idx = d_tl.indices;
    if (!want_host_out) {
        try {
            if (use_touched) {
                Kokkos::parallel_for("mechfb_dev_zero_touched", Kokkos::RangePolicy<>(exec, 0, cnt),
                    KOKKOS_LAMBDA(const int k) {
                        const int j = d_idx[k];
                        if (j >= 0 && j < buf_len) {
                            mechfb_writeback_detail::mechfb_gas_delta_zero(&d_buf[j]);
                        }
                    });
            } else {
                Kokkos::parallel_for("mechfb_dev_zero_all", Kokkos::RangePolicy<>(exec, 0, buf_len),
                    KOKKOS_LAMBDA(const int j) {
                        mechfb_writeback_detail::mechfb_gas_delta_zero(&d_buf[j]);
                    });
            }
            if (!mechfb_dev_zero_touched_hdr(d_tl.count, h_hdr)) { return false; }
            exec.fence("mechfb_dev_zero_done");
            return !gizmo_gpu_check_last_error("mechfb_dev_zero", use_touched ? cnt : buf_len, 0);
        } catch (...) {
            zero_full_recovery();
            return false;
        }
    }

    try {
        int n_pack = 0;
        if (use_touched) {
            n_pack = cnt;
            if (!mechfb_dev_ensure_pack(n_pack)) {
                zero_full_recovery();
                return false;
            }
            MechFBIndexedDelta *d_pack = s_mechfb_pack_dev;
            Kokkos::parallel_for("mechfb_dev_pack_and_zero", Kokkos::RangePolicy<>(exec, 0, n_pack),
                KOKKOS_LAMBDA(const int k) {
                    const int j = d_idx[k];
                    if (j >= 0 && j < buf_len) {
                        d_pack[k].idx   = j;
                        d_pack[k].delta = d_buf[j];
                        mechfb_writeback_detail::mechfb_gas_delta_zero(&d_buf[j]);
                    } else {
                        d_pack[k].idx = -1;
                        mechfb_writeback_detail::mechfb_gas_delta_zero(&d_pack[k].delta);
                    }
                });
        } else {
            int n_nz = 0;
            Kokkos::parallel_reduce("mechfb_dev_count_nz", Kokkos::RangePolicy<>(exec, 0, buf_len),
                KOKKOS_LAMBDA(const int j, int &acc) {
                    if (d_buf[j].N_injected > 0) { acc += 1; }
                }, n_nz);
            n_pack = n_nz;
            if (n_pack > 0) {
                if (!mechfb_dev_ensure_pack(n_pack)) {
                    zero_full_recovery();
                    return false;
                }
                MechFBIndexedDelta *d_pack = s_mechfb_pack_dev;
                const int cap_pack = n_pack;
                Kokkos::parallel_scan("mechfb_dev_scan_pack_and_zero", Kokkos::RangePolicy<>(exec, 0, buf_len),
                    KOKKOS_LAMBDA(const int j, int &before, const bool final_pass) {
                        const int take = (d_buf[j].N_injected > 0) ? 1 : 0;
                        if (final_pass && take) {
                            if (before < cap_pack) {
                                d_pack[before].idx   = j;
                                d_pack[before].delta = d_buf[j];
                            }
                            mechfb_writeback_detail::mechfb_gas_delta_zero(&d_buf[j]);
                        }
                        before += take;
                    });
            }
        }
        if (!mechfb_dev_zero_touched_hdr(d_tl.count, h_hdr)) {
            zero_full_recovery();
            return false;
        }
        if (n_pack > 0) {
            host_out.resize((size_t)n_pack);
            Kokkos::deep_copy(
                exec,
                Kokkos::View<MechFBIndexedDelta*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    host_out.data(), (size_t)n_pack),
                Kokkos::View<const MechFBIndexedDelta*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    s_mechfb_pack_dev, (size_t)n_pack));
        }
        exec.fence("mechfb_dev_pack_d2h");
        if (gizmo_gpu_check_last_error("mechfb_dev_pack_and_zero", n_pack, 0)) {
            host_out.clear();
            return false;
        }
        return true;
    } catch (...) {
        host_out.clear();
        zero_full_recovery();
        return false;
    }
}

struct MechFBGasDelta *mechfb_get_persistent_gas_delta(int n_gas) {
    const bool use_host_plane = mechfb_use_discrete_dev_plane();
    const int n = (n_gas > 0) ? n_gas : 1;
    const int headroom = ((n >> 3) > 8192) ? (n >> 3) : 8192;
    int grow_n = (n <= INT_MAX - headroom) ? (n + headroom) : n;
    if (All.MaxPartGas > n && grow_n > All.MaxPartGas) { grow_n = All.MaxPartGas; }
    if (n > s_mechfb_gas_delta_cap || !s_mechfb_gas_delta || (s_mechfb_gas_delta_is_host != use_host_plane)) {
        if (s_mechfb_gas_delta) {
            if (s_mechfb_gas_delta_is_host) {
                delete[] s_mechfb_gas_delta;
            } else {
                try { Kokkos::DefaultExecutionSpace().fence("mechfb_gas_delta_regrow"); } catch (...) {}
                gizmo_gpu_free_shared(s_mechfb_gas_delta);
            }
            s_mechfb_gas_delta = nullptr;
            s_mechfb_gas_delta_cap = 0;
            s_mechfb_gas_delta_is_host = false;
        }
        int alloc_n = grow_n;
        size_t want_bytes = (size_t) alloc_n * sizeof(struct MechFBGasDelta);
        if (use_host_plane) {
            s_mechfb_gas_delta = new (std::nothrow) struct MechFBGasDelta[(size_t) alloc_n];
            if (!s_mechfb_gas_delta && alloc_n > n) {
                alloc_n = n;
                want_bytes = (size_t) alloc_n * sizeof(struct MechFBGasDelta);
                s_mechfb_gas_delta = new (std::nothrow) struct MechFBGasDelta[(size_t) alloc_n];
            }
            s_mechfb_gas_delta_is_host = (s_mechfb_gas_delta != nullptr);
        } else {
            s_mechfb_gas_delta = (struct MechFBGasDelta *) gizmo_gpu_alloc_shared(want_bytes, "mechfb_gas_delta");
            if (!s_mechfb_gas_delta && alloc_n > n) {
                alloc_n = n;
                want_bytes = (size_t) alloc_n * sizeof(struct MechFBGasDelta);
                s_mechfb_gas_delta = (struct MechFBGasDelta *) gizmo_gpu_alloc_shared(want_bytes, "mechfb_gas_delta");
            }
            s_mechfb_gas_delta_is_host = false;
        }
        if (!s_mechfb_gas_delta) {
            s_mechfb_gas_delta_cap = 0;
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "mechanical feedback: could not grow the per-cell deposit buffer to "
                     "%d cells (%.1f MB); no feedback is deposited",
                     n, (double) want_bytes / (1024.0 * 1024.0));
            gizmo_request_controlled_stop(7731, msg, __FILE__, __LINE__, __FUNCTION__);
            return nullptr;
        }
        struct MechFBGasDelta *buf = s_mechfb_gas_delta;
#ifdef _OPENMP
        const int zero_thr = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) alloc_n);
#pragma omp parallel for schedule(static) if(zero_thr)
#endif
        for (int j = 0; j < alloc_n; ++j) {
            mechfb_writeback_detail::mechfb_gas_delta_zero(&buf[j]);
        }
        s_mechfb_gas_delta_cap = alloc_n;
    }
    if (n > s_mechfb_home_touched.cap || !s_mechfb_home_touched.indices || !s_mechfb_home_touched.count
        || (s_mechfb_home_touched_is_host != use_host_plane)) {
        if (s_mechfb_home_touched.indices) {
            if (s_mechfb_home_touched_is_host) {
                delete[] s_mechfb_home_touched.indices;
            } else {
                try { Kokkos::DefaultExecutionSpace().fence("mechfb_home_touched_regrow"); } catch (...) {}
                gizmo_gpu_free_shared(s_mechfb_home_touched.indices);
            }
            s_mechfb_home_touched.indices = nullptr;
            s_mechfb_home_touched.cap = 0;
        }
        if (s_mechfb_home_touched.count && s_mechfb_home_touched_is_host != use_host_plane) {
            if (s_mechfb_home_touched_is_host) { delete[] s_mechfb_home_touched.count; }
            else                               { gizmo_gpu_free_shared(s_mechfb_home_touched.count); }
            s_mechfb_home_touched.count = nullptr;
        }
        int ht_alloc_n = grow_n;
        if (use_host_plane) {
            if (!s_mechfb_home_touched.count) {
                s_mechfb_home_touched.count = new (std::nothrow) int[2];
            }
            s_mechfb_home_touched.indices = new (std::nothrow) int[(size_t) ht_alloc_n];
            if (!s_mechfb_home_touched.indices && ht_alloc_n > n) {
                ht_alloc_n = n;
                s_mechfb_home_touched.indices = new (std::nothrow) int[(size_t) ht_alloc_n];
            }
            s_mechfb_home_touched_is_host = true;
        } else {
            if (!s_mechfb_home_touched.count) {
                s_mechfb_home_touched.count = (int *) gizmo_gpu_alloc_shared(2 * sizeof(int), "mechfb_home_touched_hdr");
            }
            s_mechfb_home_touched.indices = (int *) gizmo_gpu_alloc_shared((size_t) ht_alloc_n * sizeof(int), "mechfb_home_touched");
            if (!s_mechfb_home_touched.indices && ht_alloc_n > n) {
                ht_alloc_n = n;
                s_mechfb_home_touched.indices = (int *) gizmo_gpu_alloc_shared((size_t) ht_alloc_n * sizeof(int), "mechfb_home_touched");
            }
            s_mechfb_home_touched_is_host = false;
        }
        s_mechfb_home_touched.cap = (s_mechfb_home_touched.indices && s_mechfb_home_touched.count) ? ht_alloc_n : 0;
    }
    if (s_mechfb_home_touched.count) {
        s_mechfb_home_touched.count[0] = 0;
        s_mechfb_home_touched.count[1] = 0;
    }
    return s_mechfb_gas_delta;
}

static struct MechFBTouchedList mechfb_get_persistent_home_touched(void) {
    return s_mechfb_home_touched;
}

int mechfb_take_touched_local_gas(int **out_buf, int *out_count) {
    if (!mechfb_touched_usable(s_mechfb_home_touched)) {
        if (s_mechfb_home_touched.count) {
            s_mechfb_home_touched.count[0] = 0;
            s_mechfb_home_touched.count[1] = 0;
        }
        if (out_buf) *out_buf = nullptr;
        if (out_count) *out_count = 0;
        return 0;
    }
    const int n = s_mechfb_home_touched.count[0];
    s_mechfb_home_touched.count[0] = 0;
    s_mechfb_home_touched.count[1] = 0;
    if (n < 0 || n > s_mechfb_home_touched.cap) {
        if (out_buf) *out_buf = nullptr;
        if (out_count) *out_count = 0;
        return 0;
    }
    if (n > 1) { std::sort(s_mechfb_home_touched.indices, s_mechfb_home_touched.indices + n); }
    if (out_buf) *out_buf = s_mechfb_home_touched.indices;
    if (out_count) *out_count = n;
    return 1;
}

void mechfb_release_touched_tracker(void) {
    mechfb_writeback_detail::release_touched_flags();
    if (s_mechfb_gas_delta_dev || s_mechfb_home_touched_dev.indices || s_mechfb_home_touched_dev.count
        || s_mechfb_d_gas_iter_dev || s_mechfb_ghost_touched_dev.indices || s_mechfb_ghost_touched_dev.count
        || s_mechfb_local_in_dev || s_mechfb_local_in_pin || s_mechfb_pack_dev || s_mechfb_hdr_pin) {
        try { Kokkos::fence("mechfb_dev_plane_release"); } catch (...) {}
        if (s_mechfb_gas_delta_dev) { gizmo_gpu_free_device_unfenced(s_mechfb_gas_delta_dev); s_mechfb_gas_delta_dev = nullptr; }
        s_mechfb_gas_delta_dev_cap = 0;
        if (s_mechfb_home_touched_dev.indices) { gizmo_gpu_free_device_unfenced(s_mechfb_home_touched_dev.indices); s_mechfb_home_touched_dev.indices = nullptr; }
        if (s_mechfb_home_touched_dev.count)   { gizmo_gpu_free_device_unfenced(s_mechfb_home_touched_dev.count);   s_mechfb_home_touched_dev.count = nullptr; }
        s_mechfb_home_touched_dev.cap = 0;
        if (s_mechfb_d_gas_iter_dev) { gizmo_gpu_free_device_unfenced(s_mechfb_d_gas_iter_dev); s_mechfb_d_gas_iter_dev = nullptr; }
        s_mechfb_d_gas_iter_dev_cap = 0;
        if (s_mechfb_ghost_touched_dev.indices) { gizmo_gpu_free_device_unfenced(s_mechfb_ghost_touched_dev.indices); s_mechfb_ghost_touched_dev.indices = nullptr; }
        if (s_mechfb_ghost_touched_dev.count)   { gizmo_gpu_free_device_unfenced(s_mechfb_ghost_touched_dev.count);   s_mechfb_ghost_touched_dev.count = nullptr; }
        s_mechfb_ghost_touched_dev.cap = 0;
        if (s_mechfb_local_in_dev) { gizmo_gpu_free_device_unfenced(s_mechfb_local_in_dev); s_mechfb_local_in_dev = nullptr; }
        s_mechfb_local_in_dev_cap = 0;
        if (s_mechfb_local_in_pin) {
            gizmo_gpu_free_pinned_host(s_mechfb_local_in_pin);
            gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)((size_t)s_mechfb_local_in_pin_cap * sizeof(MechFBLocalIn)));
            s_mechfb_local_in_pin = nullptr;
        }
        s_mechfb_local_in_pin_cap = 0;
        if (s_mechfb_pack_dev) { gizmo_gpu_free_device_unfenced(s_mechfb_pack_dev); s_mechfb_pack_dev = nullptr; }
        s_mechfb_pack_dev_cap = 0;
        if (s_mechfb_hdr_pin) {
            gizmo_gpu_free_pinned_host(s_mechfb_hdr_pin);
            gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long)(4u * sizeof(int)));
            s_mechfb_hdr_pin = nullptr;
        }
    }
    s_mechfb_modea_dev_active         = false;
    s_mechfb_modea_dev_num_local_gas  = 0;
    s_mechfb_modea_dev_num_ghosts     = 0;
    s_mechfb_modea_dev_ghosts_drained = false;

    if (s_mechfb_home_touched.indices) {
        if (s_mechfb_home_touched_is_host) { delete[] s_mechfb_home_touched.indices; }
        else { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_home_touched.indices); }
        s_mechfb_home_touched.indices = nullptr;
    }
    if (s_mechfb_home_touched.count) {
        if (s_mechfb_home_touched_is_host) { delete[] s_mechfb_home_touched.count; }
        else { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_home_touched.count); }
        s_mechfb_home_touched.count = nullptr;
    }
    s_mechfb_home_touched.cap = 0;
    s_mechfb_home_touched_is_host = false;
    if (s_mechfb_ghost_touched.indices) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_ghost_touched.indices);
        s_mechfb_ghost_touched.indices = nullptr;
    }
    if (s_mechfb_ghost_touched.count) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_ghost_touched.count);
        s_mechfb_ghost_touched.count = nullptr;
    }
    s_mechfb_ghost_touched.cap = 0;
    if (s_mechfb_d_gas_iter) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_d_gas_iter);
        s_mechfb_d_gas_iter = nullptr;
        s_mechfb_d_gas_iter_cap = 0;
    }
    if (s_mechfb_local_in) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_local_in);
        s_mechfb_local_in = nullptr;
        s_mechfb_local_in_cap = 0;
    }
    if (s_mechfb_local_in_host) {
        delete[] s_mechfb_local_in_host;
        s_mechfb_local_in_host = nullptr;
        s_mechfb_local_in_host_cap = 0;
    }
    if (s_mechfb_gas_delta) {
        if (s_mechfb_gas_delta_is_host) { delete[] s_mechfb_gas_delta; }
        else { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_mechfb_gas_delta); }
        s_mechfb_gas_delta = nullptr;
        s_mechfb_gas_delta_cap = 0;
        s_mechfb_gas_delta_is_host = false;
    }
}

/* Host-callable single-cell reset (SSOT mechfb_gas_delta_zero); called on each
 * drained cell to keep the persistent buffer all-zero between steps. */
void mechfb_reset_one_gas_delta(struct MechFBGasDelta *p, int j) {
    mechfb_writeback_detail::mechfb_gas_delta_zero(&p[j]);
}

void mechfb_run_iterative(int *active_list, int num_active,
                          struct MechFBGasDelta *LocalGasMechFBInfoTemp,
                          int n_gas,
                          const int *active_modes, int num_active_modes) {
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if (num_active > 0) {
        /* mech_fb_local_fill reads P[i].DensityAroundParticle (FG_GRAD). */
        particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_GRAD), "mechfb_local_fill");
    }

    MechFBSpec::Aux aux;
    mechfb_populate_aux_initial(aux, LocalGasMechFBInfoTemp, n_gas,
                                active_modes, num_active_modes);

    NlrSubgroup sg{};
    sg.j_type_bitmask   = (1u << 0);
    sg.active_indices   = active_list;
    sg.num_active_local = num_active;

    neighbor_loop_args_iterative args{};
    static_cast<neighbor_loop_args&>(args) = nlr_default_args();
    args.P                   = P;
    args.CellP               = CellP;
    args.num_total           = NumPart;
    args.active_list         = active_list;
    args.num_active          = num_active;
    args.aux                 = &aux;
    args.num_subgroups       = 1;
    args.subgroups           = &sg;
    args.ghost_safety_factor = gizmo_ghost_safety_factor();

    run_neighbor_loop_iterative<MechFBSpec>(args);

    /* Guardrail: fence only if device kernels ran; host-only Mode B needs no GPU fence. */
    if (aux.used_device_path) { Kokkos::fence(); }
#ifdef OTH_P0_SCOREBOARD
    ++s_mechfb_run_calls;
    if (ThisTask == 0 && (s_mechfb_run_calls == 1 || (s_mechfb_run_calls % 128 == 0))) {
        printf("[MECHFB_RUN_SPLIT] rank=0 calls=%llu local_fill=%.4fs after_iter=%.4fs wb_end=%.4fs\n",
               s_mechfb_run_calls, s_mechfb_local_fill_s, s_mechfb_after_iter_s, s_mechfb_wb_end_s);
    }
#endif
}

/* ============================================================================
 * mechfb_eventrates_device — determine_where_SNe_occur on the device.
 * One scan over the step's active list clears every active particle's event counts and compacts the stellar
 * candidates; one reduction draws their events (mechfb_draw_events_core, the same body as the host loop) and sums
 * the six log-file values. Work and memory are O(N_active): the active ids come from the native device publication
 * when there is one (only the ids cross otherwise), and no particle record is read or written on the host.
 * ========================================================================== */
namespace mechfb_eventrate_detail {
#if defined(MECHFB_EVENTRATES_DEVICE_SUPPORTED)
struct EventSums {
    double diag[6];
    long bad_age_bins;
    int any_event;
    KOKKOS_INLINE_FUNCTION EventSums() : diag{0, 0, 0, 0, 0, 0}, bad_age_bins(0), any_event(0) {}
    KOKKOS_INLINE_FUNCTION EventSums &operator+=(const EventSums &o) {
        for (int q = 0; q < 6; ++q) {diag[q] += o.diag[q];}
        bad_age_bins += o.bad_age_bins;
        any_event |= o.any_event;
        return *this;
    }
};
#endif

struct SelectSummary {
    int count;
    int mode_mask;
    KOKKOS_INLINE_FUNCTION SelectSummary() : count(0), mode_mask(0) {}
    KOKKOS_INLINE_FUNCTION SelectSummary &operator+=(const SelectSummary &o) {
        count += o.count;
        mode_mask |= o.mode_mask;
        return *this;
    }
};

/* Active ids (filled only without a native publication), compacted candidates, and their count. Grown with
 * headroom and kept up to a cap, so steady stepping allocates nothing; a larger step's buffers are released. */
struct Scratch {
    int *ids = nullptr, *candidates = nullptr, *count = nullptr;
    int capacity = 0;
    void release() {
        gizmo_gpu_free_device(count);
        gizmo_gpu_free_device(candidates);
        gizmo_gpu_free_device(ids);
        *this = Scratch{};
    }
    bool ensure(int n) {
        if (n <= capacity) {return true;}
        release();
        const int grow = n + (n >> 3);
        ids        = (int *) gizmo_gpu_alloc_device((size_t) grow * sizeof(int), "mechfb_event_ids");
        candidates = ids ? (int *) gizmo_gpu_alloc_device((size_t) grow * sizeof(int), "mechfb_event_candidates") : nullptr;
        count      = candidates ? (int *) gizmo_gpu_alloc_device(sizeof(int), "mechfb_event_count") : nullptr;
        if (!count) {release(); return false;}
        capacity = grow;
        return true;
    }
};
static Scratch s_scratch;
static constexpr int SCRATCH_RETAIN_CAP = 2 * 1024 * 1024;
/* Releases scratch grown past the retention cap however the call leaves, an exception included. */
struct ScratchTrim {
    ~ScratchTrim() {if (s_scratch.capacity > SCRATCH_RETAIN_CAP) {s_scratch.release();}}
};
}  /* namespace mechfb_eventrate_detail */

namespace Kokkos {
#if defined(MECHFB_EVENTRATES_DEVICE_SUPPORTED)
template <> struct reduction_identity<mechfb_eventrate_detail::EventSums> {
    KOKKOS_FORCEINLINE_FUNCTION static mechfb_eventrate_detail::EventSums sum() {return mechfb_eventrate_detail::EventSums();}
};
#endif
template <> struct reduction_identity<mechfb_eventrate_detail::SelectSummary> {
    KOKKOS_FORCEINLINE_FUNCTION static mechfb_eventrate_detail::SelectSummary sum() {return mechfb_eventrate_detail::SelectSummary();}
};
}

static inline unsigned int mechfb_candidate_type_mask(void)
{
#if defined(SINGLE_STAR_SINK_DYNAMICS)
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
    return galsf_stellar_candidate_type_mask(All.ComovingIntegrationOn) | (1u << 5);
#else
    return ~1u;
#endif
#else
    return galsf_stellar_candidate_type_mask(All.ComovingIntegrationOn);
#endif
}

int mechfb_eventrates_device(double diag[6], long *bad_age_bins, int *any_event_out)
{
    if (any_event_out) {*any_event_out = 1;}
    if (!gizmo_controlled_stop_local_reason() && !step_active_has_any_type(mechfb_candidate_type_mask())) {
        for (int q = 0; q < 6; ++q) {diag[q] = 0.0;}
        if (bad_age_bins) {*bad_age_bins = 0;}
        if (any_event_out) {*any_event_out = 0;}
        return 1;
    }
#if defined(MECHFB_EVENTRATES_DEVICE_SUPPORTED)
    using namespace mechfb_eventrate_detail;
    if (gizmo_gpu_is_host_backend() || !gizmo_particle_storage_device_reads_in_place() || !P) {return 0;}
    StepActiveDeviceView step_active;
    const bool native = step_borrow_active_device(step_active);
    const int n_act = native ? step_active.count : (int) ActiveParticleList.size();
    if (n_act <= 0) {
        if (any_event_out) {*any_event_out = 0;}
        return 1;
    }  /* no active particle: nothing to clear or draw, the sums stay zero */
    /* Discrete device-resident storage stays on device for n_act >= 1024; tiny-N steps
     * (<1024) stay on the fast host scan to avoid ~20k launches / ~28k fences on quiet steps. */
    const bool allow_discrete = native
        && step_discrete_particle_storage()
        && n_act >= 1024
        && All.GPUParticleLoopOffloadMinCount != INT_MAX;
    if (!allow_discrete && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n_act)) {return 0;}
    const bool fused_small = native && (n_act <= 16384);
    ScratchTrim trim;
    (void) trim;
    if (!fused_small && !s_scratch.ensure(n_act)) {return 0;}
    try { GIZMO_GPU_ENSURE_ALL_FRESH(); } catch (...) {return 0;}

    using namespace particle_arena;
    FieldMask reads = fields(FG_GEOM) | fields(FG_TIMEBIN);  /* type, mass, identity+position (draw key); timestep */
#if defined(METALS) && defined(GALSF_FB_FIRE_STELLAREVOLUTION)
    reads |= fields(FG_THERM_COOL);  /* Metallicity: the stellar-evolution metallicity of the wind rates */
#endif
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    reads |= fields(FG_SINK);        /* dt_since_last_gas_search, the event interval of a sink */
#endif
    /* FG_STELLAR: StellarAge, IMF_NumMassiveStars and the SNe/MassReturn/RProcess/AgeDeposition event counts */
    DevicePhase phase = device_begin(reads, fields(FG_STELLAR), "mechfb_event_draws");
    struct particle_data *kp = phase.p;
    const int *d_in = native ? step_active.ids : s_scratch.ids;
    const Kokkos::DefaultExecutionSpace exec;
    EventSums sums;
    bool ok = false, mutated = false;
    try {
        if (fused_small) {
            mutated = true;
            Kokkos::parallel_reduce("mechfb_event_draws_fused", Kokkos::RangePolicy<>(exec, 0, n_act),
                                    KOKKOS_LAMBDA(const int k, EventSums &acc) {
                const int i = d_in[k];
                mechfb_clear_events_core(i, kp);
                if (!mechfb_event_candidate_core(i, kp)) {return;}
                double d[6] = {0, 0, 0, 0, 0, 0};
                acc.bad_age_bins += mechfb_draw_events_core(i, kp, d);
                for (int q = 0; q < 6; ++q) {acc.diag[q] += d[q];}
                acc.any_event |= mechfb_has_any_event_core(i, kp);
            }, Kokkos::Sum<EventSums>(sums));
        } else {
            int *d_cand = s_scratch.candidates;
            int *d_count = s_scratch.count;
            if (!native) {
                Kokkos::deep_copy(exec,
                                  Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(s_scratch.ids, (size_t) n_act),
                                  Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ActiveParticleList.data(), (size_t) n_act));
            }
            mutated = true;
            Kokkos::parallel_scan("mechfb_event_candidates", Kokkos::RangePolicy<>(exec, 0, n_act),
                                  KOKKOS_LAMBDA(const int k, int &before, const bool final_pass) {
                const int i = d_in[k];
                const int candidate = mechfb_event_candidate_core(i, kp);
                if (final_pass) {
                    mechfb_clear_events_core(i, kp);
                    if (candidate) {d_cand[before] = i;}
                    if (k == n_act - 1) {d_count[0] = before + candidate;}
                }
                before += candidate;
            });
            Kokkos::parallel_reduce("mechfb_event_draws", Kokkos::RangePolicy<>(exec, 0, n_act),
                                    KOKKOS_LAMBDA(const int k, EventSums &acc) {
                if (k >= d_count[0]) {return;}
                const int idx = d_cand[k];
                double d[6] = {0, 0, 0, 0, 0, 0};
                acc.bad_age_bins += mechfb_draw_events_core(idx, kp, d);
                for (int q = 0; q < 6; ++q) {acc.diag[q] += d[q];}
                acc.any_event |= mechfb_has_any_event_core(idx, kp);
            }, Kokkos::Sum<EventSums>(sums));
        }
        ok = !gizmo_gpu_check_last_error("mechfb_event_draws", n_act, 0);
    } catch (const std::exception &) {
        try { exec.fence("mechfb_event_draws_failed"); } catch (...) {
            /* Pending kernels can still touch the active list, scratch and particle fields.
               Do not release the phase or enter collective cleanup with a live queue. */
            gizmo_fatal_hard_exit_reviewed(90009003, "mechfb_eventrates_device: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        ok = false;
    }
    device_end(phase);
    if (!ok) {
        if (!mutated) {return 0;}
        /* event counts may be partly cleared or drawn: replaying them on the host would draw twice */
        gizmo_request_controlled_stop(7732, "mechfb_eventrates_device: device event draws failed after clearing event counts",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    for (int q = 0; q < 6; ++q) {diag[q] = sums.diag[q];}
    *bad_age_bins = sums.bad_age_bins;
    if (any_event_out) {*any_event_out = (sums.any_event != 0) ? 1 : 0;}
    return 1;
#else
    (void) diag; (void) bad_age_bins; (void) any_event_out;
    return 0;
#endif
}

int mechfb_filter_event_candidates_device(int **selected_out, int *num_selected_out)
{
    if (selected_out) {*selected_out = nullptr;}
    if (num_selected_out) {*num_selected_out = 0;}
    if (!selected_out || !num_selected_out) {return 0;}
    if (!gizmo_controlled_stop_local_reason() && !step_active_has_any_type(mechfb_candidate_type_mask())) {
        return 1;
    }
    {
        const unsigned int star_mask = galsf_stellar_candidate_type_mask(All.ComovingIntegrationOn);
        const unsigned int cand_mask = mechfb_candidate_type_mask();
        unsigned int active_mask = ~0u;
        const bool receipt_ok = step_active_receipt_type_mask(active_mask);
        const unsigned int extra_mask = cand_mask & ~(star_mask | (1u << 5));
        const int *bucket_ids = nullptr;
        int bucket_n = 0;
        const bool got_bucket = ((cand_mask & (1u << 5)) != 0u)
            ? step_borrow_active_stars_and_sinks(bucket_ids, bucket_n, star_mask)
            : step_borrow_active_stars(bucket_ids, bucket_n, star_mask);
        if (receipt_ok && (active_mask & extra_mask) == 0u && got_bucket) {
            if (bucket_n == 0) {return 1;}
            int *h_sel = (int *) malloc((size_t) bucket_n * sizeof(int));
            if (h_sel) {
                memcpy(h_sel, bucket_ids, (size_t) bucket_n * sizeof(int));
                *selected_out = h_sel;
                *num_selected_out = bucket_n;
                return 1;
            }
        }
    }
    using namespace mechfb_eventrate_detail;
    if (gizmo_gpu_is_host_backend() || !gizmo_particle_storage_device_reads_in_place() || !P) {return 0;}
    StepActiveDeviceView step_active;
    const bool native = step_borrow_active_device(step_active);
    if (!native) {return 0;}
    const int n_act = step_active.count;
    if (n_act <= 0) {return 1;}
    const bool allow_discrete = step_discrete_particle_storage()
        && n_act >= 256
        && All.GPUParticleLoopOffloadMinCount != INT_MAX;
    if (!allow_discrete && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n_act)) {return 0;}
    try { GIZMO_GPU_ENSURE_ALL_FRESH(); } catch (...) {return 0;}

    using namespace particle_arena;
    DevicePhase phase = device_begin(fields(FG_GEOM), 0, "mechfb_event_filter");
    const struct particle_data *kp = phase.p;
    const int *d_in = step_active.ids;
    const Kokkos::DefaultExecutionSpace exec;
    int n_cand = 0;
    int *h_sel = nullptr;
    bool ok = false;
    ScratchTrim trim;
    (void) trim;
    try {
        Kokkos::parallel_reduce("mechfb_event_filter_count", Kokkos::RangePolicy<>(exec, 0, n_act),
                                KOKKOS_LAMBDA(const int k, int &acc) {
            const int tp = kp[d_in[k]].Type;
#if defined(SINGLE_STAR_SINK_DYNAMICS) && !defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
            acc += (tp != 0) ? 1 : 0;
#else
            acc += (tp > 1) ? 1 : 0;
#endif
        }, n_cand);
        if (!gizmo_gpu_check_last_error("mechfb_event_filter_count", n_act, 0)
            && n_cand >= 0 && n_cand <= n_act) {
            if (n_cand == 0) {
                ok = true;
            } else if (s_scratch.ensure(n_cand)) {
                int *d_sel = s_scratch.candidates;
                int *d_cnt = s_scratch.count;
                const int cap_sel = n_cand;
                Kokkos::parallel_scan("mechfb_event_filter_compact", Kokkos::RangePolicy<>(exec, 0, n_act),
                                      KOKKOS_LAMBDA(const int k, int &before, const bool final_pass) {
                    const int i = d_in[k];
                    const int tp = kp[i].Type;
#if defined(SINGLE_STAR_SINK_DYNAMICS) && !defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
                    const int take = (tp != 0) ? 1 : 0;
#else
                    const int take = (tp > 1) ? 1 : 0;
#endif
                    if (final_pass) {
                        if (take && before < cap_sel) {d_sel[before] = i;}
                        if (k == n_act - 1) {d_cnt[0] = before + take;}
                    }
                    before += take;
                });
                h_sel = (int *) malloc((size_t) n_cand * sizeof(int));
                int h_cnt = -1;
                if (h_sel) {
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_sel, (size_t) n_cand),
                                      Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_sel, (size_t) n_cand));
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&h_cnt),
                                      Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt));
                    exec.fence("mechfb_event_filter_d2h");
                    ok = (!gizmo_gpu_check_last_error("mechfb_event_filter_compact", n_cand, 0) && h_cnt == n_cand);
                }
            }
        }
    } catch (const std::exception &) {
        try { exec.fence("mechfb_event_filter_err"); } catch (...) {}
        ok = false;
    }
    device_end(phase);
    if (!ok) {
        free(h_sel);
        return 0;
    }
    *selected_out = h_sel;
    *num_selected_out = n_cand;
    return 1;
}

int mechfb_select_active_device_will_admit(int n_act)
{
    if (gizmo_controlled_stop_local_reason()) {return 0;}
    if (!step_active_has_any_type(mechfb_candidate_type_mask())) {return 1;}
#if !(defined(SINGLE_STAR_FB_WINDS) && defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION))
    {
        /* Type-2/3 cosmological DM event counters remain zero, matching mechfb_candidate_type_mask(). */
        const unsigned int star_mask = galsf_stellar_candidate_type_mask(All.ComovingIntegrationOn);
        const unsigned int cand_mask = mechfb_candidate_type_mask();
        const unsigned int extra_mask = cand_mask & ~(star_mask | (1u << 5) | 3u);
        unsigned int active_mask = ~0u;
        const int *bucket_ids = nullptr;
        int bucket_n = 0;
        const bool got_bucket = ((cand_mask & (1u << 5)) != 0u)
            ? step_borrow_active_stars_and_sinks(bucket_ids, bucket_n, star_mask)
            : step_borrow_active_stars(bucket_ids, bucket_n, star_mask);
        if (step_active_receipt_type_mask(active_mask)
            && (active_mask & extra_mask) == 0u
            && got_bucket
            && (bucket_n == 0 || !step_discrete_particle_storage() || bucket_n <= 256)) {
            return 1;
        }
    }
    if (gizmo_gpu_is_host_backend() || !gizmo_particle_storage_device_reads_in_place() || !P) {return 0;}
    if (n_act <= 0) {return 1;}
    /* Discrete device-resident storage stays on device for n_act >= 256 when non-gas
     * particles are active; gas-only steps already return in O(1) above. */
    const bool allow_discrete = step_discrete_particle_storage()
        && n_act >= 256
        && All.GPUParticleLoopOffloadMinCount != INT_MAX;
    return (allow_discrete || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n_act)) ? 1 : 0;
#else
    (void) n_act;
    return 0;
#endif
}

int mechfb_select_active_device(int **selected_out, int *num_selected_out,
                                int mode_loc[6], int max_modes)
{
    if (selected_out) {*selected_out = nullptr;}
    if (num_selected_out) {*num_selected_out = 0;}
    for (int m = 0; m < 6; ++m) {mode_loc[m] = 0;}
    if (!gizmo_controlled_stop_local_reason() && !step_active_has_any_type(mechfb_candidate_type_mask())) {
        return 1;
    }
#if !(defined(SINGLE_STAR_FB_WINDS) && defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION))
    using namespace mechfb_eventrate_detail;
    if (!selected_out || !num_selected_out || max_modes < 2 || max_modes > 6) {return 0;}
    {
        /* Type-2/3 cosmological DM event counters remain zero, matching mechfb_candidate_type_mask(). */
        const unsigned int star_mask = galsf_stellar_candidate_type_mask(All.ComovingIntegrationOn);
        const unsigned int cand_mask = mechfb_candidate_type_mask();
        const unsigned int extra_mask = cand_mask & ~(star_mask | (1u << 5) | 3u);
        unsigned int active_mask = ~0u;
        const int *bucket_ids = nullptr;
        int bucket_n = 0;
        const bool got_bucket = ((cand_mask & (1u << 5)) != 0u)
            ? step_borrow_active_stars_and_sinks(bucket_ids, bucket_n, star_mask)
            : step_borrow_active_stars(bucket_ids, bucket_n, star_mask);
        if (step_active_receipt_type_mask(active_mask)
            && (active_mask & extra_mask) == 0u
            && got_bucket
            && (bucket_n == 0 || !step_discrete_particle_storage() || bucket_n <= 256)) {
            if (bucket_n == 0) {return 1;}
            gpu_finish_second_halfstep_kick();
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
            selfshield_finish_async();
#endif
            using namespace particle_arena;
            FieldMask reads = fields(FG_GEOM) | fields(FG_HYDRO_PRIM) | fields(FG_STELLAR);
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
            reads |= fields(FG_TIMEBIN);
#endif
            wait_host_ready(reads, "mechfb_select_active_bucket");
            int *h_sel = (int *) malloc((size_t) bucket_n * sizeof(int));
            if (h_sel) {
                int n_sel = 0;
                for (int k = 0; k < bucket_n; ++k) {
                    const int i = bucket_ids[k];
                    if (mechanical_fb_star_active_check(i, -2, P)) {
                        h_sel[n_sel++] = i;
                        mode_loc[0] = 1;
                        mode_loc[1] = 1;
                        if (max_modes > 2 && !mode_loc[2] && mechanical_fb_star_active_check(i, 0, P)) {mode_loc[2] = 1;}
                        if (max_modes > 3 && !mode_loc[3] && mechanical_fb_star_active_check(i, 1, P)) {mode_loc[3] = 1;}
                        if (max_modes > 4 && !mode_loc[4] && mechanical_fb_star_active_check(i, 2, P)) {mode_loc[4] = 1;}
                        if (max_modes > 5 && !mode_loc[5] && mechanical_fb_star_active_check(i, 3, P)) {mode_loc[5] = 1;}
                    }
                }
                if (n_sel == 0) {free(h_sel); h_sel = nullptr;}
                *selected_out = h_sel;
                *num_selected_out = n_sel;
                return 1;
            }
        }
    }
    StepActiveDeviceView step_active;
    const bool native = step_borrow_active_device(step_active);
    if (!native) {return 0;}
    const int n_act = step_active.count;
    if (n_act <= 0) {return 1;}
    if (!mechfb_select_active_device_will_admit(n_act)) {return 0;}
    try { GIZMO_GPU_ENSURE_ALL_FRESH(); } catch (...) {return 0;}

    using namespace particle_arena;
    FieldMask reads = fields(FG_GEOM) | fields(FG_HYDRO_PRIM) | fields(FG_STELLAR);
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    reads |= fields(FG_TIMEBIN);
#endif
    DevicePhase phase = device_begin(reads, 0, "mechfb_select_active");
    struct particle_data *kp = phase.p;
    const int *d_in = step_active.ids;
    const Kokkos::DefaultExecutionSpace exec;
    SelectSummary summary;
    int *h_sel = nullptr;
    bool ok = false;
    ScratchTrim trim;
    (void) trim;
    try {
        Kokkos::parallel_reduce("mechfb_select_probe", Kokkos::RangePolicy<>(exec, 0, n_act),
                                KOKKOS_LAMBDA(const int k, SelectSummary &acc) {
            const int i = d_in[k];
            if (mechanical_fb_star_active_check(i, -2, kp)) {
                acc.count += 1;
                int mask = (1 << 0) | (1 << 1);
                if (max_modes > 2 && mechanical_fb_star_active_check(i, 0, kp)) {mask |= (1 << 2);}
                if (max_modes > 3 && mechanical_fb_star_active_check(i, 1, kp)) {mask |= (1 << 3);}
                if (max_modes > 4 && mechanical_fb_star_active_check(i, 2, kp)) {mask |= (1 << 4);}
                if (max_modes > 5 && mechanical_fb_star_active_check(i, 3, kp)) {mask |= (1 << 5);}
                acc.mode_mask |= mask;
            }
        }, Kokkos::Sum<SelectSummary>(summary));
        if (!gizmo_gpu_check_last_error("mechfb_select_probe", n_act, 0)
            && summary.count >= 0 && summary.count <= n_act) {
            if (summary.count == 0) {
                ok = true;
            } else if (s_scratch.ensure(summary.count)) {
                int *d_sel = s_scratch.candidates;
                int *d_cnt = s_scratch.count;
                const int cap_sel = summary.count;
                Kokkos::parallel_scan("mechfb_select_compact", Kokkos::RangePolicy<>(exec, 0, n_act),
                                      KOKKOS_LAMBDA(const int k, int &before, const bool final_pass) {
                    const int i = d_in[k];
                    const int take = mechanical_fb_star_active_check(i, -2, kp) ? 1 : 0;
                    if (final_pass) {
                        if (take && before < cap_sel) {d_sel[before] = i;}
                        if (k == n_act - 1) {d_cnt[0] = before + take;}
                    }
                    before += take;
                });
                h_sel = (int *) malloc((size_t) summary.count * sizeof(int));
                int h_cnt = -1;
                if (h_sel) {
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_sel, (size_t) summary.count),
                                      Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_sel, (size_t) summary.count));
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&h_cnt),
                                      Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt));
                    exec.fence("mechfb_select_compact_d2h");
                    ok = (!gizmo_gpu_check_last_error("mechfb_select_compact", summary.count, 0) && h_cnt == summary.count);
                }
            }
        }
    } catch (const std::exception &) {
        try { exec.fence("mechfb_select_active_err"); } catch (...) {}
        ok = false;
    }
    device_end(phase);
    if (!ok) {
        free(h_sel);
        return 0;
    }
    for (int m = 0; m < max_modes; ++m) {
        mode_loc[m] = (summary.mode_mask & (1 << m)) ? 1 : 0;
    }
    *selected_out = h_sel;
    *num_selected_out = summary.count;
    return 1;
#else
    (void) max_modes;
    return 0;
#endif
}

void mechfb_eventrates_release(void)
{
    mechfb_eventrate_detail::s_scratch.release();
}

#endif /* GALSF_FB_MECHANICAL */
