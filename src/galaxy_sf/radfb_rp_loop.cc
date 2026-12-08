/* galaxy_sf/radfb_rp_loop.cc — host-only hooks for RadFBRPSpec.
 *
 * Inline pair body (radfb_rp_pair_kick), structs, and KOKKOS_INLINE_FUNCTION
 * hooks live in radfb_rp_loop.h so they inline from device kernels (Mode A)
 * and host walkers (Mode B). This translation unit holds
 * host-only hooks: is_active (defensive cosmo-aware Type filter), per-active
 * radius, per-call scalars capture (NlrCommonScalars + host-precomputed unit
 * factors via nlr_host_all_ptr), populate/cleanup_device_context (UVM staging
 * for per_active_local), reset_per_iter_device_context (sets Aux::iter_index
 * + ctx.iter_index_snapshot — THE single source of truth for iter-gated
 * writeback), apply_active_writeback (source-side jet_momentum_used decrement
 * under STELLAREVOLUTION>2), merge_accum (sum wt_sum + sum jet_momentum_used),
 * and after_iter (iter 0 stages accum.wt_sum / wt_area into the source's own
 * entry of ctx.per_active_local, which iter 1's kernels read, and returns
 * Converged/NeedsMore; iter 1 always Converged — no P/CellP writes).
 *
 * Also holds: ghost-writeback bundle (PARTICLE_ADD_VEC3 on Vel/dp +
 * GAS_ADD_VEC3 on VelPred — new generic op landed for this port), and the
 * four ghost-writeback hook bodies (all gated by Aux::iter_index — iter 0
 * no-ops on every rank for collective symmetry; iter 1 fires the bundle).
 *
 * Also holds: radfb_rp_local_fill (the CPU stochastic gate — SSOT, called
 * by the toplevel in radfb_local.cc::radiation_pressure_winds_consolidated;
 * NOT called via Spec::is_active because is_active is a bool predicate and
 * the gate produces per-source LocalIn + search-radius payload).
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"  /* MUST precede allvars.h: installs device-pass `#define All AllDeviceMirror` redirect before cell_data.h is parsed */
#include "../declarations/allvars.h"
#include "../declarations/gpu_numeric_macros.h"
#include "../declarations/constants.h"           /* UNIT_*_IN_* macros (host-side use only) */
#include "../core/proto.h"
#include "../mesh/kernel.h"                       /* MUST precede radfb_rp_loop.h (no include guards) */
#include "../mesh/ghost_writeback.h"
#include "../mesh/ghost_writeback_ops.h"
#include "../mesh/ghost_symlist_lifecycle.h"   /* gizmo_ghost_safety_factor */
#include "radfb_rp_loop.h"
#include "../declarations/gpu_dispatch_templates.h"   /* gizmo_gpu_kernel_launch_reduce */
#include "../system/loop_routes.h"               /* OUTPUT_LOOP_ROUTES */
#ifdef SGCHEM
#include "../cooling/sgchem/sgchem_dust_to_gas.h"   /* device-callable dust-to-gas ratio (read only) */
#endif

#ifdef GALSF_FB_FIRE_RT_LOCALRP

/* ============================================================================
 * DEFENSIVE ACTIVE PREDICATE
 *
 * NOT a stochastic gate — that lives in radfb_rp_local_fill (below) and runs
 * in the toplevel BEFORE the runner call. This predicate is a belt-and-
 * suspenders cosmo-aware Type re-check, NEVER invoked via
 * nlr_build_active_list (which would re-evaluate over un-gated
 * ActiveParticleList and re-include non-firing sources). The toplevel hands
 * the runner a pre-built active_src array of already-gated sources.
 * ========================================================================== */

bool RadFBRPSpec::is_active(int i)
{
    /* Host-only function in a GPU TU. Under the per-TU AllDeviceMirror
     * scheme bare `All.*` here is now safe (device-pass-only macro), but
     * the canonical out-of-line accessor is retained as explicit-intent
     * documentation. */
    const struct global_data_all_processes *HostAll = gizmo_host_all_ptr();
    if (!is_galsf_stellar_candidate_type(P[i].Type, HostAll->ComovingIntegrationOn)) return false; // stellar-candidate type (see proto.h)
    if (P[i].Mass <= 0 || !isfinite((double)P[i].Mass)) return false;
    if (P[i].KernelRadius <= 0) return false;
    if (P[i].DensityAroundParticle <= 0) return false;
    return true;
}

/* ============================================================================
 * HOST HOOKS
 * ========================================================================== */

double RadFBRPSpec::search_radius(const neighbor_loop_args& args,
                                   int active_slot, int /*i*/)
{
    /* Search radius is RtauMax, pre-computed by radfb_rp_local_fill and
     * carried in per-active LocalIn (which was populated host-side in
     * populate_device_context's memcpy from aux->host_locals). */
    Aux *aux = nlr_aux<RadFBRPSpec>(args);
    if (aux == nullptr || aux->host_locals == nullptr) return 0.0;
    return (double)aux->host_locals[active_slot].KernelRadius;
}

/* radfb_rp_build_call_scalars — SSOT for per-call cosmology + unit-conversion
 * struct. Reads All.* exclusively via the canonical nlr_host_all_ptr()
 * accessor (feedback_all_dev_trap_host_side rule). Pair kernel reads NO
 * All.* / UNIT_* macros directly — all such reads route through scalars.
 * (NOTE: rt_kappa, called from inside the pair body, retains its own
 * legacy All.* reach. That is NOT a regression — matches legacy
 * radfb_local_gpu.cc behavior.) */
RadFBRPCallScalars radfb_rp_build_call_scalars(void)
{
    const struct global_data_all_processes *h = nlr_host_all_ptr();
    RadFBRPCallScalars scalars;
    scalars.common = nlr_common_scalars_from_all();

    scalars.rp_renorm      = (double)h->RP_Local_Momentum_Renormalization;

    /* dv cap = 1e4 km/s in code units. Macro UNIT_VEL_IN_KMS expands to
     * (h->UnitVelocity_in_cm_per_s / 1.e5). Pre-evaluate host-side via *h. */
    const double unit_vel_in_kms = h->UnitVelocity_in_cm_per_s / 1.e5;
    scalars.dv_cap_codeunits = 1.0e4 / unit_vel_in_kms;

    scalars.rng_ti_counter = (uint64_t)h->Ti_Current;

#ifdef SINK_WIND_SPAWN
    scalars.spawned_wind_cell_id = h->SpawnedWindCellID;
#endif

    return scalars;
}

RadFBRPSpec::CallScalars
RadFBRPSpec::populate_call_scalars(const neighbor_loop_args& /*args*/)
{
    return radfb_rp_build_call_scalars();
}

/* ============================================================================
 * DEVICE-CONTEXT LIFECYCLE
 *
 * populate allocates a UVM array of RadFBRPLocalIn[N] and copies in from
 * args.aux->host_locals. cleanup frees it.
 * ========================================================================== */

/* Persistent grow-only SharedSpace staging buffer up to an explicit retention cap (4 MiB):
 * avoids per-step hipMallocManaged/hipFree churn on tiny/medium steps without parking
 * large-step peaks permanently. Calls above the cap allocate/free per call. */
static const size_t    RADFB_RP_LOCAL_RETAIN_MAX_BYTES = 4ULL * 1024ULL * 1024ULL;
static RadFBRPLocalIn *s_radfb_local_in = nullptr;
static int             s_radfb_local_in_cap = 0;

void radfb_rp_release_persistent_buffers(void)
{
    if (s_radfb_local_in) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_radfb_local_in);
        s_radfb_local_in = nullptr;
    }
    s_radfb_local_in_cap = 0;
}

void RadFBRPSpec::populate_device_context(const neighbor_loop_args& args,
                                           DeviceContext& ctx)
{
    ctx.iter_index_snapshot  = 0;     /* will be refreshed by reset_per_iter on every iter */

    Aux *aux = nlr_aux<RadFBRPSpec>(args);
    const int N = args.num_active;
    if (N <= 0 || aux == nullptr || aux->host_locals == nullptr) {
        ctx.per_active_local = nullptr;
        return;
    }
    const size_t need_bytes = (size_t) N * sizeof(RadFBRPLocalIn);
    RadFBRPLocalIn *uvm = nullptr;
    if (need_bytes <= RADFB_RP_LOCAL_RETAIN_MAX_BYTES) {
        if (N > s_radfb_local_in_cap || !s_radfb_local_in) {
            if (s_radfb_local_in) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_radfb_local_in);
                s_radfb_local_in = nullptr;
                s_radfb_local_in_cap = 0;
            }
            const int max_retain = (int)(RADFB_RP_LOCAL_RETAIN_MAX_BYTES / sizeof(RadFBRPLocalIn));
            int new_cap = (N < 256) ? 256 : N;
            if (new_cap > max_retain) {new_cap = N;}
            uvm = (RadFBRPLocalIn *) gizmo_gpu_alloc_shared((size_t) new_cap * sizeof(RadFBRPLocalIn), NULL);
            if(!uvm && new_cap > N) {
                new_cap = N;
                uvm = (RadFBRPLocalIn *) gizmo_gpu_alloc_shared(need_bytes, NULL);
            }
            if(uvm) {
                s_radfb_local_in = uvm;
                s_radfb_local_in_cap = new_cap;
            }
        } else {
            uvm = s_radfb_local_in;
        }
    } else {
        uvm = (RadFBRPLocalIn *) gizmo_gpu_alloc_shared(need_bytes, NULL);
    }
    if(!uvm) {
        ctx.per_active_local = nullptr;
        ctx.populate_failed = 1;
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "radiation-pressure feedback: could not stage %d active sources (%.1f MB); "
                 "no momentum is deposited",
                 N, (double) need_bytes / (1024.0 * 1024.0));
        gizmo_request_controlled_stop(7728, msg, __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    std::memcpy(uvm, aux->host_locals, need_bytes);
    /* wt_sum field starts at 0 (carried through from radfb_rp_local_fill).
     * iter-0 kernels accumulate into accum.wt_sum; iter-0 after_iter stages
     * it into the source's own entry here before iter 1 dispatches. */
    ctx.per_active_local = uvm;
}

void RadFBRPSpec::cleanup_device_context(const neighbor_loop_args& /*args*/,
                                          DeviceContext& ctx)
{
    if (ctx.per_active_local && ctx.per_active_local != s_radfb_local_in) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(ctx.per_active_local);
    }
    ctx.per_active_local = nullptr;
}

/* ============================================================================
 * PER-ITER RESET — THE single source of truth for iter-gated writeback.
 *
 * Set BEFORE any rank can enter a detector/writeback hook (runner ordering
 * guarantee in the runner's iterative driver). Aux::iter_index is shared
 * (one Aux per call) and mirrors ctx.iter_index_snapshot.
 *
 * NO data staging here — iteration 0's after_iter stages the weights.
 * ========================================================================== */

void RadFBRPSpec::reset_per_iter_device_context(
    const neighbor_loop_args_iterative& args,
    DeviceContext& ctx,
    int iter_index)
{
    ctx.iter_index_snapshot = iter_index;

    Aux *aux = nlr_aux<RadFBRPSpec>(static_cast<const neighbor_loop_args&>(args));
    if (aux != nullptr) {
        aux->iter_index = iter_index;
    }
}

/* ============================================================================
 * AFTER_ITER — the only write is the source's own entry of per_active_local
 * (no P/CellP/source-side writes).
 *
 * iter 0: stage accum.wt_sum / wt_area into ctx.per_active_local[call slot],
 *         read by iter 1's kernels as the kick denominator.
 *         Return NeedsMore if wt_sum > 0; Converged otherwise (source had
 *         no valid neighbors → skip iter 1).
 * iter 1: Converged (always; no third iter).
 * ========================================================================== */

IterResult RadFBRPSpec::after_iter(const AfterIterContext<RadFBRPSpec>& ctx,
                                    const AccumData& accum)
{
    return after_iter_body(ctx.iter_index, ctx.h_search_current, ctx.device_ctx.per_active_local, ctx.call_slot, accum);
}


/* ============================================================================
 * SOURCE-SIDE HOST WRITEBACK
 *
 * Per-active post-runner. Subtracts accum.jet_momentum_used from
 * P_host[i].NewStar_Momentum_For_JetFeedback under
 * GALSF_FB_FIRE_STELLAREVOLUTION > 2. Mirrors legacy radfb_local_gpu.cc:
 * 351-358. No other source-side writes — the legacy CPU code's only
 * post-kernel source mutation is this jet budget decrement.
 *
 * Reads accum.jet_momentum_used; needs no Aux for this op (i is the
 * particle index, P_host[i].NewStar_Momentum_For_JetFeedback is the
 * canonical target). active_slot unused.
 * ========================================================================== */

/* Running totals for the MomWinds.txt log, gathered over one call. The
 * per-source half is filled by the gate loop in
 * radiation_pressure_winds_consolidated; the per-cell half is drained out of
 * each source's accumulator in apply_active_writeback below, which the runner
 * calls once per active source after the kicks have landed. Reset at the top
 * of every call. */
static double radfb_rp_log_n_checked   = 0;
static double radfb_rp_log_mom_supply  = 0;
static double radfb_rp_log_sum_radius  = 0;
static double radfb_rp_log_n_touched   = 0;
static double radfb_rp_log_mom_coupled = 0;
static double radfb_rp_log_sum_v_kick  = 0;
static double radfb_rp_log_sum_taufac  = 0;

void RadFBRPSpec::apply_active_writeback(const neighbor_loop_args& /*args*/,
                                          int /*active_slot*/, int i,
                                          const AccumData& accum)
{
    radfb_rp_log_n_touched   += accum.n_touched;
    radfb_rp_log_mom_coupled += accum.mom_coupled;
    radfb_rp_log_sum_v_kick  += accum.sum_v_kick;
    radfb_rp_log_sum_taufac  += accum.sum_taufac;
#if defined(RESOLVED_ISM_FB_AFTER_CLOSING_KICK) && defined(RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB)
    if (accum.mom_coupled > 0) {FBHydroRedoReceivers += (int)DMAX(accum.n_touched, 1);} /* the cells this star pushed repeat the hydro pass */
#endif

#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
    if (P[i].NewStar_Momentum_For_JetFeedback > 0
        && accum.jet_momentum_used > 0) {
        P[i].NewStar_Momentum_For_JetFeedback -=
            (MyDouble)accum.jet_momentum_used;
        if (P[i].NewStar_Momentum_For_JetFeedback < 0) {
            P[i].NewStar_Momentum_For_JetFeedback = 0;
        }
    }
#else
    (void)i;
    (void)accum;
#endif
}

/* ============================================================================
 * MERGE
 *
 * wt_sum            : additive across peer accumulators (iter-0 reduce).
 * jet_momentum_used : additive across peer accumulators (iter-1 reduce).
 * ========================================================================== */


/* ============================================================================
 * HOST STOCHASTIC GATE (SSOT) — toplevel calls this per active source pre-
 * runner. Returns 1 if the source passes the gate (fills *loc + *radius);
 * 0 if it doesn't fire this step (skip — not added to runner active list).
 *
 * The gate's random number is one draw per source per step, keyed on the
 * source and the current time -- a source-level acceptance, separate from
 * the per-pair draw in radfb_rp_loop.h.
 * ========================================================================== */

int radfb_rp_local_fill(int i,
                         struct particle_data *P_host,
                         struct gas_cell_data *CellP_host,
                         struct RadFBRPLocalIn *loc,
                         double *src_radius_out)
{
    /* Host-only function in a GPU TU. Under the per-TU AllDeviceMirror
     * scheme the device-pass macro is host-pass-inert, so bare `All.*`
     * here would read the host extern correctly. The canonical
     * out-of-line accessor is retained as explicit-intent documentation
     * and to give a single named local for UNIT_* pre-evaluation. */
    const struct global_data_all_processes *HostAll = gizmo_host_all_ptr();
    const double unit_mass_in_cgs    = HostAll->UnitMass_in_g / HostAll->HubbleParam;
    const double unit_vel_in_cgs     = HostAll->UnitVelocity_in_cm_per_s;
    const double unit_length_in_cgs  = HostAll->UnitLength_in_cm / HostAll->HubbleParam;
    const double unit_time_in_cgs    = unit_length_in_cgs / unit_vel_in_cgs;
    const double unit_density_in_cgs = unit_mass_in_cgs
                                     / (unit_length_in_cgs * unit_length_in_cgs * unit_length_in_cgs);
    const double unit_length_in_kpc  = unit_length_in_cgs / 3.085678e21;
    const double unit_mass_in_solar  = unit_mass_in_cgs / SOLAR_MASS_CGS;
    const double unit_vel_in_kms     = unit_vel_in_cgs / 1.e5;
    const double unit_density_in_nhcgs = unit_density_in_cgs / PROTONMASS_CGS;

    /* type / mass / age guards — cosmo-aware */
    if (!is_galsf_stellar_candidate_type(P_host[i].Type, HostAll->ComovingIntegrationOn)) return 0; // stellar-candidate type (see proto.h)
    if (P_host[i].Mass <= 0 || !isfinite((double)P_host[i].Mass)) return 0;
    if (P_host[i].DensityAroundParticle <= 0) return 0;

#ifndef GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS
    double star_age = evaluate_stellar_age_Gyr(i);
    if (star_age >= radfb_rp_age_threshold_value()) return 0;
#endif

    double dt = get_particle_feedback_timestep_in_physical(i, P);
    if (dt <= 0 || !isfinite(dt)) return 0;

#ifdef GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS
    /* single stars: absorbed band luminosity and IR boost at the star; momentum on the absorbed light only */
    double tau_IR = 0, f_lum_ion = 0;
    double dE_over_c = single_star_radpressure_momentum_cgs(i, dt * unit_time_in_cgs, &tau_IR) / (unit_mass_in_cgs * unit_vel_in_cgs);
    if (!(dE_over_c > 0)) return 0;
#else
    /* luminosity */
    double lm_ssp    = evaluate_light_to_mass_ratio(star_age, i);
    double lum_cgs   = lm_ssp * SOLAR_LUM_CGS * (P_host[i].Mass * unit_mass_in_solar);
    double f_lum_ion = particle_ionizing_luminosity_in_cgs(i) / lum_cgs;
    f_lum_ion = DMAX(0., DMIN(1., f_lum_ion));

    double dE_over_c = HostAll->RP_Local_Momentum_Renormalization * lum_cgs
                     * (dt * unit_time_in_cgs) / C_LIGHT_CGS;
    dE_over_c /= (unit_mass_in_cgs * unit_vel_in_cgs);
#endif

    /* Radius over which this star hands its momentum to the gas around it.
     *
     * This is a local pass only: whatever is not absorbed here is carried by
     * the long-range radiation pressure terms in the gravity tree, so erring
     * small costs little, while erring large costs a great deal of work for
     * momentum that would have been delivered anyway.
     *
     * The base of two kernel radii holds of order two hundred gas cells at the
     * usual neighbour number, which is about as much as a crude sub-grid
     * estimate can justify. It opens out only where the gas is thick enough to
     * its own infrared re-radiation for multiple scattering to reach further,
     * which at these resolutions is rare. The ceiling stops a runaway; the
     * floor only guards against a star whose kernel radius is degenerate.
     *
     * Historical note, since it caused real trouble: this radius was once the
     * LIMIT on an iterative search that started at the star's own kernel and
     * grew until it bracketed ten to a few hundred cells. It was padded
     * heavily on purpose so it would not throttle that search. It is now the
     * search radius itself, so the padding is no longer free and the old
     * values are not appropriate to it. */
    double rho_phys = P_host[i].DensityAroundParticle * HostAll->cf_a3inv;
    double h_phys   = P_host[i].KernelRadius * HostAll->cf_atime;
#ifndef GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS
    double tau_IR   = rt_kappa(i, RT_FREQ_BIN_FIRE_IR, P_host, CellP_host)
                    * rho_phys * h_phys;
#endif
    double RtauMax  = P_host[i].KernelRadius * (2.0 + tau_IR);
    RtauMax = DMAX(1.0e-3 / (unit_length_in_kpc * HostAll->cf_atime),
                   DMIN(1.0 / (unit_length_in_kpc * HostAll->cf_atime), RtauMax));
#ifdef GALSF_FB_MECHANICAL_MASS_KERNEL_WEIGHTS
    RtauMax = P_host[i].KernelRadius; /* the star's own kernel, as the mechanical feedback */
#endif

    /* stochastic gate */
    double v_wind_threshold = 15.0 / unit_vel_in_kms;
#if defined(SINGLE_STAR_SINK_DYNAMICS) && !defined(GALSF_FB_FIRE_STELLAREVOLUTION)
    v_wind_threshold = 0.2 / unit_vel_in_kms;
#endif
    double delta_v = v_wind_threshold;
    double dv_guess = (dE_over_c / P_host[i].Mass) * (1.0 + tau_IR);
    double prob = dv_guess / delta_v * 2000.0;

#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
    double v_grav = DMIN(1.82 * (65.748 / unit_vel_in_kms)
                          * pow(1. + rho_phys * unit_density_in_nhcgs, -0.25),
                         sqrt(HostAll->G * (P_host[i].Mass
                                        + 4.189 * rho_phys * h_phys * h_phys * h_phys)
                              / h_phys));
    delta_v = 2.0 * DMAX(v_grav, v_wind_threshold);
    prob    = dv_guess / delta_v;

    double jet_mom = 0;
    if (P_host[i].Type == 4 && P_host[i].NewStar_Momentum_For_JetFeedback > 0) {
        prob    = 1.0;
        jet_mom = P_host[i].NewStar_Momentum_For_JetFeedback;
    }
    if (prob < 1.0 && prob > 0) dE_over_c /= prob;
#endif

    static constexpr uint64_t RP_SOURCE_GATE_RNG_SALT = gizmo_loop_rng_salt("radiation_pressure_source_gate");
    double p_random = gizmo_gpu_rand_double(rp_draw_rng_key(P_host[i]), gizmo_rng_event_counter(RP_SOURCE_GATE_RNG_SALT, (uint64_t)HostAll->Ti_Current, 0));
#ifdef GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS
    (void) p_random; /* single stars: every step, the full budget */
#else
    if (p_random > prob) return 0;     /* doesn't fire this step */
#endif

    /* fill struct */
    loc->Pos          = P_host[i].Pos;
    loc->KernelRadius = (MyFloat)RtauMax;
    loc->SourceKernelRadius = (MyFloat)P_host[i].KernelRadius;
    loc->dE_over_c    = (MyFloat)dE_over_c;
    loc->f_lum_ion    = (MyFloat)f_lum_ion;
    loc->rng_key      = rp_draw_rng_key(P_host[i]);
    loc->wt_sum       = 0;
#if RADFB_RP_KICK_ITER == 2
    loc->q_abs_sum    = 0;
#endif
    loc->wt_area      = 0;                /* zero at iter-0 entry; filled by
                                           * iteration 0's after_iter before iter 1 */
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
    loc->delta_v_imparted_rp = (MyFloat)delta_v;
#endif
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
    loc->jet_momentum_tocouple = (MyFloat)jet_mom;
#endif

    *src_radius_out = RtauMax;
    return 1;
}

/* ============================================================================
 * GHOST-WRITEBACK MANIFEST
 *
 * j-side writes from the iter-1 pair kernel:
 *   P[j].Vel       — Vec3<MyDouble> additive (atomic_add at kernel)
 *   P[j].dp        — Vec3<MyDouble> additive (atomic_add at kernel)
 *   CellP[j].VelPred — Vec3<MyDouble> additive (atomic_add at kernel)
 *
 * Bundle uses generic ops:
 *   GHOST_WRITEBACK_PARTICLE_ADD_VEC3 — exists (thermalfb 3e.2)
 *   GHOST_WRITEBACK_GAS_ADD_VEC3      — NEW for radfb_local (added to
 *                                        mesh/ghost_writeback_ops.h in this
 *                                        port). Discipline-rule trio:
 *                                          - legacy line: mesh/ghost_writeback.cc:1118
 *                                          - manifest line: below
 *                                          - validation: MA-N rank-0 records
 *                                            print (Ghost writeback (radfbrp): N).
 * ========================================================================== */

GHOST_WRITEBACK_BUNDLE_BEGIN(radfbrp)
    GHOST_WRITEBACK_PARTICLE_ADD_VEC3(Vel)
    GHOST_WRITEBACK_PARTICLE_ADD_VEC3(dp)
    GHOST_WRITEBACK_GAS_ADD_VEC3(VelPred)
GHOST_WRITEBACK_BUNDLE_END(radfbrp)

/* ============================================================================
 * GHOST-WRITEBACK HOOK BODIES — iter-gated.
 *
 * All four read Aux::iter_index (THE single source of truth, set in
 * reset_per_iter_device_context) and early-return on iter_index != 1.
 * Iter 0 has no j-side writes by design (pair kernel only accumulates
 * wt_sum into AccumData); skipping detector + writeback on iter 0 is
 * correct, not just optimization. Decision is uniform on every rank
 * (Aux::iter_index set deterministically by the runner per iter on every
 * rank); collective-symmetric.
 * ========================================================================== */

void RadFBRPSpec::ghost_write_detector_begin(const neighbor_loop_args& args,
                                              const NeighborLoopPlan& /*plan*/)
{
    Aux *aux = nlr_aux<RadFBRPSpec>(args);
    if (aux == nullptr || aux->iter_index != RADFB_RP_KICK_ITER) return;
    ::ghost_write_detector_begin("radfbrp");
}

void RadFBRPSpec::ghost_write_detector_end(const neighbor_loop_args& args,
                                            const NeighborLoopPlan& /*plan*/)
{
    Aux *aux = nlr_aux<RadFBRPSpec>(args);
    if (aux == nullptr || aux->iter_index != RADFB_RP_KICK_ITER) return;
    ::ghost_write_detector_end();
}

void RadFBRPSpec::ghost_writeback_begin(const neighbor_loop_args& args,
                                         const NeighborLoopPlan& /*plan*/)
{
    Aux *aux = nlr_aux<RadFBRPSpec>(args);
    if (aux == nullptr || aux->iter_index != RADFB_RP_KICK_ITER) return;
    ghost_writeback_begin_bundle(radfbrp_ghost_writeback_bundle_ptr());
}

void RadFBRPSpec::ghost_writeback_end(const neighbor_loop_args& args,
                                       const NeighborLoopPlan& /*plan*/)
{
    Aux *aux = nlr_aux<RadFBRPSpec>(args);
    if (aux == nullptr || aux->iter_index != RADFB_RP_KICK_ITER) return;
    ghost_writeback_end_bundle(radfbrp_ghost_writeback_bundle_ptr());
}

/* ============================================================================
 * TOPLEVEL CALLER — radiation_pressure_winds_consolidated
 *
 * Lives HERE (not in radfb_local.cc) so the RP runner-template wire-up stays
 * in the same two-file Spec module (header + .cc). radfb_local.cc stays
 * host-only (STARFORM_OBJS) and keeps the unrelated legacy
 * HII_heating_singledomain + do_the_local_ionization in their own host
 * TU. accel.cc calls
 * `radiation_pressure_winds_consolidated()` via its forward decl in
 * core/proto.h; the linker resolves it here.
 *
 * Replaces the legacy `radfb_local.cc::radiation_pressure_winds_gpu` thin
 * wrapper. Active Type-4 (cosmo-aware: + Types 2/3 non-cosmo) stars scatter
 * UV / IR / jet radiation-pressure kicks into surrounding gas neighbors.
 * Iterative 2-pass inside the runner: iter 0 accumulates the covering-factor
 * weight (the kick-
 * normalization denominator) into AccumData; iter 1 applies kicks with the
 * staged denominator. Ghost-writeback bundle (generic Vec3 ops, gated to
 * iter 1 by Aux::iter_index) propagates j-side Vel / VelPred / dp deltas
 * to home ranks in Mode A.
 *
 * Active-list ownership: the stochastic gate (radfb_rp_local_fill above)
 * produces per-source LocalIn + search-radius payload, so we CANNOT use
 * nlr_build_active_list(RadFBRPSpec::is_active, ...) — that would re-evaluate
 * the predicate over un-gated ActiveParticleList and re-include non-firing
 * sources. The toplevel here owns the active-list build: filter +
 * radfb_rp_local_fill per source; pre-built active_src / host_locals arrays
 * handed to the runner via Aux + neighbor_loop_args_iterative.
 * RadFBRPSpec::is_active (above) is a defensive Type re-check only.
 * ========================================================================== */

/* MomWinds.txt — what this call actually did. Restores the log the legacy routine
 * wrote and the column key in begrun.cc still describes; the write itself was lost
 * in the port to the runner, so the file has been created and left empty ever since.
 * The first columns are new: how many stars were examined against how many fired
 * says whether the stochastic pre-check is doing its job, and the mean search radius
 * is the number that sets what this loop costs.
 *
 * Called on EVERY step, including those where nothing fired: a step with sources
 * available and none emitting is exactly what columns (2) and (3) exist to show, and
 * skipping it would leave the log silent on the case it was added to expose. Every
 * rank must reach the reduce, so both call sites are on paths every rank takes. */
static void radfb_rp_write_momwinds_log(int num_firing_local)
{
    double loc_tot[8] = {radfb_rp_log_n_checked,   (double) num_firing_local,
                         radfb_rp_log_sum_radius,  radfb_rp_log_mom_supply,
                         radfb_rp_log_n_touched,   radfb_rp_log_mom_coupled,
                         radfb_rp_log_sum_v_kick,  radfb_rp_log_sum_taufac};
    double glob_tot[8] = {0,0,0,0,0,0,0,0};
    MPI_Reduce(loc_tot, glob_tot, 8, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (ThisTask != 0) {return;}

    const double n_checked  = glob_tot[0], n_firing    = glob_tot[1];
    const double sum_radius = glob_tot[2], mom_supply  = glob_tot[3];
    const double n_touched  = glob_tot[4], mom_coupled = glob_tot[5];
    const double sum_v      = glob_tot[6];
    const double avg_radius = sum_radius  / (MIN_REAL_NUMBER + n_firing);
    const double avg_v      = sum_v       / (MIN_REAL_NUMBER + n_touched);
    const double avg_taufac = glob_tot[7] / (MIN_REAL_NUMBER + mom_coupled);
    fprintf(FdMomWinds, "%.16g %g %g %g %g %g %g %g %g \n",
            All.Time, n_checked, n_firing, n_touched, avg_radius,
            mom_supply, mom_coupled, avg_v, avg_taufac);
    fflush(FdMomWinds);
    PRINT_STATUS(" ..Nstars_checked=%g Nstars_firing=%g Ncells_pushed=%g <R_search>=%g (L/c)dt=%g dP_coupled=%g <dv_cell>=%g <dP_IR_offered/dP_single>=%g",
                 n_checked, n_firing, n_touched, avg_radius,
                 mom_supply, mom_coupled, avg_v, avg_taufac);
}

#if defined(OUTPUT_MASS_METAL_ENERGY_LEDGER) && defined(GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS)
static double radfb_rp_gas_kinetic_energy(void) /* this rank's gas kinetic energy, physical [code] */
{
    double ke = 0; const double a2inv = gizmo_host_all_ptr()->cf_a2inv;
    for(int i = 0; i < NumPart; i++) {if(P[i].Type == 0 && P[i].Mass > 0) {ke += 0.5 * P[i].Mass * P[i].Vel.norm_sq() * a2inv;}}
    return ke;
}
#define RADFB_RP_BOOK_KICK_WORK(ke0) ledger_add(LEDGER_E_RADP_KICK, radfb_rp_gas_kinetic_energy() - (ke0))
#else
#define RADFB_RP_BOOK_KICK_WORK(ke0)
#endif

#ifdef GALSF_FB_RADPRESSURE_ABSORPTION_FROM_TREECOL
/* direct radiation pressure in the absorbing cell: L_abs = sum_b sigma_b F_b DGR N_H(cell) / 4 pi, pushed away from the pixel
   centres, all deposits scaled by L_emit / sum(L_abs) when above 1 (photon cap). The sum runs over every gas cell
   with its last flux, current mass and dust (as stella_dev). L_emit is the root node, so no star loop. The sum is reduced
   with the source count in radiation_pressure_winds_consolidated: no collective here.
   Both loops are one Kokkos kernel each, on the device or on the host execution space (gizmo_gpu_stage_on_device). The kicks are
   independent per cell; the two sums (absorbed luminosity, total momentum) are reductions split across threads on the device
   and on an OpenMP host space, so their summation order, and hence their last bits, depend on the execution space (index
   order only where the host space is Serial). The per-cell term is evaluated in
   the kick kernel from the same expression the sum used: nothing changes the gas between the two calls (the source pack
   and one Allreduce lie between them). */
KOKKOS_INLINE_FUNCTION double radp_cell_dgr(const struct particle_data *pp, const struct gas_cell_data *cell, int i) /* the cell's dust-to-gas ratio for the direct term; hot gas none */
{
#ifdef GALSF_RESOLVEDISM_RADPRESSURE_LIVE_DUST
    return (cell[i].Temp > 1.0e5) ? 0 : DMAX(sgchem_cell_dust_to_gas_ratio(pp, cell, i), 0.); /* the cell's live dust */
#else
    return (cell[i].Temp > 1.0e5) ? 0 : DMAX(sgchem_dust_to_gas_ratio(pp[i].Metallicity[0]), 0.);
#endif
}
/* the cell's absorbing column factor (code lum per unit flux): to_L DGR N_H(cell) */
KOKKOS_INLINE_FUNCTION double radp_cell_lum_factor(const struct particle_data *pp, const struct gas_cell_data *cell, int i, double to_L, double unit_mass_in_cgs)
{
    return to_L * radp_cell_dgr(pp, cell, i) * pp[i].Mass * unit_mass_in_cgs * HYDROGEN_MASSFRAC / PROTONMASS_CGS;
}
static inline double radp_to_L(void) {return 1.0e-21 * All.cf_a2inv / (UNIT_LENGTH_IN_CGS * UNIT_LENGTH_IN_CGS * 4.0 * M_PI);} /* sum x DGR N_H -> code lum */

double single_star_radpressure_absorbed_local(void)
{
    const double to_L = radp_to_L(), um = UNIT_MASS_IN_CGS;
    const int n = N_gas, on_device = gizmo_gpu_stage_on_device(n); /* the gas: the first N_gas slots */
    if(on_device) {GIZMO_GPU_ENSURE_ALL_FRESH();} /* the dust-to-gas ratio reads All */
    const struct particle_data *kp = P; const struct gas_cell_data *kc = CellP;
    double abs_sum_local = 0;
    auto cell_sum = KOKKOS_LAMBDA(int i, double &sum) {
        if(kp[i].Type == 0 && kp[i].Mass > 0) {sum += radp_cell_lum_factor(kp, kc, i, to_L, um) * kc[i].TreeColRadpFlux[3];}
    };
    if(n > 0) {
        if(on_device) {gizmo_gpu_kernel_launch_reduce("radp_cap_sum", n, cell_sum, abs_sum_local);}
        else {gizmo_gpu_kernel_launch_reduce<Kokkos::DefaultHostExecutionSpace>("radp_cap_sum", n, cell_sum, abs_sum_local);}
    }
    loop_route_count("radp_cap_sum", on_device ? LOOP_ROUTE_DEVICE_KERNEL : LOOP_ROUTE_HOST_KERNEL, n);
#ifdef TEST_SINGLE_STARS_RADPRESSURE_PRINT_CAP_SUM
    { /* reference: every gas cell now, current mass and dust, last flux (stella_dev resolvedism_fb_momentum.cc photon cap), a plain host loop */
        double rc = 0; const int all_active = (All.HighestActiveTimeBin == All.HighestOccupiedTimeBin);
        for(int i = 0; i < N_gas; i++) {if(P[i].Type == 0 && P[i].Mass > 0) {rc += radp_cell_lum_factor(P, CellP, i, to_L, um) * CellP[i].TreeColRadpFlux[3];}}
        printf("RADP_CAP_SUM: rank=%d t=%.10g all_active=%d n_active=%d used=%.17g recount=%.17g device=%d\n", ThisTask, All.Time, all_active, (int) ActiveParticleList.size(), abs_sum_local, rc, on_device);
    }
#endif
    return abs_sum_local;
}

void single_star_radpressure_per_cell(double abs_sum, double *dp_total_code)
{
    *dp_total_code = 0;
    const MyFloat *root = Nodes[All.TreeNodeIndexBase].stellar_lum;
    double L_emit = root[RT_FREQ_BIN_PHOTOELECTRIC] + root[RT_FREQ_BIN_GENERIC_USER_FREQ] + root[RT_FREQ_BIN_NUV] + root[RT_FREQ_BIN_OPTICAL_NIR];
#ifdef GALSF_FB_RADPRESSURE_COUNT_6_8EV_TWICE
    L_emit += root[RT_FREQ_BIN_LYMAN_WERNER] + root[RT_FREQ_BIN_GENERIC_USER_FREQ];
#endif
    const double fcons = (abs_sum > L_emit && abs_sum > 0) ? L_emit / abs_sum : 1.0;
    const double to_p = fcons * UNIT_LUM_IN_CGS * UNIT_TIME_IN_CGS / (C_LIGHT_CGS * UNIT_MASS_IN_CGS * All.UnitVelocity_in_cm_per_s); /* code lum x code time -> code momentum */
    const double to_L = radp_to_L(), um = UNIT_MASS_IN_CGS, atime = All.cf_atime;
    const int n = (int) ActiveParticleList.size();
    if(n <= 0) {return;}
    int on_device = gizmo_gpu_stage_on_device(n);
    int *act = on_device ? (int *) gizmo_gpu_alloc_shared((size_t) n * sizeof(int), "radp_per_cell_active") : NULL;
    if(on_device && !act) {on_device = 0;} /* no shared memory for the list: the host space takes it */
    if(on_device) {memcpy(act, ActiveParticleList.data(), (size_t) n * sizeof(int)); GIZMO_GPU_ENSURE_ALL_FRESH();} /* the step length and the dust read All */
    const int *ka = on_device ? act : ActiveParticleList.data();
    struct particle_data *kp = P; struct gas_cell_data *kc = CellP;
    double dp_sum = 0; int n_pushed = 0;
    auto kick = KOKKOS_LAMBDA(int a, double &dp_part, int &pushed_part) {
        const int i = ka[a];
        if(kp[i].Type != 0 || kp[i].Mass <= 0) {return;}
        const double lum_abs = radp_cell_lum_factor(kp, kc, i, to_L, um);
        const double dt = get_particle_timestep_in_physical(i, kp);
        if(!(lum_abs > 0) || !(dt > 0)) {return;}
        const double dp = -lum_abs * to_p * dt;
        double dpmag2 = 0;
        for(int k = 0; k < 3; k++)
        {
            const double dp_k = dp * kc[i].TreeColRadpFlux[k], dv = dp_k * atime / kp[i].Mass;
            kp[i].Vel[k] += dv; kc[i].VelPred[k] += dv; kp[i].dp[k] += dv * kp[i].Mass;
            dpmag2 += dp_k * dp_k;
        }
        dp_part += sqrt(dpmag2);
        if(dpmag2 > 0) {pushed_part++;}
    };
    if(on_device) {
        gizmo_gpu_kernel_launch_reduce("radp_per_cell", n, kick, dp_sum, n_pushed);
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(act);
    } else {
        gizmo_gpu_kernel_launch_reduce<Kokkos::DefaultHostExecutionSpace>("radp_per_cell", n, kick, dp_sum, n_pushed);
    }
    loop_route_count("radp_per_cell", on_device ? LOOP_ROUTE_DEVICE_KERNEL : LOOP_ROUTE_HOST_KERNEL, n);
    *dp_total_code = dp_sum;
#if defined(RESOLVED_ISM_FB_AFTER_CLOSING_KICK) && defined(RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB)
    FBHydroRedoReceivers += n_pushed; /* a cell the tree term pushed repeats the hydro pass */
#endif
}
#endif /* GALSF_FB_RADPRESSURE_ABSORPTION_FROM_TREECOL */

void radiation_pressure_winds_consolidated(void)
{
#if defined(OUTPUT_MASS_METAL_ENERGY_LEDGER) && defined(GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS)
    const double radp_ke0 = radfb_rp_gas_kinetic_energy(); /* the kicks' work: gas kinetic energy after the call minus before */
#endif
    /* Build the gated active list with per-source LocalIn. Mirrors legacy
     * radfb_local_gpu.cc:162-182 (deterministic stochastic gate; only firing
     * sources flow into ActiveData). Search radius is SSOT in
     * RadFBRPLocalIn::KernelRadius (= RtauMax), read by
     * RadFBRPSpec::search_radius via aux->host_locals — no parallel radii
     * vector. radfb_rp_local_fill's `src_radius_out` parameter is retained
     * for API symmetry with the legacy entry point but its return slot is
     * discarded. */
    radfb_rp_log_n_checked   = 0; radfb_rp_log_mom_supply  = 0;
    radfb_rp_log_sum_radius  = 0; radfb_rp_log_n_touched   = 0;
    radfb_rp_log_mom_coupled = 0; radfb_rp_log_sum_v_kick  = 0;
    radfb_rp_log_sum_taufac  = 0;
#ifdef GALSF_FB_RADPRESSURE_ABSORPTION_FROM_TREECOL
    const double radp_abs_local = single_star_radpressure_absorbed_local();
#endif

    std::vector<int>             active_src;
    std::vector<RadFBRPLocalIn>  host_locals;
    {
        /* Canonical host-extern accessor; explicit-intent local for the
         * host-side reads below. */
        const struct global_data_all_processes *HostAll = gizmo_host_all_ptr();
        if (HostAll->RP_Local_Momentum_Renormalization > 0)
        {
            const int num_active_global_in = (int)ActiveParticleList.size();
            active_src.reserve(num_active_global_in);
            host_locals.reserve(num_active_global_in);
            for (int a = 0; a < num_active_global_in; a++) {
                int i = ActiveParticleList[a];
                RadFBRPLocalIn loc;
                double radius_out;
                if (is_galsf_stellar_candidate_type(P[i].Type, HostAll->ComovingIntegrationOn)) {
                    radfb_rp_log_n_checked += 1.0;
                }
                if (radfb_rp_local_fill(i, P, CellP, &loc, &radius_out)) {
                    active_src.push_back(i);
                    host_locals.push_back(loc);
                    radfb_rp_log_mom_supply += (double)loc.dE_over_c;
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
                    radfb_rp_log_mom_supply += (double)loc.jet_momentum_tocouple;
#endif
                    radfb_rp_log_sum_radius += radius_out;
                }
            }
        }
    }
    const int num_active = (int)active_src.size();

    /* Collective-symmetry: every rank must enter the runner so MPI
     * collectives inside (ghost_exchange, Allreduce, Alltoallv) stay in
     * lockstep. The runner accepts num_active=0 as a no-op participant.
     * Short-circuit ONLY if globally zero firing sources. */
    int any_local = (num_active > 0) ? 1 : 0, any_active = 0;
#ifdef GALSF_FB_RADPRESSURE_ABSORPTION_FROM_TREECOL
    { /* the per-cell absorption sum rides on the source count: no extra collective */
        double loc_in[2] = {(double) any_local, radp_abs_local}, glob_in[2] = {0, 0};
        MPI_Allreduce(loc_in, glob_in, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        any_active = (glob_in[0] > 0);
        double dp_cells = 0; single_star_radpressure_per_cell(glob_in[1], &dp_cells);
        double supply = dp_cells; /* the cells first, then the sources, as before */
        for (const RadFBRPLocalIn &l : host_locals) {
            supply += (double)l.dE_over_c;
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
            supply += (double)l.jet_momentum_tocouple;
#endif
        }
        radfb_rp_log_mom_supply = supply; radfb_rp_log_mom_coupled += dp_cells;
    }
#else
    MPI_Allreduce(&any_local, &any_active, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (!any_active) {radfb_rp_write_momwinds_log(num_active); RADFB_RP_BOOK_KICK_WORK(radp_ke0); return;}

    /* Aux carries non-owning pointers to the toplevel-owned active arrays.
     * iter_index is set by reset_per_iter_device_context on every iter.
     * host_locals is the source pack the runner memcpys into UVM
     * (populate_device_context). host_active_src reserved for parallelism
     * with thermalfb/mechfb Aux patterns. */
    RadFBRPSpec::Aux aux{};
    aux.iter_index      = -1;            /* runner refreshes before any hook */
    aux.host_locals     = host_locals.data();
    aux.host_active_src = active_src.data();

    /* Single gas-only subgroup (one j_type_bitmask = (1u<<0)). May have
     * num_active_local == 0 on this rank — runner is fine, collective-only
     * entry. Pattern matches mechfb_loop.cc::mechfb_run_iterative. */
    NlrSubgroup sg{};
    sg.j_type_bitmask   = (1u << 0);
    sg.active_indices   = active_src.data();
    sg.num_active_local = num_active;

    neighbor_loop_args_iterative args{};
    static_cast<neighbor_loop_args&>(args) = nlr_default_args();
    args.P                   = P;
    args.CellP               = CellP;
    args.num_total           = NumPart;
    args.active_list         = active_src.data();
    args.num_active          = num_active;
    args.aux                 = &aux;
    args.num_subgroups       = 1;
    args.subgroups           = &sg;
    args.ghost_safety_factor = gizmo_ghost_safety_factor();

    run_neighbor_loop_iterative<RadFBRPSpec>(args);

    radfb_rp_write_momwinds_log(num_active);
    RADFB_RP_BOOK_KICK_WORK(radp_ke0);

    /* host_locals + active_src are stack-local std::vectors; their lifetime
     * extends through the runner call. apply_active_writeback reads
     * accum.jet_momentum_used per active (post-runner internal pass) and
     * mutates P_host[i].NewStar_Momentum_For_JetFeedback — reads no host
     * buffer. */
}

#else  /* !GALSF_FB_FIRE_RT_LOCALRP */


#endif /* GALSF_FB_FIRE_RT_LOCALRP */
