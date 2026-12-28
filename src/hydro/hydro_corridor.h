/* hydro/hydro_corridor.h — hydro corridor mode-decision + lifecycle.
 *
 * The hydro corridor is the block of neighbor-loop work spanning density()
 * through hydro_force() whose downstream consumers share the symmetric
 * gas-gas neighbor topology: cellcorrections, gradients and hydro_force
 * always, plus dynamic_diff_vel_calc and dynamic_diff_calc under
 * TURB_DIFF_DYNAMIC.
 * Across this span, positions, KernelRadius, active membership, and the
 * ghost set are invariant: no drift/kick occurs inside the span,
 * KernelRadius is frozen by force_update_hmax() before the first consumer,
 * ActiveParticleList is frozen at step entry, and the ghost set is a
 * function of the former. The one exception is gas cells driven to
 * Mass<=0 mid-span (sink swallow, full SF conversion); consumers guard on
 * Mass>0 and merge_split removes eliminated elements. What DOES change mid-span is ghost FIELD VALUES
 * (cellcorrections writes owner-side Volume_1 that gradients consume;
 * gradients produce CellP.Gradients that hydro_force needs on ghost copies).
 * Sequence in core/accel.cc::compute_hydro_densities_and_forces:
 *
 *   ---- MODE-DECISION ENTRY: gizmo_hydro_corridor_decide_mode() ----
 *       (BEFORE density(). density/ags_density run through the iterative
 *        runner with their own per-call dispatch; the corridor mode does
 *        not steer them.)
 *   density() / ags_density()                  [iterative runner, owns its
 *                                               own iterative CSR — NOT the
 *                                               corridor's shared symmetric
 *                                               gas CSR]
 *   force_update_hmax()                        [tree update; freezes
 *                                               KernelRadius for the rest
 *                                               of the corridor]
 *   rt_source_injection / opacity_interp /
 *     compute_stellar_feedback                 [each runs its own neighbor
 *                                               loop and so its own ghost
 *                                               import, which tears down the
 *                                               single global ghost pool;
 *                                               kept ABOVE the corridor so
 *                                               they cannot tear its pool]
 *   ---- TOPOLOGY BEGIN: gizmo_hydro_corridor_begin() ----
 *       (AFTER density()+force_update_hmax() and after the loops above,
 *        BEFORE cellcorrections: the one place the corridor's shared
 *        symmetric gas CSR is built)
 *   cellcorrections_calc()                     [corridor consumer]
 *   dynamic_diff_vel_calc()                    [TURB_DIFF_DYNAMIC; corridor
 *                                               consumer. Refreshes ghost
 *                                               values first under
 *                                               HYDRO_VOLUME_CORRECTIONS,
 *                                               which dirties Density above]
 *   hydro_gradient_calc()                      [corridor consumer]
 *   mg_gradient_correction_calc()              [MHD_MODIFIED_GRADIENT]
 *   selfshield_local_incident_uv_flux()        [local-only; no ghost reads]
 *   special_rt_feedback_injection()            [local-only; corridor-aware]
 *   dynamic_diff_calc()                        [TURB_DIFF_DYNAMIC; corridor
 *                                               consumer. Refreshes ghost
 *                                               values first: gradients
 *                                               rewrites Velocity_hat, which
 *                                               its pair kernel reads]
 *   hydro_force()                              [corridor consumer —
 *                                               closes the corridor]
 *   ---- CORRIDOR EXIT: gizmo_hydro_corridor_end() ----
 *
 * This file owns the step-scoped mode state, the mode decision logic, and
 * the shared CSR lifecycle + topology guardrails.
 *
 * Written by Philip F. Hopkins (phopkins@caltech.edu) for GIZMO. */

#ifndef HYDRO_CORRIDOR_H
#define HYDRO_CORRIDOR_H

#include <stdint.h>
#include <string.h>
#include <vector>

enum class GizmoHydroCorridorMode : int {
    UNSET  = 0,   /* outside the corridor; never observed by a consumer */
    MODE_A = 1,   /* large-N adaptive: corridor consumers should pick Mode A */
    MODE_B = 2,   /* tiny-N adaptive: corridor consumers should pick Mode B */
};

/* Decide the corridor mode for the current step. Called once per step from
 * core/accel.cc::compute_hydro_densities_and_forces just before density().
 *
 * Decision priority (highest first):
 *   1. TRANSPORT_SUBCYCLE builds require the shared CSR every step -> Mode A.
 *   2. adaptive: Mode B iff sum>0 && sum<=TS && max<=TM, where the summed and
 *      per-rank-max active-gas counts are compared against the optional
 *      NeighborLoopModeBThreshold{Sum,Max} parameters if set (<= 0 forces
 *      Mode A), otherwise the built-in corridor defaults. */
void gizmo_hydro_corridor_decide_mode(void);

/* MHD_MODIFIED_GRADIENT: whether this step runs the global MG solve, decided once
 * per step by gizmo_hydro_corridor_decide_mode (which also sets All.Flag_SkipMGSolve,
 * so the gradients and hydro passes of the step read one consistent choice). An MG
 * step always runs Mode A. The MG graph spans every gas cell, so on an MG step where
 * not all gas is active, the local gas is drifted to the current time and every
 * corridor ghost import uses every local gas cell as a query (mg_needs_all_gas).
 * Both are false outside the corridor span and in builds without MG. */
bool gizmo_hydro_corridor_mg_step(void);
bool gizmo_hydro_corridor_mg_needs_all_gas(void);

/* Import the corridor's gas ghost pool: the neighbourhood of the active gas, or of
 * every local gas cell when gizmo_hydro_corridor_mg_needs_all_gas(). Every corridor
 * import goes through here, the fail-closed re-import included, so a re-import can
 * never shrink the MG graph. Requires no ghosts materialized (callers clean up first). */
void gizmo_hydro_corridor_import_gas_ghosts(double safety, int allow_compact = 0, bool defer_forward_stop_poll = false);
bool gizmo_hydro_corridor_import_preflight(double safety, int local_gas, const int *device_gas_ids,
                                          int &any_global, double &import_start, double &import_children,
                                          bool defer_forward_stop_poll = false);
struct ghost_exchange_spec_t;
void ghost_exchange_hydro_all_gas(double safety_factor);
void ghost_exchange_hydro_full(const ghost_exchange_spec_t *spec);
void ghost_exchange_note_forward_refresh(double seconds);

/* Read the current corridor mode. Returns UNSET when called outside the
 * corridor span (before decide_mode or after end). */
GizmoHydroCorridorMode gizmo_hydro_corridor_get_mode(void);

/* Begin the corridor's shared topology for this step.
 *
 * Called from core/accel.cc::compute_hydro_densities_and_forces AFTER the
 * pre-corridor loops that own their own ghost imports (RT source injection,
 * gas-grain opacity interpolation, stellar feedback) and BEFORE the first
 * corridor consumer. Placing it after those loops is what stops them tearing
 * the pool this call builds.
 *   MODE_A (any rank count): imports the gas ghost pool (NTask>1) and builds
 *     the shared active-index list + symmetric gas CSR once; consumers
 *     (see the list at the top of this file) consume the CSR via
 *     gizmo_hydro_corridor_external_csr() under the runner's
 *     caller-owned-pool contract (the runner skips its own ghost
 *     import/cleanup — see neighbor_loop_runner.h GHOST-POOL OWNERSHIP).
 *     Mid-span ghost staleness is handled by
 *     gizmo_hydro_corridor_refresh_ghost_values() below, which with
 *     gizmo_hydro_corridor_revalidate_ghost_pool() are the ONLY functions
 *     that may rebuild + republish the corridor CSR view.
 *   MODE_B: builds ONLY the shared active-index list (the request-driven
 *     walkers' row source) and dematerializes leftover ghosts — no import,
 *     no CSR, no arena work.
 *   UNSET: no-op (decide_mode wasn't called — defensive).
 *
 * Publish gating (Mode A): the CSR view is published only when the runner's
 * ownership contract can be satisfied — at NTask>1 that requires a LIVE
 * ghost pool (ghost_pool_is_live()); when no import ran (zero active gas
 * globally), nothing is published and consumers take their nothing-to-do
 * paths.
 * Lifetime: the underlying gizmo_sym_* globals are freed by
 * gizmo_hydro_cleanup_symlist_and_ghosts() after hydro_force();
 * gizmo_hydro_corridor_end() only clears the corridor's file-static
 * pointer view (no extra free). */
void gizmo_hydro_corridor_begin(void);

/* Refresh ghost field values mid-corridor. A refresh is a temporal
 * checkpoint, not a field-selective update: it re-packs whole owner structs
 * along fixed provenance, so the question at each call site is only "has an
 * owner field that a LATER neighbour-side reader consumes been written since
 * the last pack?". The stages, and what each protects:
 *   "pre_diff_vel"     — cellcorrections rewrote Density, which the turbulent
 *                        velocity filter reads on neighbours. HYDRO_VOLUME_
 *                        CORRECTIONS only; nothing else dirties it there.
 *   "pre_gradients"    — cellcorrections' Volume_1/Density, and under
 *                        TURB_DIFF_DYNAMIC the velocity filter's Norm_hat and
 *                        Velocity_bar.
 *   "mhd_cg_iter"      — slope-limited fields between gradient iterations.
 *   "pre_mg"           — CellP.Gradients.B, which the MG matrix right-hand side
 *                        reads on neighbours. MG steps only.
 *   "pre_dyndiff"      — gradients rewrote Velocity_hat, which the dynamic
 *                        diffusion pair kernel reads on neighbours.
 *                        TURB_DIFF_DYNAMIC only, first iteration only.
 *   "pre_hydro_force"  — CellP.Gradients.
 * No-op unless the corridor published a
 * Mode-A CSR view. With gizmo_hydro_corridor_revalidate_ghost_pool (below,
 * which shares its full path), THE ONLY function that may rebuild and
 * republish the corridor CSR. Two paths:
 *   FAST — when the live ghost pool is the very import the CSR was built
 *   from (import-epoch match): value-only in-place refresh via
 *   ghost_refresh_values(); slot identity preserved by construction, CSR
 *   and provenance untouched.
 *   FULL (fail-closed fallback) — pool torn down by an intervening loop's
 *   own ghost lifecycle, epoch mismatch, or any refresh-guard failure:
 *   full teardown + re-import + CSR rebuild + REPUBLISH with new
 *   offsets/neighbors pointers.
 * Because a refresh MAY republish, consumers must RE-FETCH
 * gizmo_hydro_corridor_external_csr() after every refresh (gradients: once
 * per MHD-CG iteration), never cache the view across a refresh.
 * `stage` is a short diagnostic label ("pre_gradients", "mhd_cg_iter",
 * "pre_hydro_force"). */
struct ghost_compact_record;
void gizmo_hydro_corridor_refresh_ghost_values(const char *stage);
/* Compact variant of gizmo_hydro_corridor_refresh_ghost_values: on the in-place
 * fast path (live pool matches corridor epoch), ships only the fields packed by
 * `rec` via ghost_refresh_values_compact(rec). Any guard failure or epoch
 * mismatch still fails closed to the full rebuild + republish path. */
void gizmo_hydro_corridor_refresh_ghost_values_compact(const char *stage, const struct ghost_compact_record *rec);
/* Active-gas-filtered compact variant for stages where only active gas cells were
 * written since the last corridor sync (e.g. gradients / pre_hydro_force / mhd_cg_iter).
 * On partial steps (All.HighestActiveTimeBin < All.HighestOccupiedTimeBin), exchanges
 * only active gas slots (P[slot].Type == 0 && TimeBinActive[P[slot].TimeBin]), whose
 * Type and TimeBin are invariant across the corridor span and identical on sender and
 * receiver; on full steps, runs the unfiltered compact refresh with zero filter scan. */
void gizmo_hydro_corridor_refresh_ghost_values_compact_active_gas(const char *stage, const struct ghost_compact_record *rec);

/* For a call site where no owner field a later neighbour-side reader consumes
 * can have been written since the pool was packed: re-import (the FULL path
 * above) only if the live pool is no longer the corridor's own import, and
 * otherwise ship nothing. Collective, like the refresh. */
void gizmo_hydro_corridor_revalidate_ghost_pool(const char *stage);

/* Accessor for downstream corridor consumers. Returns a non-null pointer
 * iff gizmo_hydro_corridor_begin populated a usable Mode-A CSR for this
 * corridor span. nullptr otherwise: Mode B consumers use the corridor-built
 * active list (request-driven, no CSR); Mode A with active gas and no view
 * is a sequencing bug the consumers abort on (the quiet rebuild-your-own
 * fallback is retired). */
struct nlr_external_csr;
struct neighbor_loop_args;
const nlr_external_csr * gizmo_hydro_corridor_external_csr(bool need_host_rows = true);
void gizmo_hydro_corridor_bind_rows(neighbor_loop_args &args, const nlr_external_csr &csr);
int *gizmo_hydro_corridor_host_rows_for_csr(const nlr_external_csr *csr, uint64_t row_order,
                                          const char *site);
/* A transport keep can take the reserved host backing after its all-rank vote. */
uint64_t gizmo_hydro_corridor_deferred_transport_order(void);
int *gizmo_hydro_corridor_take_transport_row_reserve(void);

/* The shared symmetric gas list (gizmo_sym_*) as a caller-built list for the runner; the corridor
 * publishes one, the transport sub-steps build their own. query_radii is resized and filled here. */
struct gpu_neighbor_list_t;
void gizmo_sym_external_csr_view(nlr_external_csr *csr, std::vector<double> &query_radii, const char *owner_name,
                                 const struct gpu_neighbor_list_t *device, int n_rows,
                                 std::vector<double> *unscaled_radii = nullptr);

/* The same published view as plain arrays, for consumers that do not include the
 * runner header (the MG solve), with the device copy built with it (*device has no
 * neighbours when none was kept). Returns false when no view is published. The
 * arrays are the corridor's; re-fetch after every refresh. */
struct gpu_neighbor_list_t;
bool gizmo_hydro_corridor_csr_arrays(const int **rows, int *n_rows, const int64_t **offsets, const int **neighbors,
                                     const struct gpu_neighbor_list_t **device);

/* Return the ghost-pool import epoch that the published corridor CSR was built from
 * (0 if no corridor CSR view is currently published). Consumers that cache CSR arrays
 * across corridor ghost refreshes can compare this epoch before and after each refresh
 * to detect a fail-closed rebuild + republish. */
unsigned long long gizmo_hydro_corridor_pool_epoch(void);

/* Tear down the corridor at the end of hydro work for this step. Resets
 * the mode to UNSET so any unexpected read between steps is detectable.
 * Also clears the corridor's file-static external_csr view (does NOT
 * free gizmo_sym_*; that stays with gizmo_hydro_cleanup_symlist_and_ghosts). */
void gizmo_hydro_corridor_end(void);

/* GPU-resident active gas counter for device-in-place particle storage.
 * Implemented in hydro_force_loop.cc (a GPU TU); returns 1 if computed on GPU. */
int hydro_corridor_count_active_gas_gpu(const int *active_list, int n_act,
                                        long long *out_gas_with_mass,
                                        long long *out_gas_all, bool active_on_device);

/* Byte size of pre_hydro_force_ghost_payload (0 when compact pre-hydro refresh is disabled). */
size_t hydro_corridor_pre_hydro_force_payload_bytes(void);

/* Fused corridor-begin / gradient-entry readiness vote handoff.
 * Implemented in hydro/gradients_loop.cc so ghost_corridor_plan_build() can carry
 * hydro_gradient_calc()'s 5-int collective readiness vote in its existing MPI_Allreduce
 * when no intervening corridor phase runs before gradients. */
bool hydro_gradient_corridor_preflight(int gate_in[5]);
void hydro_gradient_corridor_publish_gate(const int gate_out[5], unsigned long long pool_epoch);
void hydro_gradient_corridor_release_gate(void);

#if !defined(HYDRO_SPH) && \
    !defined(HYDRO_VOLUME_CORRECTIONS) && \
    !defined(HYDRO_EXPLICIT_SWEPT_VOLUME) && \
    !defined(HYDRO_EXACT_FACE_CLOSURE) && \
    !defined(HYDRO_SHIFTED_FACE_CENTROID) && \
    !defined(KERNEL_CRK_FACES) && \
    !defined(CBE_INTEGRATOR_ON_GAS_MESH) && \
    !defined(SOLID_OWN_VELOCITY_GRADIENT) && \
    !defined(CHIMES) && \
    !defined(CHIMES_TURB_DIFF_IONS) && \
    !defined(SHEARING_BOX) && \
    !defined(BOX_SHEARING) && \
    !defined(RT_EVOLVE_INTENSITIES) && \
    !(defined(RT_SOLVER_EXPLICIT) && !defined(RT_EVOLVE_FLUX) && defined(RT_RADPRESSURE_IN_HYDRO)) && \
    !(defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION) && defined(RADTRANSFER)) && \
    !(defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES) && (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4))
#define HYDRO_CORRIDOR_COMPACT_IMPORT 1

/* SSOT POD wire payload for compact hydro-corridor initial ghost import (~984 B vs 3,008 B
 * full P+CellP on caar). Shared verbatim by host hydro_corridor.cc and GPU-direct
 * hydro_force_loop.cc so host-staged and GPU-direct peers exchange bit-identical bytes. */
struct corridor_import_payload {
    decltype(particle_data::Pos) Pos;
    decltype(particle_data::Mass) Mass;
    decltype(particle_data::KernelRadius) KernelRadius;
    decltype(particle_data::Ti_current) Ti_current;
    decltype(particle_data::dt_step) dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    decltype(particle_data::TimestepDilationFactor) TimestepDilationFactor;
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
    decltype(particle_data::DrkernNgbFactor) DrkernNgbFactor;
#endif
#if defined(TRANSPORT_SUBCYCLE) || (defined(MHD_MODIFIED_GRADIENT) && ((SLOPE_LIMITER_TOLERANCE == 0) || (defined(GENERAL_RELATIVITY) && (HYDRO_FIX_MESH_MOTION >= 5))))
    /* Consumed by Pd[b].Get_Particle_Size() in mg_gradient_correction.cc and by transport_restore tier2/substeps. */
    decltype(particle_data::NumNgb) NumNgb;
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    decltype(particle_data::Metallicity) Metallicity;
#endif
#if defined(SINK_WIND_SPAWN) || defined(BOX_BND_PARTICLES)
    decltype(particle_data::ID) ID;
#endif
#if defined(TRANSPORT_SUBCYCLE) && (defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1))
    decltype(particle_data::AGS_zeta) AGS_zeta;
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(DO_DENSITY_AROUND_NONGAS_PARTICLES)
    decltype(particle_data::GradRho) GradRho;
#endif
    decltype(gas_cell_data::Density) Density;
    decltype(gas_cell_data::Pressure) Pressure;
    decltype(gas_cell_data::VelPred) VelPred;
    decltype(gas_cell_data::NV_T) NV_T;
    decltype(gas_cell_data::ConditionNumber) ConditionNumber;
    decltype(gas_cell_data::MaxSignalVel) MaxSignalVel;
    decltype(gas_cell_data::Gradients) Gradients;
#ifdef GENERAL_RELATIVITY
    decltype(gas_cell_data::gr) gr;
#endif
#if !defined(HYDRO_KERNEL_SURFACE_VOLCORR) && !defined(EOS_ELASTIC)
    decltype(gas_cell_data::FaceClosureError) FaceClosureError;
#endif
    decltype(gas_cell_data::InternalEnergyPred) InternalEnergyPred;
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    decltype(gas_cell_data::CompositionType) CompositionType;
#endif
#ifdef EOS_CARRIES_YE
    decltype(gas_cell_data::Ye) Ye;
#endif
#ifdef EOS_CARRIES_ABAR
    decltype(gas_cell_data::Abar) Abar;
#endif
#ifdef EOS_ANEOS
    decltype(gas_cell_data::PhaseID) PhaseID;
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS) || defined(EOS_HELMHOLTZ) || defined(TRANSPORT_SUBCYCLE) || (defined(COOL_MOLECFRAC_NONEQM) && defined(EOS_SUBSTELLAR_ISM))
    decltype(gas_cell_data::Temperature) Temperature;
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS)
    decltype(gas_cell_data::u_anchor) u_anchor;
#endif
#ifdef EOS_ELASTIC
    decltype(gas_cell_data::Elastic_Stress_Tensor_Pred) Elastic_Stress_Tensor_Pred;
    decltype(gas_cell_data::RecentYieldMemory) RecentYieldMemory;
#ifdef EOS_ELASTIC_MELT
    decltype(gas_cell_data::StrengthFractionPred) StrengthFractionPred;
#endif
#ifdef EOS_DAMAGE_POROSITY
    decltype(gas_cell_data::Damage) Damage;
    decltype(gas_cell_data::Distention) Distention;
    decltype(gas_cell_data::ActiveCracks) ActiveCracks;
#if ((EOS_DAMAGE_POROSITY) & 1)
    decltype(gas_cell_data::TensileFlawsPerMass) TensileFlawsPerMass;
#endif
#endif
#endif
#if defined(MAGNETIC) || defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(COSMIC_RAY_FLUID) || defined(TRANSPORT_SUBCYCLE)
    decltype(gas_cell_data::Mass) CellMass;
#endif
#ifdef EOS_GENERAL
    decltype(gas_cell_data::SoundSpeed) SoundSpeed;
#endif
#if defined(EOS_CHEMISTRY_PROVIDES_GAMMA) || defined(TRANSPORT_SUBCYCLE)
    decltype(gas_cell_data::Gamma) Gamma;
#endif
#if defined(TRANSPORT_SUBCYCLE) || (defined(COOL_MOLECFRAC_NONEQM) && defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS))
    decltype(gas_cell_data::MeanMolecularWeight) MeanMolecularWeight;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    decltype(gas_cell_data::MolecularMassFraction) MolecularMassFraction;
#endif
#if defined(COOL_MOLECFRAC_NONEQM) || (defined(TRANSPORT_SUBCYCLE) && defined(RT_CHEM_PHOTOION))
    decltype(gas_cell_data::Ne) Ne;
#endif
#ifdef MAGNETIC
    decltype(gas_cell_data::BPred) BPred;
#if defined(TRANSPORT_SUBCYCLE) && defined(MHD_CONSTRAINED_GRADIENT)
    decltype(gas_cell_data::Face_Area) Face_Area;
#endif
#ifdef DIVBCLEANING_DEDNER
    decltype(gas_cell_data::PhiPred) PhiPred;
#endif
#endif
#ifdef MHD_MODIFIED_GRADIENT
    decltype(gas_cell_data::MG_cgcoeff) MG_cgcoeff;
    decltype(gas_cell_data::MG_piece_token) MG_piece_token;
    decltype(gas_cell_data::MG_envelope) MG_envelope;
#endif
#ifdef MHD_NON_IDEAL
    decltype(gas_cell_data::Eta_MHD_OhmicResistivity_Coeff) Eta_MHD_OhmicResistivity_Coeff;
    decltype(gas_cell_data::Eta_MHD_HallEffect_Coeff) Eta_MHD_HallEffect_Coeff;
    decltype(gas_cell_data::Eta_MHD_AmbiPolarDiffusion_Coeff) Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    decltype(gas_cell_data::NonIdealMHDFluxPred) NonIdealMHDFluxPred;
#endif
#ifdef TURB_DIFFUSION
    decltype(gas_cell_data::TD_DiffCoeff) TD_DiffCoeff;
#endif
#ifdef TURB_DIFF_DYNAMIC
    decltype(gas_cell_data::Norm_hat) Norm_hat;
    decltype(gas_cell_data::Velocity_bar) Velocity_bar;
    decltype(gas_cell_data::Velocity_hat) Velocity_hat;
    decltype(gas_cell_data::Dynamic_numerator) Dynamic_numerator;
    decltype(gas_cell_data::Dynamic_denominator) Dynamic_denominator;
    decltype(gas_cell_data::FilterWidth_bar) FilterWidth_bar;
    decltype(gas_cell_data::TD_DynDiffCoeff) TD_DynDiffCoeff;
    decltype(gas_cell_data::MagShear_bar) MagShear_bar;
    decltype(gas_cell_data::VelShear_bar) VelShear_bar;
#endif
#if defined(CONDUCTION) || defined(TURB_DIFF_ENERGY)
    decltype(gas_cell_data::Kappa_Conduction) Kappa_Conduction;
#endif
#if defined(VISCOSITY) || defined(TURB_DIFF_VELOCITY)
    decltype(gas_cell_data::Eta_ShearViscosity) Eta_ShearViscosity;
    decltype(gas_cell_data::Zeta_BulkViscosity) Zeta_BulkViscosity;
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
    decltype(gas_cell_data::Rad_E_gamma_Pred) Rad_E_gamma_Pred;
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    decltype(gas_cell_data::ET) ET;
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
    decltype(gas_cell_data::Rad_Flux_Pred) Rad_Flux_Pred;
#endif
#ifdef RT_SOLVER_EXPLICIT
    decltype(gas_cell_data::Rad_Kappa) Rad_Kappa;
#ifdef RT_INFRARED
    decltype(gas_cell_data::Radiation_Temperature) Radiation_Temperature;
#ifdef TRANSPORT_SUBCYCLE
    decltype(gas_cell_data::Dust_Temperature) Dust_Temperature;
#endif
#endif
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || (defined(TRANSPORT_SUBCYCLE) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)))
    decltype(gas_cell_data::Rad_Flux_Limiter) Rad_Flux_Limiter;
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    decltype(gas_cell_data::Rad_Flux_UV) Rad_Flux_UV;
    decltype(gas_cell_data::Rad_Flux_EUV) Rad_Flux_EUV;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    decltype(gas_cell_data::Transport_Dt_Subcycle) Transport_Dt_Subcycle;
#endif
#ifdef GALSF_SUBGRID_WINDS
    decltype(gas_cell_data::DelayTime) DelayTime;
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    decltype(gas_cell_data::ParticleVel) ParticleVel;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
    decltype(gas_cell_data::n_e_cell) n_e_cell;
    decltype(gas_cell_data::T_e_cell) T_e_cell;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
    decltype(gas_cell_data::E_battery_T2_cell) E_battery_T2_cell;
#endif
#ifdef COSMIC_RAY_FLUID
    decltype(gas_cell_data::CosmicRayEnergy) CosmicRayEnergy;
    decltype(gas_cell_data::CosmicRayEnergyPred) CosmicRayEnergyPred;
    decltype(gas_cell_data::CosmicRayDiffusionCoeff) CosmicRayDiffusionCoeff;
    decltype(gas_cell_data::CosmicRayFluxPred) CosmicRayFluxPred;
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    decltype(gas_cell_data::CosmicRayAlfvenEnergyPred) CosmicRayAlfvenEnergyPred;
#endif
#if defined(CRFLUID_EVOLVE_SPECTRUM)
    decltype(gas_cell_data::CosmicRay_Number_in_Bin) CosmicRay_Number_in_Bin;
    decltype(gas_cell_data::Flux_Number_to_Energy_Correction_Factor) Flux_Number_to_Energy_Correction_Factor;
#endif
#endif
    decltype(particle_data::Type) Type;
#if defined(MAGNETIC) && defined(MHD_CONSTRAINED_GRADIENT)
    decltype(gas_cell_data::FlagForConstrainedGradients) FlagForConstrainedGradients;
#endif
    decltype(particle_data::TimeBin) TimeBin;
#ifdef HYDRO_MULTIFLUID
    decltype(particle_data::FluidType) FluidType;
#endif
};

struct CorridorScalarCopyPolicy {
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
    template <class T>
    KOKKOS_INLINE_FUNCTION void zero(T &dst) const { dst = 0; }
    KOKKOS_INLINE_FUNCTION void zero_bytes(void *dst, size_t nbytes) const { memset(dst, 0, nbytes); }
};

/* SSOT field-copy visitors shared by host pack/unpack and GPU TeamPolicy pack/unpack.
 * Callers must zero `dst` (pack) before invoking and compute `is_gas` from immutable inputs. */
template <class CopyPolicy>
static KOKKOS_INLINE_FUNCTION void corridor_import_pack_with_policy(
    const struct particle_data &p, const struct gas_cell_data *c_ptr,
    bool is_gas, struct corridor_import_payload &dst, const CopyPolicy &cp)
{
    cp.copy(dst.Type,         p.Type);
    cp.copy(dst.TimeBin,      p.TimeBin);
    cp.copy(dst.Ti_current,   p.Ti_current);
    cp.copy(dst.Pos,          p.Pos);
    cp.copy(dst.Mass,         p.Mass);
    cp.copy(dst.KernelRadius, p.KernelRadius);
    cp.copy(dst.dt_step,      p.dt_step);
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    cp.copy(dst.TimestepDilationFactor, p.TimestepDilationFactor);
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
    cp.copy(dst.DrkernNgbFactor, p.DrkernNgbFactor);
#endif
#if defined(TRANSPORT_SUBCYCLE) || (defined(MHD_MODIFIED_GRADIENT) && ((SLOPE_LIMITER_TOLERANCE == 0) || (defined(GENERAL_RELATIVITY) && (HYDRO_FIX_MESH_MOTION >= 5))))
    cp.copy(dst.NumNgb, p.NumNgb);
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    cp.copy_bytes(dst.Metallicity, p.Metallicity, sizeof(dst.Metallicity));
#endif
#if defined(SINK_WIND_SPAWN) || defined(BOX_BND_PARTICLES)
    cp.copy(dst.ID, p.ID);
#endif
#if defined(TRANSPORT_SUBCYCLE) && (defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1))
    cp.copy(dst.AGS_zeta, p.AGS_zeta);
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(DO_DENSITY_AROUND_NONGAS_PARTICLES)
    cp.copy(dst.GradRho, p.GradRho);
#endif
#ifdef HYDRO_MULTIFLUID
    cp.copy(dst.FluidType, p.FluidType);
#endif
    if(!is_gas) {return;}
    const struct gas_cell_data &c = *c_ptr;
    cp.copy(dst.Density,         c.Density);
    cp.copy(dst.Pressure,        c.Pressure);
    cp.copy(dst.VelPred,         c.VelPred);
    cp.copy(dst.NV_T,            c.NV_T);
    cp.copy(dst.ConditionNumber, c.ConditionNumber);
    cp.copy(dst.MaxSignalVel,    c.MaxSignalVel);
    cp.copy_bytes(&dst.Gradients, &c.Gradients, sizeof(dst.Gradients));
#ifdef GENERAL_RELATIVITY
    cp.copy(dst.gr, c.gr);
#endif
#if !defined(HYDRO_KERNEL_SURFACE_VOLCORR) && !defined(EOS_ELASTIC)
    cp.copy(dst.FaceClosureError, c.FaceClosureError);
#endif
    cp.copy(dst.InternalEnergyPred, c.InternalEnergyPred);
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    cp.copy(dst.CompositionType, c.CompositionType);
#endif
#ifdef EOS_CARRIES_YE
    cp.copy(dst.Ye, c.Ye);
#endif
#ifdef EOS_CARRIES_ABAR
    cp.copy(dst.Abar, c.Abar);
#endif
#ifdef EOS_ANEOS
    cp.copy(dst.PhaseID, c.PhaseID);
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS) || defined(EOS_HELMHOLTZ) || defined(TRANSPORT_SUBCYCLE) || (defined(COOL_MOLECFRAC_NONEQM) && defined(EOS_SUBSTELLAR_ISM))
    cp.copy(dst.Temperature, c.Temperature);
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS)
    cp.copy(dst.u_anchor, c.u_anchor);
#endif
#ifdef EOS_ELASTIC
    cp.copy(dst.Elastic_Stress_Tensor_Pred, c.Elastic_Stress_Tensor_Pred);
    cp.copy(dst.RecentYieldMemory, c.RecentYieldMemory);
#ifdef EOS_ELASTIC_MELT
    cp.copy(dst.StrengthFractionPred, c.StrengthFractionPred);
#endif
#ifdef EOS_DAMAGE_POROSITY
    cp.copy(dst.Damage, c.Damage);
    cp.copy(dst.Distention, c.Distention);
    cp.copy(dst.ActiveCracks, c.ActiveCracks);
#if ((EOS_DAMAGE_POROSITY) & 1)
    cp.copy(dst.TensileFlawsPerMass, c.TensileFlawsPerMass);
#endif
#endif
#endif
#if defined(MAGNETIC) || defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(COSMIC_RAY_FLUID) || defined(TRANSPORT_SUBCYCLE)
    cp.copy(dst.CellMass, c.Mass);
#endif
#ifdef EOS_GENERAL
    cp.copy(dst.SoundSpeed, c.SoundSpeed);
#endif
#if defined(EOS_CHEMISTRY_PROVIDES_GAMMA) || defined(TRANSPORT_SUBCYCLE)
    cp.copy(dst.Gamma, c.Gamma);
#endif
#if defined(TRANSPORT_SUBCYCLE) || (defined(COOL_MOLECFRAC_NONEQM) && defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS))
    cp.copy(dst.MeanMolecularWeight, c.MeanMolecularWeight);
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    cp.copy(dst.MolecularMassFraction, c.MolecularMassFraction);
#endif
#if defined(COOL_MOLECFRAC_NONEQM) || (defined(TRANSPORT_SUBCYCLE) && defined(RT_CHEM_PHOTOION))
    cp.copy(dst.Ne, c.Ne);
#endif
#ifdef MAGNETIC
    cp.copy(dst.BPred, c.BPred);
#ifdef MHD_CONSTRAINED_GRADIENT
    cp.copy(dst.FlagForConstrainedGradients, c.FlagForConstrainedGradients);
#ifdef TRANSPORT_SUBCYCLE
    cp.copy(dst.Face_Area, c.Face_Area);
#endif
#endif
#ifdef DIVBCLEANING_DEDNER
    cp.copy(dst.PhiPred, c.PhiPred);
#endif
#endif
#ifdef MHD_MODIFIED_GRADIENT
    cp.copy(dst.MG_cgcoeff,     c.MG_cgcoeff);
    cp.copy(dst.MG_piece_token, c.MG_piece_token);
    cp.copy(dst.MG_envelope,    c.MG_envelope);
#endif
#ifdef MHD_NON_IDEAL
    cp.copy(dst.Eta_MHD_OhmicResistivity_Coeff,   c.Eta_MHD_OhmicResistivity_Coeff);
    cp.copy(dst.Eta_MHD_HallEffect_Coeff,         c.Eta_MHD_HallEffect_Coeff);
    cp.copy(dst.Eta_MHD_AmbiPolarDiffusion_Coeff, c.Eta_MHD_AmbiPolarDiffusion_Coeff);
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    cp.copy(dst.NonIdealMHDFluxPred, c.NonIdealMHDFluxPred);
#endif
#ifdef TURB_DIFFUSION
    cp.copy(dst.TD_DiffCoeff, c.TD_DiffCoeff);
#endif
#ifdef TURB_DIFF_DYNAMIC
    cp.copy(dst.Norm_hat,            c.Norm_hat);
    cp.copy(dst.Velocity_bar,        c.Velocity_bar);
    cp.copy(dst.Velocity_hat,        c.Velocity_hat);
    cp.copy(dst.Dynamic_numerator,   c.Dynamic_numerator);
    cp.copy(dst.Dynamic_denominator, c.Dynamic_denominator);
    cp.copy(dst.FilterWidth_bar,     c.FilterWidth_bar);
    cp.copy(dst.TD_DynDiffCoeff,     c.TD_DynDiffCoeff);
    cp.copy(dst.MagShear_bar,        c.MagShear_bar);
    cp.copy(dst.VelShear_bar,        c.VelShear_bar);
#endif
#if defined(CONDUCTION) || defined(TURB_DIFF_ENERGY)
    cp.copy(dst.Kappa_Conduction, c.Kappa_Conduction);
#endif
#if defined(VISCOSITY) || defined(TURB_DIFF_VELOCITY)
    cp.copy(dst.Eta_ShearViscosity, c.Eta_ShearViscosity);
    cp.copy(dst.Zeta_BulkViscosity, c.Zeta_BulkViscosity);
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
    cp.copy_bytes(dst.Rad_E_gamma_Pred, c.Rad_E_gamma_Pred, sizeof(dst.Rad_E_gamma_Pred));
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    cp.copy_bytes(dst.ET, c.ET, sizeof(dst.ET));
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
    cp.copy_bytes(dst.Rad_Flux_Pred, c.Rad_Flux_Pred, sizeof(dst.Rad_Flux_Pred));
#endif
#ifdef RT_SOLVER_EXPLICIT
    cp.copy_bytes(dst.Rad_Kappa, c.Rad_Kappa, sizeof(dst.Rad_Kappa));
#ifdef RT_INFRARED
    cp.copy(dst.Radiation_Temperature, c.Radiation_Temperature);
#ifdef TRANSPORT_SUBCYCLE
    cp.copy(dst.Dust_Temperature, c.Dust_Temperature);
#endif
#endif
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || (defined(TRANSPORT_SUBCYCLE) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)))
    cp.copy_bytes(dst.Rad_Flux_Limiter, c.Rad_Flux_Limiter, sizeof(dst.Rad_Flux_Limiter));
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    cp.copy(dst.Rad_Flux_UV, c.Rad_Flux_UV);
    cp.copy(dst.Rad_Flux_EUV, c.Rad_Flux_EUV);
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    cp.copy(dst.Transport_Dt_Subcycle, c.Transport_Dt_Subcycle);
#endif
#ifdef GALSF_SUBGRID_WINDS
    cp.copy(dst.DelayTime, c.DelayTime);
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    cp.copy(dst.ParticleVel, c.ParticleVel);
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
    cp.copy(dst.n_e_cell, c.n_e_cell);
    cp.copy(dst.T_e_cell, c.T_e_cell);
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
    cp.copy(dst.E_battery_T2_cell, c.E_battery_T2_cell);
#endif
#ifdef COSMIC_RAY_FLUID
    cp.copy_bytes(dst.CosmicRayEnergy, c.CosmicRayEnergy, sizeof(dst.CosmicRayEnergy));
    cp.copy_bytes(dst.CosmicRayEnergyPred, c.CosmicRayEnergyPred, sizeof(dst.CosmicRayEnergyPred));
    cp.copy_bytes(dst.CosmicRayDiffusionCoeff, c.CosmicRayDiffusionCoeff, sizeof(dst.CosmicRayDiffusionCoeff));
    cp.copy_bytes(dst.CosmicRayFluxPred, c.CosmicRayFluxPred, sizeof(dst.CosmicRayFluxPred));
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    cp.copy_bytes(dst.CosmicRayAlfvenEnergyPred, c.CosmicRayAlfvenEnergyPred, sizeof(dst.CosmicRayAlfvenEnergyPred));
#endif
#if defined(CRFLUID_EVOLVE_SPECTRUM)
    cp.copy_bytes(dst.CosmicRay_Number_in_Bin, c.CosmicRay_Number_in_Bin, sizeof(dst.CosmicRay_Number_in_Bin));
    cp.copy_bytes(dst.Flux_Number_to_Energy_Correction_Factor, c.Flux_Number_to_Energy_Correction_Factor, sizeof(dst.Flux_Number_to_Energy_Correction_Factor));
#endif
#endif
}

template <class CopyPolicy>
static KOKKOS_INLINE_FUNCTION void corridor_import_unpack_with_policy(
    struct particle_data &p, struct gas_cell_data *c_ptr,
    bool is_gas, const struct corridor_import_payload &src, const CopyPolicy &cp)
{
    cp.copy(p.Type,         src.Type);
    cp.copy(p.TimeBin,      src.TimeBin);
    cp.copy(p.Ti_current,   src.Ti_current);
    cp.copy(p.Pos,          src.Pos);
    cp.copy(p.Mass,         src.Mass);
    cp.copy(p.KernelRadius, src.KernelRadius);
    cp.copy(p.dt_step,      src.dt_step);
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    cp.copy(p.TimestepDilationFactor, src.TimestepDilationFactor);
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
    cp.copy(p.DrkernNgbFactor, src.DrkernNgbFactor);
#endif
#if defined(TRANSPORT_SUBCYCLE) || (defined(MHD_MODIFIED_GRADIENT) && ((SLOPE_LIMITER_TOLERANCE == 0) || (defined(GENERAL_RELATIVITY) && (HYDRO_FIX_MESH_MOTION >= 5))))
    cp.copy(p.NumNgb, src.NumNgb);
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    cp.copy_bytes(p.Metallicity, src.Metallicity, sizeof(p.Metallicity));
#endif
#if defined(SINK_WIND_SPAWN) || defined(BOX_BND_PARTICLES)
    cp.copy(p.ID, src.ID);
#endif
#if defined(TRANSPORT_SUBCYCLE) && (defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1))
    cp.copy(p.AGS_zeta, src.AGS_zeta);
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(DO_DENSITY_AROUND_NONGAS_PARTICLES)
    cp.copy(p.GradRho, src.GradRho);
#endif
#ifdef HYDRO_MULTIFLUID
    cp.copy(p.FluidType, src.FluidType);
#endif
    cp.zero_bytes(&p.Vel, sizeof(p.Vel));
    cp.zero(p.ForceSoftening);
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
    cp.zero(p.AGS_KernelRadius);
#endif
#ifdef DILATION_FOR_STELLAR_KINEMATICS_ONLY
    cp.zero_bytes(&p.vel_of_nearest_special, sizeof(p.vel_of_nearest_special));
#endif
    cp.zero(p.wakeup);
    if(!is_gas) {return;}
    struct gas_cell_data &c = *c_ptr;
    cp.copy(c.Density,         src.Density);
    cp.copy(c.Pressure,        src.Pressure);
    cp.copy(c.VelPred,         src.VelPred);
    cp.copy(c.NV_T,            src.NV_T);
    cp.copy(c.ConditionNumber, src.ConditionNumber);
    cp.copy(c.MaxSignalVel,    src.MaxSignalVel);
    cp.copy_bytes(&c.Gradients, &src.Gradients, sizeof(c.Gradients));
#ifdef GENERAL_RELATIVITY
    cp.copy(c.gr, src.gr);
#endif
#if !defined(HYDRO_KERNEL_SURFACE_VOLCORR) && !defined(EOS_ELASTIC)
    cp.copy(c.FaceClosureError, src.FaceClosureError);
#endif
    cp.copy(c.InternalEnergyPred, src.InternalEnergyPred);
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    cp.copy(c.CompositionType, src.CompositionType);
#endif
#ifdef EOS_CARRIES_YE
    cp.copy(c.Ye, src.Ye);
#endif
#ifdef EOS_CARRIES_ABAR
    cp.copy(c.Abar, src.Abar);
#endif
#ifdef EOS_ANEOS
    cp.copy(c.PhaseID, src.PhaseID);
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS) || defined(EOS_HELMHOLTZ) || defined(TRANSPORT_SUBCYCLE) || (defined(COOL_MOLECFRAC_NONEQM) && defined(EOS_SUBSTELLAR_ISM))
    cp.copy(c.Temperature, src.Temperature);
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS)
    cp.copy(c.u_anchor, src.u_anchor);
#endif
#ifdef EOS_ELASTIC
    cp.copy(c.Elastic_Stress_Tensor_Pred, src.Elastic_Stress_Tensor_Pred);
    cp.copy(c.RecentYieldMemory, src.RecentYieldMemory);
#ifdef EOS_ELASTIC_MELT
    cp.copy(c.StrengthFractionPred, src.StrengthFractionPred);
#endif
#ifdef EOS_DAMAGE_POROSITY
    cp.copy(c.Damage, src.Damage);
    cp.copy(c.Distention, src.Distention);
    cp.copy(c.ActiveCracks, src.ActiveCracks);
#if ((EOS_DAMAGE_POROSITY) & 1)
    cp.copy(c.TensileFlawsPerMass, src.TensileFlawsPerMass);
#endif
#endif
#endif
#if defined(MAGNETIC) || defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(COSMIC_RAY_FLUID) || defined(TRANSPORT_SUBCYCLE)
    cp.copy(c.Mass, src.CellMass);
#endif
#ifdef EOS_GENERAL
    cp.copy(c.SoundSpeed, src.SoundSpeed);
#endif
#if defined(EOS_CHEMISTRY_PROVIDES_GAMMA) || defined(TRANSPORT_SUBCYCLE)
    cp.copy(c.Gamma, src.Gamma);
#endif
#if defined(TRANSPORT_SUBCYCLE) || (defined(COOL_MOLECFRAC_NONEQM) && defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS))
    cp.copy(c.MeanMolecularWeight, src.MeanMolecularWeight);
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    cp.copy(c.MolecularMassFraction, src.MolecularMassFraction);
#endif
#if defined(COOL_MOLECFRAC_NONEQM) || (defined(TRANSPORT_SUBCYCLE) && defined(RT_CHEM_PHOTOION))
    cp.copy(c.Ne, src.Ne);
#endif
#ifdef MAGNETIC
    cp.copy(c.BPred, src.BPred);
#ifdef MHD_CONSTRAINED_GRADIENT
    cp.copy(c.FlagForConstrainedGradients, src.FlagForConstrainedGradients);
#ifdef TRANSPORT_SUBCYCLE
    cp.copy(c.Face_Area, src.Face_Area);
#endif
#endif
#ifdef DIVBCLEANING_DEDNER
    cp.copy(c.PhiPred, src.PhiPred);
#endif
#endif
#ifdef MHD_MODIFIED_GRADIENT
    cp.copy(c.MG_cgcoeff,     src.MG_cgcoeff);
    cp.copy(c.MG_piece_token, src.MG_piece_token);
    cp.copy(c.MG_envelope,    src.MG_envelope);
#endif
#ifdef MHD_NON_IDEAL
    cp.copy(c.Eta_MHD_OhmicResistivity_Coeff,   src.Eta_MHD_OhmicResistivity_Coeff);
    cp.copy(c.Eta_MHD_HallEffect_Coeff,         src.Eta_MHD_HallEffect_Coeff);
    cp.copy(c.Eta_MHD_AmbiPolarDiffusion_Coeff, src.Eta_MHD_AmbiPolarDiffusion_Coeff);
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    cp.copy(c.NonIdealMHDFluxPred, src.NonIdealMHDFluxPred);
#endif
#ifdef TURB_DIFFUSION
    cp.copy(c.TD_DiffCoeff, src.TD_DiffCoeff);
#endif
#ifdef TURB_DIFF_DYNAMIC
    cp.copy(c.Norm_hat,            src.Norm_hat);
    cp.copy(c.Velocity_bar,        src.Velocity_bar);
    cp.copy(c.Velocity_hat,        src.Velocity_hat);
    cp.copy(c.Dynamic_numerator,   src.Dynamic_numerator);
    cp.copy(c.Dynamic_denominator, src.Dynamic_denominator);
    cp.copy(c.FilterWidth_bar,     src.FilterWidth_bar);
    cp.copy(c.TD_DynDiffCoeff,     src.TD_DynDiffCoeff);
    cp.copy(c.MagShear_bar,        src.MagShear_bar);
    cp.copy(c.VelShear_bar,        src.VelShear_bar);
#endif
#if defined(CONDUCTION) || defined(TURB_DIFF_ENERGY)
    cp.copy(c.Kappa_Conduction, src.Kappa_Conduction);
#endif
#if defined(VISCOSITY) || defined(TURB_DIFF_VELOCITY)
    cp.copy(c.Eta_ShearViscosity, src.Eta_ShearViscosity);
    cp.copy(c.Zeta_BulkViscosity, src.Zeta_BulkViscosity);
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
    cp.copy_bytes(c.Rad_E_gamma_Pred, src.Rad_E_gamma_Pred, sizeof(c.Rad_E_gamma_Pred));
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    cp.copy_bytes(c.ET, src.ET, sizeof(c.ET));
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
    cp.copy_bytes(c.Rad_Flux_Pred, src.Rad_Flux_Pred, sizeof(c.Rad_Flux_Pred));
#endif
#ifdef RT_SOLVER_EXPLICIT
    cp.copy_bytes(c.Rad_Kappa, src.Rad_Kappa, sizeof(c.Rad_Kappa));
#ifdef RT_INFRARED
    cp.copy(c.Radiation_Temperature, src.Radiation_Temperature);
#ifdef TRANSPORT_SUBCYCLE
    cp.copy(c.Dust_Temperature, src.Dust_Temperature);
#endif
#endif
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || (defined(TRANSPORT_SUBCYCLE) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)))
    cp.copy_bytes(c.Rad_Flux_Limiter, src.Rad_Flux_Limiter, sizeof(c.Rad_Flux_Limiter));
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    cp.copy(c.Rad_Flux_UV, src.Rad_Flux_UV);
    cp.copy(c.Rad_Flux_EUV, src.Rad_Flux_EUV);
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    cp.copy(c.Transport_Dt_Subcycle, src.Transport_Dt_Subcycle);
#endif
#ifdef GALSF_SUBGRID_WINDS
    cp.copy(c.DelayTime, src.DelayTime);
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    cp.copy(c.ParticleVel, src.ParticleVel);
    cp.zero(c.dMass);
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
    cp.zero(c.dHydroMomentum);
    cp.zero(c.dHydroEnergy);
#endif
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
    cp.copy(c.n_e_cell, src.n_e_cell);
    cp.copy(c.T_e_cell, src.T_e_cell);
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
    cp.copy(c.E_battery_T2_cell, src.E_battery_T2_cell);
#endif
#ifdef COSMIC_RAY_FLUID
    cp.copy_bytes(c.CosmicRayEnergy, src.CosmicRayEnergy, sizeof(c.CosmicRayEnergy));
    cp.copy_bytes(c.CosmicRayEnergyPred, src.CosmicRayEnergyPred, sizeof(c.CosmicRayEnergyPred));
    cp.copy_bytes(c.CosmicRayDiffusionCoeff, src.CosmicRayDiffusionCoeff, sizeof(c.CosmicRayDiffusionCoeff));
    cp.copy_bytes(c.CosmicRayFluxPred, src.CosmicRayFluxPred, sizeof(c.CosmicRayFluxPred));
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    cp.copy_bytes(c.CosmicRayAlfvenEnergyPred, src.CosmicRayAlfvenEnergyPred, sizeof(c.CosmicRayAlfvenEnergyPred));
#endif
#if defined(CRFLUID_EVOLVE_SPECTRUM)
    cp.copy_bytes(c.CosmicRay_Number_in_Bin, src.CosmicRay_Number_in_Bin, sizeof(c.CosmicRay_Number_in_Bin));
    cp.copy_bytes(c.Flux_Number_to_Energy_Correction_Factor, src.Flux_Number_to_Energy_Correction_Factor, sizeof(c.Flux_Number_to_Energy_Correction_Factor));
#endif
#endif
}

static KOKKOS_INLINE_FUNCTION void corridor_import_pack_one(
    const struct particle_data *P_arr, const struct gas_cell_data *C_arr,
    int n_gas, int index, struct corridor_import_payload &dst)
{
    memset(&dst, 0, sizeof(dst));
    const struct particle_data &p = P_arr[index];
    const bool is_gas = (p.Type == 0 && index >= 0 && index < n_gas);
    corridor_import_pack_with_policy(p, is_gas ? &C_arr[index] : nullptr, is_gas, dst, CorridorScalarCopyPolicy{});
}

static KOKKOS_INLINE_FUNCTION void corridor_import_unpack_one(
    struct particle_data *P_arr, struct gas_cell_data *C_arr,
    int max_gas_slots, int index, const struct corridor_import_payload &src)
{
    const bool is_gas = (src.Type == 0 && index >= 0 && index < max_gas_slots);
    corridor_import_unpack_with_policy(P_arr[index], is_gas ? &C_arr[index] : nullptr, is_gas, src, CorridorScalarCopyPolicy{});
}

int corridor_import_pack_device(const int *d_slots, char *d_buf, int n, size_t rb);
int corridor_import_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                  const int *h_slots, int class_id);
#endif /* HYDRO_CORRIDOR_COMPACT_IMPORT */

#endif /* HYDRO_CORRIDOR_H */
