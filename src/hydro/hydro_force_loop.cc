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
 *     MFV GAS_ADD(dMass))
 *   - DeviceContext extension lifecycle (UVM int[TIMEBINS] for
 *     TimeBinActive, UVM int for need_wakeup)
 *   - Ghost lifecycle (ghost_writeback_begin pre-zeros ghost-region
 *     wakeup + MFV dMass before bundle snapshot; ghost_writeback_end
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
#include "../system/gpu_particles_arena.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../mesh/kernel.h"                   /* MUST precede hydro_force_loop.h
                                                * — kernel.h has no include guards */
#include "../eos/eos_functions.h"
#ifdef RADTRANSFER
#include "../radiation/rt_functions.h"
#endif
#include "../mesh/neighbor_loop_runner.h"
#include "../mesh/neighbor_list.h"            /* gizmo_sym_* globals */
#include "../mesh/ghost_symlist_lifecycle.h"  /* gizmo_hydro_cleanup_symlist_and_ghosts */
#include "../mesh/ghost_writeback.h"
#include "../mesh/ghost_writeback_ops.h"      /* GHOST_WRITEBACK_BUNDLE_* macros */
#include "hydro_corridor.h"
#include "cr_shock_finder.h"
#include "hydro_force_loop.h"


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

/* Persistent tiny SharedSpace pool for TimeBinActive_uvm[TIMEBINS] + need_wakeup_uvm[1]
 * (released before Kokkos::finalize() via hydro_force_device_ctx_pool_release()). */
static int *g_hf_tb_uvm = nullptr;
static int *g_hf_nw_uvm = nullptr;
static int  g_hf_last_call_had_wakeup = 1;   /* conservative default; cleared by cleanup_device_context when *need_wakeup_uvm==0 */

void hydro_force_device_ctx_pool_release(void)
{
    if(g_hf_nw_uvm) { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_hf_nw_uvm); g_hf_nw_uvm = nullptr; }
    if(g_hf_tb_uvm) { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_hf_tb_uvm); g_hf_tb_uvm = nullptr; }
}

void HydroForceSpec::populate_device_context(const neighbor_loop_args& args,
                                              DeviceContext& ctx)
{
    /* All owned pointers null before the first request, so a failure part-way
     * leaves nothing indeterminate for cleanup_device_context to release. */
    ctx.TimeBinActive_uvm = NULL; ctx.need_wakeup_uvm = NULL;
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
    ctx.ismdc_uvm = nullptr;
#endif
    ctx.wakeup_dirty = wakeup_sidecar_device_view();   /* global UVM sidecar; kernel marks on wakeup */
    if(ctx.host_only) {
        ctx.TimeBinActive_uvm = new (std::nothrow) int[TIMEBINS];
        ctx.need_wakeup_uvm = new (std::nothrow) int[1];
    } else {
        if(!g_hf_tb_uvm) { g_hf_tb_uvm = (int *) gizmo_gpu_alloc_shared(TIMEBINS * sizeof(int), "hf_timebin_uvm"); }
        if(!g_hf_nw_uvm) { g_hf_nw_uvm = (int *) gizmo_gpu_alloc_shared(sizeof(int), "hf_wakeup_uvm"); }
        ctx.TimeBinActive_uvm = g_hf_tb_uvm;
        ctx.need_wakeup_uvm   = g_hf_nw_uvm;
    }
    if(!ctx.TimeBinActive_uvm || !ctx.need_wakeup_uvm) {
        ctx.populate_failed = 1;
        gizmo_request_controlled_stop(7722,
            "hydro forces: could not stage the timebin table; the forces are not computed",
            __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    for(int k = 0; k < TIMEBINS; k++) { ctx.TimeBinActive_uvm[k] = TimeBinActive[k]; }
    *ctx.need_wakeup_uvm = 0;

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
    if(ctx.need_wakeup_uvm) {
        if(*ctx.need_wakeup_uvm) {
            NeedToWakeupParticles_local = 1;
            g_hf_last_call_had_wakeup = 1;
        } else if(!ctx.populate_failed) {
            g_hf_last_call_had_wakeup = 0;
        }
        if(ctx.host_only) { delete[] ctx.need_wakeup_uvm; }
        else if(ctx.need_wakeup_uvm != g_hf_nw_uvm) { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(ctx.need_wakeup_uvm); }
        ctx.need_wakeup_uvm = nullptr;
    }
    if(ctx.TimeBinActive_uvm) {
        if(ctx.host_only) { delete[] ctx.TimeBinActive_uvm; }
        else if(ctx.TimeBinActive_uvm != g_hf_tb_uvm) { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(ctx.TimeBinActive_uvm); }
        ctx.TimeBinActive_uvm = nullptr;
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

void HydroForceSpec::ghost_writeback_begin(const neighbor_loop_args& args,
                                            const NeighborLoopPlan& /*plan*/)
{
    /* Conservative default for this call: zero-active ranks cannot wake any ghost,
     * while active ranks stay at 1 until cleanup_device_context confirms *need_wakeup_uvm==0. */
    g_hf_last_call_had_wakeup = (args.num_active > 0) ? 1 : 0;
    int num_ghosts = ghost_get_num_ghosts();
    int num_local  = ghost_get_num_local();
    if(num_ghosts > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_ghosts))
#endif
        for(int g = 0; g < num_ghosts; g++) {
            int j = num_local + g;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            CellP[j].dMass = 0;
#endif
            P[j].wakeup = 0;
        }
    }
    /* ghost_writeback_begin_bundle snapshots the pre-zeroed ghosts and calls
     * gpu_particles_arena_invalidate() once when num_ghosts > 0. */
    ghost_writeback_begin_bundle(hydro_force_ghost_writeback_bundle_ptr());
}

void HydroForceSpec::ghost_writeback_end(const neighbor_loop_args& /*args*/,
                                          const NeighborLoopPlan& /*plan*/)
{
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    /* MFV bundle also carries CellP[j].dMass, which can be non-zero without any wakeup. */
    const int skip_local_scan = 0;
#else
    const int skip_local_scan = (g_hf_last_call_had_wakeup == 0) ? 1 : 0;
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
#ifdef GENERAL_RELATIVITY
    CellP[i].DtVolume += out->DtVolume;
#endif
#if defined(TWO_TEMPERATURE_PLASMA) && (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
    CellP[i].DtInternalEnergy_FromConduction += out->DtInternalEnergy_FromConduction;
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[i].DtMass       += out->DtMass;
    CellP[i].dMass        += out->dMass;
    CellP[i].GravWorkTerm += out->GravWorkTerm;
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
 * Campaign 14 Wave 2 (W2-C): GPU-fused HydroForceSpec writeback +
 * hydro_final_operations_and_cleanup().
 *
 * Dual-backend portability:
 *   - Discrete GPUs (`device_reads_in_place() == 0`, Frontier MI250X): ZERO
 *     XNACK reads/writes to host-preferred P/CellP. Uses 2x32 MiB pinned H2D
 *     gather of HydroFinalIn -> fused GPU writeback + hydro_final in HBM ->
 *     2x32 MiB pinned D2H scatter of HydroFinalOut.
 *   - Coherent/unified GPUs (`device_reads_in_place() == 1`, Horizon GB200 /
 *     Vista GH200): zero-copy in-place fusion directly on canonical
 *     P_canon / CellP_canon (ZERO H2D, ZERO D2H, zero pool allocation).
 *   - CPU OpenMP or tiny-N (`< GIZMO_HFINAL_GPU_MIN_ACTIVE`): untouched host path.
 * ========================================================================== */
#if GIZMO_HYDRO_FINAL_GPU_FUSED

static constexpr int    GIZMO_HFINAL_GPU_MIN_ACTIVE    = 4096;
static constexpr size_t GIZMO_HFINAL_DEV_POOL_MAX_BYTES = (size_t)2ULL << 30; /* 2 GiB cap */

struct HydroFinalIn {
    MyFloat  Mass;
    MyFloat  KernelRadius;
    double   ParticleSize;
    double   dt_phys;
    double   cs_eff;
    MyDouble Density;
    MyDouble Pressure;
    MyDouble InternalEnergyPred;
    MyDouble Gamma;
    Vec3<MyDouble> VelPred;
#ifdef HYDRO_MULTIFLUID
    unsigned char FluidType;
#endif
#ifdef MAGNETIC
    Vec3<MyDouble> BPred;
#endif
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX)
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    double Transport_Dt_Subcycle;
#endif
    MyFloat  Rad_E_gamma_Pred[N_RT_FREQ_BINS];
    Vec3<MyFloat> Rad_Flux_Pred[N_RT_FREQ_BINS];
    MyFloat  Rad_Kappa[N_RT_FREQ_BINS];
    SymmetricTensor2<MyFloat> ET[N_RT_FREQ_BINS];
#ifdef RT_INFRARED
    double Dust_Temperature;
    double Radiation_Temperature;
    double Zfac;
    double zmetals;
    double x_elec;
    double Tgas_pred;
    double k_mol_scale;
#ifdef COOLING
    double ir_x_H0;
    double ir_x_Hp;
#endif
#endif
#endif /* RT_RAD_PRESSURE_FORCES && RT_EVOLVE_FLUX */
};

struct HydroFinalOut {
    Vec3<MyDouble> HydroAccel;
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX) && defined(RT_RAD_PRESSURE_OUTPUT)
    Vec3<MyDouble> Rad_Accel;
#endif
    MyDouble       DtInternalEnergy;
    MyFloat        MaxSignalVel;
#ifdef OUTPUT_SHOCK_MACH_NUMBER
    MyFloat        ShockMachNumber;
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
    MyDouble       MaxKineticEnergyNgb;
#endif
#if defined(TURB_DIFF_METALS)
    MyFloat        Dyield[NUM_METAL_SPECIES];
#endif
#ifdef MAGNETIC
    Vec3<MyDouble> DtB;
    Vec3<MyFloat>  Face_Area;
    MyDouble       divB;
#ifdef DIVBCLEANING_DEDNER
    Vec3<MyDouble> DtB_PhiCorr;
    MyDouble       DtPhi;
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
    MyFloat        Dt_Rad_E_gamma[N_RT_FREQ_BINS];
#if defined(TRANSPORT_SUBCYCLE) && defined(RT_RAD_PRESSURE_FORCES)
    MyFloat        Dt_Rad_E_gamma_Work[N_RT_FREQ_BINS];
#endif
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    Vec3<MyFloat>  Dt_Rad_Flux[N_RT_FREQ_BINS];
#endif
#if defined(RT_INFRARED)
    MyFloat        Dt_Rad_E_gamma_T_weighted_IR;
#endif
#endif /* RT_SOLVER_EXPLICIT */
};

static_assert(std::is_trivially_copyable<HydroFinalIn>::value,  "HydroFinalIn must be trivially copyable");
static_assert(std::is_trivially_copyable<HydroFinalOut>::value, "HydroFinalOut must be trivially copyable");

struct HydroFinalDevPool {
    HydroFinalIn  *d_in  = nullptr;
    HydroFinalOut *d_out = nullptr;
    size_t cap_in  = 0;
    size_t cap_out = 0;
    int    in_use  = 0;
};

static HydroFinalDevPool g_hfinal_dev_pool;

static void hfinal_dev_pool_free_all_locked(void)
{
    if(g_hfinal_dev_pool.d_in)  { gizmo_gpu_free_device(g_hfinal_dev_pool.d_in);  g_hfinal_dev_pool.d_in  = nullptr; }
    if(g_hfinal_dev_pool.d_out) { gizmo_gpu_free_device(g_hfinal_dev_pool.d_out); g_hfinal_dev_pool.d_out = nullptr; }
    g_hfinal_dev_pool.cap_in  = 0;
    g_hfinal_dev_pool.cap_out = 0;
}

extern "C" int hydro_final_dev_pool_trim_if_idle(void)
{
    if(g_hfinal_dev_pool.in_use > 0) { return 0; }
    const int had_any = (g_hfinal_dev_pool.d_in != nullptr || g_hfinal_dev_pool.d_out != nullptr) ? 1 : 0;
    if(had_any) {
        Kokkos::fence("hfinal_dev_pool_trim");
        hfinal_dev_pool_free_all_locked();
    }
    return had_any;
}

extern "C" void hydro_final_dev_pool_release_all(void)
{
    g_hfinal_dev_pool.in_use = 0;
    hfinal_dev_pool_free_all_locked();
}

struct HydroFinalDevPoolLease {
    bool held = false;
    HydroFinalDevPoolLease() = default;
    ~HydroFinalDevPoolLease() {
        if(held) {
            g_hfinal_dev_pool.in_use--;
            held = false;
        }
    }
    HydroFinalDevPoolLease(const HydroFinalDevPoolLease &) = delete;
    HydroFinalDevPoolLease &operator=(const HydroFinalDevPoolLease &) = delete;
};

static bool hfinal_dev_pool_acquire(int n_act, bool in_place, size_t d_accums_est, HydroFinalDevPoolLease &lease)
{
    if(n_act <= 0) { return false; }
    if(in_place) {
        if(!gizmo_device_has_room(d_accums_est, 0.55)) { return false; }
        g_hfinal_dev_pool.in_use++;
        lease.held = true;
        return true;
    }
    const size_t need_in  = (size_t)n_act * sizeof(HydroFinalIn);
    const size_t need_out = (size_t)n_act * sizeof(HydroFinalOut);
    if(need_in + need_out > GIZMO_HFINAL_DEV_POOL_MAX_BYTES) { return false; }

    size_t grow_delta = 0;
    if(need_in  > g_hfinal_dev_pool.cap_in)  { grow_delta += need_in; }
    if(need_out > g_hfinal_dev_pool.cap_out) { grow_delta += need_out; }
    if(!gizmo_device_has_room(grow_delta + d_accums_est, 0.55)) { return false; }

    auto ensure_buf = [&](void **ptr, size_t *cap, size_t need, const char *tag) -> bool {
        if(need == 0 || (*ptr != nullptr && *cap >= need)) { return true; }
        if(*ptr != nullptr) {
            Kokkos::fence("hfinal_dev_pool_grow");
            gizmo_gpu_free_device(*ptr);
            *ptr = nullptr;
            *cap = 0;
        }
        void *p = gizmo_gpu_alloc_device(need, tag);
        if(p == nullptr) { return false; }
        *ptr = p;
        *cap = need;
        return true;
    };

    if(!ensure_buf((void **)&g_hfinal_dev_pool.d_in,  &g_hfinal_dev_pool.cap_in,  need_in,  "hfinal_dev_in")
    || !ensure_buf((void **)&g_hfinal_dev_pool.d_out, &g_hfinal_dev_pool.cap_out, need_out, "hfinal_dev_out")) {
        hfinal_dev_pool_free_all_locked();
        return false;
    }
    g_hfinal_dev_pool.in_use++;
    lease.held = true;
    return true;
}

template <typename T, typename PackFn>
static int hfinal_stream_h2d_gather(T *d_dst, const int *active_list, int n_act, PackFn &&pack_fn)
{
    if(n_act <= 0) { return 0; }
    void *pin_slots[2] = {nullptr, nullptr};
    size_t slot_bytes = 0;
    if(!gizmo_gpu_copy_staging_get_slots(&pin_slots[0], &pin_slots[1], &slot_bytes) || slot_bytes < sizeof(T)) {
        return -1;
    }
    const size_t tile_max_sz = slot_bytes / sizeof(T);
    const int tile_max = (tile_max_sz > (size_t)INT_MAX) ? INT_MAX : (int)tile_max_sz;
    Kokkos::DefaultExecutionSpace exec;
    GizmoGpuEvent ev[2];
    const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
    if(!have_ev) { ev[0].destroy(); ev[1].destroy(); }
    int ev_ok[2] = {0, 0};
    int in_flight[2] = {0, 0};
    int err = 0;
    int slot = 0;

    for(int off = 0; off < n_act && !err; off += tile_max) {
        const int cnt = (n_act - off < tile_max) ? (n_act - off) : tile_max;
        if(in_flight[slot]) {
            if(ev_ok[slot]) {
                if(ev[slot].synchronize() != 0) { err = 1; break; }
            } else {
                try { exec.fence("hfinal_h2d_wait"); } catch(const std::exception &) { err = 1; break; }
            }
            in_flight[slot] = 0;
            ev_ok[slot] = 0;
        }
        T *h_buf = (T *)pin_slots[slot];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
        for(int k = 0; k < cnt; k++) {
            pack_fn(active_list[off + k], h_buf[k]);
        }
        const size_t copy_bytes = (size_t)cnt * sizeof(T);
        try {
            Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                d_v((char *)(d_dst + off), copy_bytes);
            Kokkos::View<const char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                h_v((const char *)h_buf, copy_bytes);
            Kokkos::deep_copy(exec, d_v, h_v);
        } catch(const std::exception &) {
            err = 1;
            break;
        }
        ev_ok[slot] = (have_ev && ev[slot].record(exec) == 0) ? 1 : 0;
        if(!ev_ok[slot]) {
            try { exec.fence("hfinal_h2d_rec_fb"); } catch(const std::exception &) { err = 1; break; }
        }
        in_flight[slot] = 1;
        slot ^= 1;
    }
    if(have_ev) {
        for(int s = 0; s < 2; s++) {
            if(!err && in_flight[s] && ev_ok[s] && ev[s].synchronize() != 0) { err = 1; }
        }
        ev[0].destroy(); ev[1].destroy();
    } else if(!err && (in_flight[0] || in_flight[1])) {
        try { exec.fence("hfinal_h2d_done"); } catch(const std::exception &) { err = 1; }
    }
    if(err) {
        try { exec.fence("hfinal_h2d_err"); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "hfinal_stream_h2d_gather: recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(7711, "hfinal_stream_h2d_gather: H2D transfer failed", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 0;
}

template <typename T, typename UnpackFn>
static int hfinal_stream_d2h_scatter(const T *d_src, const int *active_list, int n_act, UnpackFn &&unpack_fn)
{
    if(n_act <= 0) { return 0; }
    void *pin_slots[2] = {nullptr, nullptr};
    size_t slot_bytes = 0;
    if(!gizmo_gpu_copy_staging_get_slots(&pin_slots[0], &pin_slots[1], &slot_bytes) || slot_bytes < sizeof(T)) {
        return -1;
    }
    const size_t tile_max_sz = slot_bytes / sizeof(T);
    const int tile_max = (tile_max_sz > (size_t)INT_MAX) ? INT_MAX : (int)tile_max_sz;
    Kokkos::DefaultExecutionSpace exec;
    GizmoGpuEvent ev[2];
    const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
    if(!have_ev) { ev[0].destroy(); ev[1].destroy(); }
    int ev_ok[2] = {0, 0};
    int in_flight[2] = {0, 0};
    int err = 0;

    auto launch_tile = [&](int off, int cnt, int slot) {
        const size_t copy_bytes = (size_t)cnt * sizeof(T);
        try {
            Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                h_v((char *)pin_slots[slot], copy_bytes);
            Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                d_v((const char *)(d_src + off), copy_bytes);
            Kokkos::deep_copy(exec, h_v, d_v);
        } catch(const std::exception &) {
            err = 1;
            return;
        }
        ev_ok[slot] = (have_ev && ev[slot].record(exec) == 0) ? 1 : 0;
        if(!ev_ok[slot]) {
            try { exec.fence("hfinal_d2h_rec_fb"); } catch(const std::exception &) { err = 1; return; }
        }
        in_flight[slot] = 1;
    };

    const int first_cnt = (n_act < tile_max) ? n_act : tile_max;
    launch_tile(0, first_cnt, 0);
    int slot = 0;
    for(int off = 0; off < n_act && !err; off += tile_max) {
        const int cnt = (n_act - off < tile_max) ? (n_act - off) : tile_max;
        const int next_off = off + cnt;
        const int next_slot = slot ^ 1;
        if(next_off < n_act) {
            const int next_cnt = (n_act - next_off < tile_max) ? (n_act - next_off) : tile_max;
            launch_tile(next_off, next_cnt, next_slot);
        }
        if(err) { break; }
        if(in_flight[slot]) {
            if(ev_ok[slot]) {
                if(ev[slot].synchronize() != 0) { err = 1; break; }
            } else {
                try { exec.fence("hfinal_d2h_wait"); } catch(const std::exception &) { err = 1; break; }
            }
            in_flight[slot] = 0;
            ev_ok[slot] = 0;
        }
        const T *h_buf = (const T *)pin_slots[slot];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
        for(int k = 0; k < cnt; k++) {
            unpack_fn(active_list[off + k], h_buf[k]);
        }
        slot = next_slot;
    }
    if(have_ev) {
        for(int s = 0; s < 2; s++) {
            if(!err && in_flight[s] && ev_ok[s] && ev[s].synchronize() != 0) { err = 1; }
        }
        ev[0].destroy(); ev[1].destroy();
    } else if(!err && (in_flight[0] || in_flight[1])) {
        try { exec.fence("hfinal_d2h_done"); } catch(const std::exception &) { err = 1; }
    }
    if(err) {
        try { exec.fence("hfinal_d2h_err"); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "hfinal_stream_d2h_scatter: recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(7711, "hfinal_stream_d2h_scatter: D2H transfer failed", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 0;
}

bool HydroForceSpec::device_writeback_enabled(const neighbor_loop_args& args, int num_active)
{
    const Aux *aux = nlr_aux<HydroForceSpec>(args);
    return (aux != nullptr && aux->use_gpu_writeback != 0
            && num_active > 0 && num_active == aux->gpu_num_active);
}

void HydroForceSpec::apply_active_writeback_device(const neighbor_loop_args& args,
                                                   const int *d_active_chunk,
                                                   int chunk_offset,
                                                   int chunk_count,
                                                   const AccumData *d_accums,
                                                   struct particle_data *P_canon,
                                                   struct gas_cell_data *CellP_canon)
{
    const Aux *aux = nlr_aux<HydroForceSpec>(args);
    if(aux == nullptr || chunk_count <= 0) { return; }
    const HydroFinalIn *d_in  = (const HydroFinalIn *)aux->d_hfinal_in;
    HydroFinalOut      *d_out = (HydroFinalOut *)aux->d_hfinal_out;
    const int in_place = aux->gpu_in_place;
    const double fac_mu = aux->fac_mu;

    GIZMO_GPU_ENSURE_ALL_FRESH();
    Kokkos::parallel_for("hydro_final_dev_wb", chunk_count, KOKKOS_LAMBDA(const int kk) {
        const int aa = chunk_offset + kk;
        const int i  = d_active_chunk[kk];
        const struct hydro_data_out &acc = d_accums[kk];

        const double mass_i  = in_place ? (double)P_canon[i].Mass : (double)d_in[aa].Mass;
        const double h_i     = in_place ? (double)P_canon[i].KernelRadius : (double)d_in[aa].KernelRadius;
        const double psize   = in_place ? P_canon[i].Get_Particle_Size() : d_in[aa].ParticleSize;
        const double dt      = in_place ? get_particle_timestep_in_physical(i, P_canon) : d_in[aa].dt_phys;
        const double cs_eff  = in_place ? CellP_canon[i].effective_soundspeed() : d_in[aa].cs_eff;
        const double rho_i   = in_place ? (double)CellP_canon[i].Density : (double)d_in[aa].Density;
        const double P_i     = in_place ? (double)CellP_canon[i].Pressure : (double)d_in[aa].Pressure;
        const double u_pred  = in_place ? (double)CellP_canon[i].InternalEnergyPred : (double)d_in[aa].InternalEnergyPred;
        const double gamma_i = in_place ? (double)CellP_canon[i].Gamma : (double)d_in[aa].Gamma;
        const Vec3<double> vel_pred = in_place ? Vec3<double>(CellP_canon[i].VelPred) : Vec3<double>(d_in[aa].VelPred);

        Vec3<double> HydroAccel = acc.Acc;
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX) && defined(RT_RAD_PRESSURE_OUTPUT)
        Vec3<double> RadAccel   = {};
#endif
        double DtInternalEnergy = acc.DtInternalEnergy;
        double MaxSignalVel     = DMAX((double)MIN_REAL_NUMBER, fmax((double)acc.MaxSignalVel, cs_eff));

#ifdef MAGNETIC
        const Vec3<double> BPred_i = in_place ? Vec3<double>(CellP_canon[i].BPred) : Vec3<double>(d_in[aa].BPred);
        Vec3<double> DtB       = acc.DtB;
        Vec3<double> Face_Area = acc.Face_Area;
        double divB            = acc.divB;
#ifdef DIVBCLEANING_DEDNER
        Vec3<double> DtB_PhiCorr = acc.DtB_PhiCorr;
        double DtPhi = 0.0;
#endif
#endif

#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
        MyFloat dt_rad_e[N_RT_FREQ_BINS];
        for(int k = 0; k < N_RT_FREQ_BINS; k++) { dt_rad_e[k] = acc.Dt_Rad_E_gamma[k]; }
#if defined(TRANSPORT_SUBCYCLE) && defined(RT_RAD_PRESSURE_FORCES)
        MyFloat dt_rad_work[N_RT_FREQ_BINS];
        for(int k = 0; k < N_RT_FREQ_BINS; k++) { dt_rad_work[k] = 0; }
#endif
#endif

        if(mass_i > 0) {
            const Vec3<double> vel_phys = vel_pred / All.cf_atime;
#ifdef MAGNETIC
            const Vec3<double> Bfield_i = BPred_i * (rho_i / mass_i);
            const Vec3<double> Bi       = Bfield_i * All.cf_a2inv;
            DtB              -= divB * vel_phys;
            HydroAccel       -= divB * Bi;
            DtInternalEnergy -= divB * dot(vel_phys, Bi);

            const double magnorm_closure = Get_DtB_FaceArea_Limiter_vals(
                dt, mass_i, rho_i, P_i, h_i, BPred_i, DtB, Face_Area);

#ifdef DIVBCLEANING_DEDNER
            {
                double tolerance_for_correction = 10.0;
                const double db_vsig_h_norm = 0.1;
                double DtB_PhiCorr_sq = 0.0, DtB_UnCorr = 0.0, PhiCorr_Norm = 1.0;
                for(int k = 0; k < 3; k++) {
                    DtB_UnCorr += DtB[k] * DtB[k];
                    const double db_vsig_h = db_vsig_h_norm * (BPred_i[k] * All.cf_atime) * (0.5 * MaxSignalVel) / (psize * All.cf_atime);
                    DtB_UnCorr += db_vsig_h * db_vsig_h;
                    DtB_PhiCorr_sq += DtB_PhiCorr[k] * DtB_PhiCorr[k];
                }
                DtB_UnCorr *= DtB_UnCorr;
                DtB_PhiCorr_sq *= DtB_PhiCorr_sq;
                tolerance_for_correction *= tolerance_for_correction;
                if((DtB_PhiCorr_sq > 0) && (!isnan(DtB_PhiCorr_sq)) && (DtB_UnCorr > 0) && (!isnan(DtB_UnCorr))
                   && (tolerance_for_correction > 0) && (!isnan(tolerance_for_correction))) {
                    if(DtB_PhiCorr_sq > tolerance_for_correction * DtB_UnCorr) {
                        PhiCorr_Norm *= tolerance_for_correction * DtB_UnCorr / DtB_PhiCorr_sq;
                    }
                    DtB += PhiCorr_Norm * DtB_PhiCorr;
                    DtInternalEnergy += PhiCorr_Norm * dot(DtB_PhiCorr, Bi);
                }
                DtPhi = 0.0;
                if((!isnan(divB)) && (h_i > 0) && (divB != 0) && (rho_i > 0)) {
                    const double tmp_ded = 0.5 * MaxSignalVel / (fac_mu * All.cf_atime);
                    double b2_max = Bfield_i.norm_sq();
                    b2_max = 100.0 * fabs(sqrt(b2_max) * All.cf_a2inv * mass_i / (rho_i * All.cf_a3inv) * 1.0 / (h_i * All.cf_atime));
                    if(fabs(divB) > b2_max) { divB *= b2_max / fabs(divB); }
                    DtPhi -= tmp_ded * tmp_ded * All.DivBcleanHyperbolicSigma * divB * rho_i * All.cf_a3inv;
                }
            }
#endif
#endif /* MAGNETIC */

            DtInternalEnergy -= dot(vel_phys, HydroAccel);
            HydroAccel       /= mass_i;
#ifdef MAGNETIC
            DtInternalEnergy -= dot(Bi, DtB);
            DtB              *= magnorm_closure;
#endif
            DtInternalEnergy /= mass_i;

            if(h_i >= 0.99 * All.MaxKernelRadius) {
                DtInternalEnergy = 0.0;
            }
            if(All.ComovingIntegrationOn) {
                DtInternalEnergy -= 3. * (gamma_i - 1.) * u_pred * All.cf_hubble_a;
            }

#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX)
            {
                Vec3<double> radacc = {};
                double dt_rt = dt;
#ifdef TRANSPORT_SUBCYCLE
                if(All.Transport_Subcycle_dt_fraction > 0) { dt_rt *= All.Transport_Subcycle_dt_fraction; }
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                const double tdt_sub = in_place ? (double)CellP_canon[i].Transport_Dt_Subcycle : d_in[aa].Transport_Dt_Subcycle;
                dt_rt = DMAX(dt_rt, DMIN(dt, tdt_sub));
#endif
#endif
                for(int kfreq = 0; kfreq < N_RT_FREQ_BINS; kfreq++) {
#ifdef HYDRO_MULTIFLUID_DM
                    const unsigned char ftype = in_place ? P_canon[i].FluidType : d_in[aa].FluidType;
                    if(ftype == FLUID_DM) { break; }
#endif
                    const double vol_inv = rho_i * All.cf_a3inv / mass_i;
                    const double rad_e_pred = in_place ? (double)CellP_canon[i].Rad_E_gamma_Pred[kfreq] : (double)d_in[aa].Rad_E_gamma_Pred[kfreq];
                    const Vec3<double> rad_f_pred = in_place ? Vec3<double>(CellP_canon[i].Rad_Flux_Pred[kfreq]) : Vec3<double>(d_in[aa].Rad_Flux_Pred[kfreq]);
                    const double rad_kappa  = in_place ? (double)CellP_canon[i].Rad_Kappa[kfreq] : (double)d_in[aa].Rad_Kappa[kfreq];
                    const SymmetricTensor2<MyFloat> &et_k = in_place ? CellP_canon[i].ET[kfreq] : d_in[aa].ET[kfreq];

                    double f_kappa_abs = 0.5;
                    double abs_rate_cached = 0.0;
                    int    have_abs_rate_cached = 0;
                    if(in_place) {
                        f_kappa_abs = rt_absorb_frac_albedo(i, kfreq, P_canon, CellP_canon);
                    } else {
#ifdef RT_CHEM_PHOTOION
                        if(kfreq == RT_FREQ_BIN_H0) { f_kappa_abs = 1. - 1.e-6; }
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
                        if(kfreq == RT_FREQ_BIN_He0 || kfreq == RT_FREQ_BIN_He1 || kfreq == RT_FREQ_BIN_He2) { f_kappa_abs = 1. - 1.e-6; }
#endif
#endif
#ifdef RT_HARD_XRAY
                        if(kfreq == RT_FREQ_BIN_HARD_XRAY) { f_kappa_abs = 1. - 0.5 * DMIN(1., 0.35 * UNIT_SURFDEN_IN_CGS / rad_kappa); }
#endif
#ifdef RT_SOFT_XRAY
                        if(kfreq == RT_FREQ_BIN_SOFT_XRAY) { f_kappa_abs = 1. - 0.5 * DMIN(1., 0.35 * UNIT_SURFDEN_IN_CGS / rad_kappa); }
#endif
#ifdef RT_INFRARED
                        if(kfreq == RT_FREQ_BIN_INFRARED) {
                            const HydroFinalIn &in = d_in[aa];
                            double T_dust_em = in.Dust_Temperature;
                            double Trad      = in.Radiation_Temperature;
                            const double T_min = get_min_allowed_dustIRrad_temperature();
                            if(isnan(T_dust_em)) { T_dust_em = 1.e4; }
                            if(T_dust_em <= T_min) { T_dust_em = T_min; }
                            if(Trad <= T_min)      { Trad = T_min; }
                            const double fdust = rt_ir_fdust_vs_solar_pure(T_dust_em);
                            struct rt_ir_gas_cell_state st;
                            st.Zfac = in.Zfac;
                            st.zmetals = in.zmetals;
                            st.x_elec = in.x_elec;
                            st.f_neutral_approx = DMAX(0., 1. - in.x_elec);
                            st.Tgas = 1. + in.Tgas_pred;
                            st.sqrt_Tgas = sqrt(st.Tgas);
                            st.rho_cgs = rho_i * All.cf_a3inv * UNIT_DENSITY_IN_CGS;
                            st.k_electron_T_denom = 1. + 2.7e11 * st.rho_cgs / (st.Tgas * st.Tgas);
                            st.k_mol_scale = in.k_mol_scale;
#ifdef COOLING
                            const double x_Hp = in.ir_x_Hp, x_H0 = in.ir_x_H0;
                            const double tgas_13k = st.Tgas * (1.0 / 1.3e4), tgas_13k2 = tgas_13k * tgas_13k;
                            st.x_Hminus = 4.e-10 * st.Tgas * st.x_elec * x_H0 / ((1. + x_Hp * 300. + st.x_elec * 1000. * tgas_13k2 / (1. + tgas_13k2) + 4.e-17) * (1. + st.Tgas * (1.0 / 3.e4)));
                            const double phi_hm = DMIN(st.Tgas * (1.0 / 5040.), 2.), sqrt_phi_hm = sqrt(phi_hm);
                            st.hminus_ff_poly = 0.6 - 2.5 * sqrt_phi_hm + 2.5 * phi_hm + 2.7 * phi_hm * sqrt_phi_hm;
#else
                            st.hminus_prefac = 1.1e-25 * sqrt((st.zmetals + 1.e-5) * st.rho_cgs) * pow(st.Tgas, 7.7);
#endif
                            struct rt_ir_trad_gas_cache tc;
                            tc.Trad_eval = -1.0;
                            tc.have_k_electron = 0;
                            tc.k_electron = 0.0;
                            double kd_tot = 0, kd_abs = 0, kg_tot = 0, kg_abs = 0;
                            rt_kappa_adaptive_IR_from_cache(T_dust_em, Trad, fdust, 1, 1, st, &tc,
                                                            &kd_tot, &kd_abs, &kg_tot, &kg_abs);
                            const double k_tot = kd_tot + kg_tot;
                            const double k_abs = kd_abs + kg_abs;
                            f_kappa_abs = k_abs / (MIN_REAL_NUMBER + k_tot);
                            abs_rate_cached = C_LIGHT_CODE_REDUCED * f_kappa_abs * (k_tot * rho_i * All.cf_a3inv);
                            have_abs_rate_cached = 1;
                        }
#endif
                    }

                    const double erad_i = rad_e_pred * vol_inv;
                    const Vec3<double> flux_i = rad_f_pred * vol_inv;
                    const Vec3<double> vel_i  = vel_pred * (RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS / All.cf_atime);
                    double flux_mag = flux_i.norm_sq();
                    const Vec3<double> vdot_h = (RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS * C_LIGHT_CODE / C_LIGHT_CODE_REDUCED) * erad_i * (vel_i + et_k.matvec(vel_i));
                    const double flux_thin = erad_i * C_LIGHT_CODE_REDUCED;
                    if(flux_mag > 0) { flux_mag = sqrt(flux_mag); } else { flux_mag = 1.e-20 * flux_thin; }
                    double flux_corr = 0.0;
                    if(flux_mag > 0) {
                        flux_corr = DMIN(1., flux_thin / flux_mag);
#if defined(RT_ENABLE_R15_GRADIENTFIX)
                        flux_corr = flux_thin / flux_mag;
#endif
                    }
                    const double L_particle = psize * All.cf_atime;
                    const double Sigma_particle = mass_i / (M_PI * L_particle * L_particle);
                    const double abs_per_kappa_dt = C_LIGHT_CODE_REDUCED * (rho_i * All.cf_a3inv) * dt_rt;
                    const int checker_int = 1;
                    double slabfac_rp = 1.0;
                    if(check_if_absorbed_photons_can_be_reemitted_into_same_band(kfreq) <= checker_int) {
                        slabfac_rp = slab_averaging_function(f_kappa_abs * rad_kappa * Sigma_particle)
                                   * slab_averaging_function(f_kappa_abs * rad_kappa * abs_per_kappa_dt);
                    }
                    Vec3<double> radacc_thisband = (slabfac_rp * (rad_kappa / C_LIGHT_CODE_REDUCED)) * (flux_corr * flux_i - vdot_h);
                    double rmag = radacc_thisband.norm_sq();
                    if(check_if_absorbed_photons_can_be_reemitted_into_same_band(kfreq) <= checker_int
                       && f_kappa_abs > MIN_REAL_NUMBER && rmag > MIN_REAL_NUMBER && dt_rt > 0 && mass_i > 0) {
                        rmag = sqrt(rmag);
                        const double r_from_abs = f_kappa_abs * rmag;
                        const double abs_rate = in_place
                            ? rt_absorption_rate(i, kfreq, P_canon, CellP_canon)
                            : (have_abs_rate_cached ? abs_rate_cached : (C_LIGHT_CODE_REDUCED * f_kappa_abs * (rad_kappa * rho_i * All.cf_a3inv)));
                        const double abs_dt = abs_rate * dt_rt;
                        double dE_abs = erad_i * (1. - exp(-abs_dt));
                        if(abs_dt < 0.01) { dE_abs = erad_i * abs_dt; }
                        const double rmag_max_abs = dE_abs / (vol_inv * mass_i * C_LIGHT_CODE_REDUCED * dt_rt);
                        if(rmag_max_abs < r_from_abs) {
                            const double cfac = 1. + (rmag_max_abs - r_from_abs) / rmag;
                            if(cfac > 0 && cfac < 1) { radacc_thisband *= cfac; }
                        }
                    }
                    radacc += radacc_thisband;
                    const double work_band = dot(radacc_thisband, vel_i) * mass_i;
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES
                    f_kappa_abs = 0.0;
#endif
                    dt_rad_e[kfreq] += (2. * f_kappa_abs - 1.) * work_band;
#ifdef TRANSPORT_SUBCYCLE
                    dt_rad_work[kfreq] += (2. * f_kappa_abs - 1.) * work_band;
#endif
                    const double du_radwork = (C_LIGHT_CODE / C_LIGHT_CODE_REDUCED) * 2. * f_kappa_abs * work_band / mass_i;
                    DtInternalEnergy -= du_radwork;
                }
#ifdef RT_RAD_PRESSURE_OUTPUT
                RadAccel = radacc;
#else
                HydroAccel += radacc;
#endif
            }
#endif /* RT_RAD_PRESSURE_FORCES && RT_EVOLVE_FLUX */
        }

        if(in_place) {
            CellP_canon[i].HydroAccel       = HydroAccel;
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX) && defined(RT_RAD_PRESSURE_OUTPUT)
            CellP_canon[i].Rad_Accel        = RadAccel;
#endif
            CellP_canon[i].DtInternalEnergy = DtInternalEnergy;
            CellP_canon[i].MaxSignalVel     = (MyFloat)MaxSignalVel;
#ifdef OUTPUT_SHOCK_MACH_NUMBER
            if(CellP_canon[i].ShockMachNumber < acc.MaxShockMachNumber) { CellP_canon[i].ShockMachNumber = acc.MaxShockMachNumber; }
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
            if(CellP_canon[i].MaxKineticEnergyNgb < acc.MaxKineticEnergyNgb) { CellP_canon[i].MaxKineticEnergyNgb = acc.MaxKineticEnergyNgb; }
#endif
#if defined(TURB_DIFF_METALS)
            for(int k = 0; k < NUM_METAL_SPECIES; k++) {
                CellP_canon[i].Dyield[k] = acc.Dyield[k];
                if(mass_i > 0) {
                    P_canon[i].Metallicity[k] = DMAX(P_canon[i].Metallicity[k] + acc.Dyield[k] / mass_i, 0.01 * P_canon[i].Metallicity[k]);
                }
            }
#endif
#ifdef MAGNETIC
            CellP_canon[i].DtB       = DtB;
            CellP_canon[i].Face_Area = Face_Area;
            CellP_canon[i].divB      = divB;
#ifdef DIVBCLEANING_DEDNER
            CellP_canon[i].DtB_PhiCorr = DtB_PhiCorr;
            CellP_canon[i].DtPhi       = DtPhi;
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                CellP_canon[i].Dt_Rad_E_gamma[k] = dt_rad_e[k];
#if defined(TRANSPORT_SUBCYCLE) && defined(RT_RAD_PRESSURE_FORCES)
                CellP_canon[i].Dt_Rad_E_gamma_Work[k] = dt_rad_work[k];
#endif
            }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            for(int k = 0; k < N_RT_FREQ_BINS; k++) { CellP_canon[i].Dt_Rad_Flux[k] = acc.Dt_Rad_Flux[k]; }
#endif
#if defined(RT_INFRARED)
            CellP_canon[i].Dt_Rad_E_gamma_T_weighted_IR = acc.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#endif
        } else {
            HydroFinalOut &o = d_out[aa];
            o.HydroAccel       = HydroAccel;
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX) && defined(RT_RAD_PRESSURE_OUTPUT)
            o.Rad_Accel        = RadAccel;
#endif
            o.DtInternalEnergy = DtInternalEnergy;
            o.MaxSignalVel     = (MyFloat)MaxSignalVel;
#ifdef OUTPUT_SHOCK_MACH_NUMBER
            o.ShockMachNumber = (acc.MaxShockMachNumber > 0) ? acc.MaxShockMachNumber : (MyFloat)0;
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
            o.MaxKineticEnergyNgb = DMAX((MyDouble)MIN_REAL_NUMBER, acc.MaxKineticEnergyNgb);
#endif
#if defined(TURB_DIFF_METALS)
            for(int k = 0; k < NUM_METAL_SPECIES; k++) { o.Dyield[k] = acc.Dyield[k]; }
#endif
#ifdef MAGNETIC
            o.DtB       = DtB;
            o.Face_Area = Face_Area;
            o.divB      = divB;
#ifdef DIVBCLEANING_DEDNER
            o.DtB_PhiCorr = DtB_PhiCorr;
            o.DtPhi       = DtPhi;
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                o.Dt_Rad_E_gamma[k] = dt_rad_e[k];
#if defined(TRANSPORT_SUBCYCLE) && defined(RT_RAD_PRESSURE_FORCES)
                o.Dt_Rad_E_gamma_Work[k] = dt_rad_work[k];
#endif
            }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            for(int k = 0; k < N_RT_FREQ_BINS; k++) { o.Dt_Rad_Flux[k] = acc.Dt_Rad_Flux[k]; }
#endif
#if defined(RT_INFRARED)
            o.Dt_Rad_E_gamma_T_weighted_IR = acc.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#endif
        }
        (void)P_canon; (void)CellP_canon; (void)d_in; (void)d_out; (void)fac_mu; (void)psize; (void)dt; (void)P_i; (void)u_pred; (void)gamma_i;
    });
}

#else /* !GIZMO_HYDRO_FINAL_GPU_FUSED */

extern "C" int  hydro_final_dev_pool_trim_if_idle(void) { return 0; }
extern "C" void hydro_final_dev_pool_release_all(void) {}

#endif /* GIZMO_HYDRO_FINAL_GPU_FUSED */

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
#if !defined(MHD_MODIFIED_GRADIENT) && !defined(TURB_DIFF_DYNAMIC) \
    && !defined(HYDRO_SPH) && !defined(COSMIC_RAY_FLUID) \
    && !defined(SOLID_OWN_VELOCITY_GRADIENT) && !defined(EOS_ELASTIC) \
    && !defined(KERNEL_CRK_FACES) \
    && !(defined(RADTRANSFER) && defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)) \
    && !(defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION == 6)) \
    && !(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4)
#define HYDRO_CORRIDOR_COMPACT_PRE_HYDRO_REFRESH
struct pre_hydro_force_ghost_payload {
    decltype(CellP[0].Gradients) Gradients;
    MyFloat MaxSignalVel;
    int     wakeup;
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
#ifdef TURB_DIFFUSION
    MyFloat TD_DiffCoeff;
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

static void pre_hydro_force_ghost_pack(int index, char *dst)
{
    struct pre_hydro_force_ghost_payload p;
    if(P[index].Type != 0 || index >= N_gas) {
        memset(&p, 0, sizeof(p));
    } else {
        p.Gradients    = CellP[index].Gradients;
        p.MaxSignalVel = CellP[index].MaxSignalVel;
        p.wakeup       = P[index].wakeup;
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
        p.CBE_MaxSignalVel = CellP[index].CBE_MaxSignalVel;
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
        memcpy(p.Gradients_CBE_basis_moments, CellP[index].Gradients_CBE_basis_moments,
               sizeof(p.Gradients_CBE_basis_moments));
        memcpy(p.Gradients_CBE_prev_rho, CellP[index].Gradients_CBE_prev_rho,
               sizeof(p.Gradients_CBE_prev_rho));
#endif
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
        p.FlagForConstrainedGradients = CellP[index].FlagForConstrainedGradients;
        p.Face_Area = CellP[index].Face_Area;
#endif
#ifdef TURB_DIFFUSION
        p.TD_DiffCoeff = CellP[index].TD_DiffCoeff;
#endif
#if defined(CONDUCTION) || defined(TURB_DIFF_ENERGY)
        p.Kappa_Conduction = CellP[index].Kappa_Conduction;
#endif
#if defined(VISCOSITY) || defined(TURB_DIFF_VELOCITY)
        p.Eta_ShearViscosity = CellP[index].Eta_ShearViscosity;
        p.Zeta_BulkViscosity = CellP[index].Zeta_BulkViscosity;
#endif
#ifdef MHD_NON_IDEAL
        p.Eta_MHD_OhmicResistivity_Coeff   = CellP[index].Eta_MHD_OhmicResistivity_Coeff;
        p.Eta_MHD_HallEffect_Coeff         = CellP[index].Eta_MHD_HallEffect_Coeff;
        p.Eta_MHD_AmbiPolarDiffusion_Coeff = CellP[index].Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
        p.NonIdealMHDFluxPred = CellP[index].NonIdealMHDFluxPred;
#endif
#ifdef RADTRANSFER
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) { p.Rad_Kappa[kf] = CellP[index].Rad_Kappa[kf]; }
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
        memcpy(p.CBE_Rad_moments_pred,CellP[index].CBE_Rad_moments_pred,sizeof(p.CBE_Rad_moments_pred));
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
        memcpy(p.CBE_Rad_gradients,CellP[index].CBE_Rad_gradients,sizeof(p.CBE_Rad_gradients));
#endif
#ifdef RT_INFRARED
        memcpy(p.CBE_Rad_IR_S_pred,CellP[index].CBE_Rad_IR_S_pred,sizeof(p.CBE_Rad_IR_S_pred));
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
        memcpy(p.CBE_Rad_IR_S_gradients,CellP[index].CBE_Rad_IR_S_gradients,sizeof(p.CBE_Rad_IR_S_gradients));
#endif
#endif
#endif
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) { p.Rad_Flux_Limiter[kf] = CellP[index].Rad_Flux_Limiter[kf]; }
#endif
#ifdef RT_INFRARED
        p.Radiation_Temperature = CellP[index].Radiation_Temperature;
        p.Dust_Temperature      = CellP[index].Dust_Temperature;
#endif
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
        p.Rad_Flux_UV  = CellP[index].Rad_Flux_UV;
        p.Rad_Flux_EUV = CellP[index].Rad_Flux_EUV;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        p.GradRho = P[index].GradRho;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
        p.AGS_zeta = P[index].AGS_zeta;
#endif
#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
        p.Vorticity = CellP[index].Vorticity;
#endif
#ifdef SPH_TP12_ARTIFICIAL_RESISTIVITY
        p.Balpha = CellP[index].Balpha;
#endif
#if (SINGLE_STAR_SINK_FORMATION & 4)
        p.Density_Relative_Maximum_in_Kernel = CellP[index].Density_Relative_Maximum_in_Kernel;
#endif
    }
    memcpy(dst, &p, sizeof(p));
}

static void pre_hydro_force_ghost_unpack(int index, const char *src)
{
    if(P[index].Type != 0) { return; }
    struct pre_hydro_force_ghost_payload p;
    memcpy(&p, src, sizeof(p));
    CellP[index].Gradients    = p.Gradients;
    CellP[index].MaxSignalVel = p.MaxSignalVel;
    P[index].wakeup           = p.wakeup;
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
    CellP[index].CBE_MaxSignalVel = p.CBE_MaxSignalVel;
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    memcpy(CellP[index].Gradients_CBE_basis_moments, p.Gradients_CBE_basis_moments,
           sizeof(p.Gradients_CBE_basis_moments));
    memcpy(CellP[index].Gradients_CBE_prev_rho, p.Gradients_CBE_prev_rho,
           sizeof(p.Gradients_CBE_prev_rho));
#endif
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    CellP[index].FlagForConstrainedGradients = p.FlagForConstrainedGradients;
    CellP[index].Face_Area = p.Face_Area;
#endif
#ifdef TURB_DIFFUSION
    CellP[index].TD_DiffCoeff = p.TD_DiffCoeff;
#endif
#if defined(CONDUCTION) || defined(TURB_DIFF_ENERGY)
    CellP[index].Kappa_Conduction = p.Kappa_Conduction;
#endif
#if defined(VISCOSITY) || defined(TURB_DIFF_VELOCITY)
    CellP[index].Eta_ShearViscosity = p.Eta_ShearViscosity;
    CellP[index].Zeta_BulkViscosity = p.Zeta_BulkViscosity;
#endif
#ifdef MHD_NON_IDEAL
    CellP[index].Eta_MHD_OhmicResistivity_Coeff   = p.Eta_MHD_OhmicResistivity_Coeff;
    CellP[index].Eta_MHD_HallEffect_Coeff         = p.Eta_MHD_HallEffect_Coeff;
    CellP[index].Eta_MHD_AmbiPolarDiffusion_Coeff = p.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    CellP[index].NonIdealMHDFluxPred = p.NonIdealMHDFluxPred;
#endif
#ifdef RADTRANSFER
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) { CellP[index].Rad_Kappa[kf] = p.Rad_Kappa[kf]; }
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    memcpy(CellP[index].CBE_Rad_moments_pred,p.CBE_Rad_moments_pred,sizeof(p.CBE_Rad_moments_pred));
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    memcpy(CellP[index].CBE_Rad_gradients,p.CBE_Rad_gradients,sizeof(p.CBE_Rad_gradients));
#endif
#ifdef RT_INFRARED
    memcpy(CellP[index].CBE_Rad_IR_S_pred,p.CBE_Rad_IR_S_pred,sizeof(p.CBE_Rad_IR_S_pred));
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    memcpy(CellP[index].CBE_Rad_IR_S_gradients,p.CBE_Rad_IR_S_gradients,sizeof(p.CBE_Rad_IR_S_gradients));
#endif
#endif
#endif
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) { CellP[index].Rad_Flux_Limiter[kf] = p.Rad_Flux_Limiter[kf]; }
#endif
#ifdef RT_INFRARED
    CellP[index].Radiation_Temperature = p.Radiation_Temperature;
    CellP[index].Dust_Temperature      = p.Dust_Temperature;
#endif
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    CellP[index].Rad_Flux_UV  = p.Rad_Flux_UV;
    CellP[index].Rad_Flux_EUV = p.Rad_Flux_EUV;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    P[index].GradRho = p.GradRho;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    P[index].AGS_zeta = p.AGS_zeta;
#endif
#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
    CellP[index].Vorticity = p.Vorticity;
#endif
#ifdef SPH_TP12_ARTIFICIAL_RESISTIVITY
    CellP[index].Balpha = p.Balpha;
#endif
#if (SINGLE_STAR_SINK_FORMATION & 4)
    CellP[index].Density_Relative_Maximum_in_Kernel = p.Density_Relative_Maximum_in_Kernel;
#endif
}
#endif /* compact pre_hydro_force guard */

void hydro_force(void)
{
    cpu_charge(CPU_MISC, measure_time());
    double t00_truestart = my_second();
    double t_preloop_start = my_second();
    hydro_force_initial_operations_preloop();
    double t_preloop = timediff(t_preloop_start, my_second());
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
            pre_hydro_force_ghost_unpack
        };
        gizmo_hydro_corridor_refresh_ghost_values_compact_active_gas("pre_hydro_force", &pre_hydro_rec);
    }
#else
    gizmo_hydro_corridor_refresh_ghost_values("pre_hydro_force");
#endif
    const nlr_external_csr        *corridor_csr  = gizmo_hydro_corridor_external_csr();
    const GizmoHydroCorridorMode   corridor_mode = gizmo_hydro_corridor_get_mode();

    const bool nothing_to_do =
        (corridor_csr == nullptr) && (!gizmo_sym_any_active_global);

    bool ran_gpu_hydro_final = false;
#if GIZMO_HYDRO_FINAL_GPU_FUSED
    HydroFinalDevPoolLease hfinal_lease;
    HydroForceAux hfinal_aux = {};
    const bool hfinal_in_place = (gizmo_particle_storage_device_reads_in_place() != 0);
    if(!nothing_to_do && corridor_csr != nullptr
       && corridor_csr->num_active >= GIZMO_HFINAL_GPU_MIN_ACTIVE
       && !gizmo_gpu_default_space_is_host()
       && !gizmo_hydro_corridor_mg_step()) {
        const int n_act = corridor_csr->num_active;
        bool staging_ok = hfinal_in_place;
        if(!hfinal_in_place) {
            void *s0 = nullptr, *s1 = nullptr;
            size_t sb = 0;
            staging_ok = (gizmo_gpu_copy_staging_get_slots(&s0, &s1, &sb) != 0
                          && sb >= sizeof(HydroFinalIn) && sb >= sizeof(HydroFinalOut));
        }
        const size_t d_accums_est = (size_t)n_act * sizeof(struct hydro_data_out);
        if(staging_ok && hfinal_dev_pool_acquire(n_act, hfinal_in_place, d_accums_est, hfinal_lease)) {
            int h2d_rc = 0;
            if(!hfinal_in_place) {
                auto pack_hf_in = [](int i, HydroFinalIn &in) {
                    in.Mass               = P[i].Mass;
                    in.KernelRadius       = P[i].KernelRadius;
                    in.ParticleSize       = P[i].Get_Particle_Size();
                    in.dt_phys            = get_particle_timestep_in_physical(i, P);
                    in.cs_eff             = CellP[i].effective_soundspeed();
                    in.Density            = CellP[i].Density;
                    in.Pressure           = CellP[i].Pressure;
                    in.InternalEnergyPred = CellP[i].InternalEnergyPred;
                    in.Gamma              = CellP[i].Gamma;
                    in.VelPred            = CellP[i].VelPred;
#ifdef HYDRO_MULTIFLUID
                    in.FluidType          = P[i].FluidType;
#endif
#ifdef MAGNETIC
                    in.BPred              = CellP[i].BPred;
#endif
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX)
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                    in.Transport_Dt_Subcycle = (double)CellP[i].Transport_Dt_Subcycle;
#endif
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                        in.Rad_E_gamma_Pred[k] = CellP[i].Rad_E_gamma_Pred[k];
                        in.Rad_Flux_Pred[k]    = CellP[i].Rad_Flux_Pred[k];
                        in.Rad_Kappa[k]        = CellP[i].Rad_Kappa[k];
                        in.ET[k]               = CellP[i].ET[k];
                    }
#ifdef RT_INFRARED
                    in.Dust_Temperature      = CellP[i].Dust_Temperature;
                    in.Radiation_Temperature = CellP[i].Radiation_Temperature;
                    in.Zfac = 1.0;
                    in.zmetals = 0.014;
#ifdef METALS
                    in.Zfac    = P[i].Metallicity[0] / All.SolarAbundances[0];
                    in.zmetals = P[i].Metallicity[0];
#endif
                    in.x_elec = 1.0;
#if defined(COOLING) && !defined(CHIMES)
                    in.x_elec = CellP[i].Ne;
#endif
                    in.Tgas_pred = CellP[i].gas_temperature_at_u(CellP[i].InternalEnergyPred);
                    in.k_mol_scale = 0.1;
#ifdef COOL_MOLECFRAC_NONEQM
                    in.k_mol_scale = CellP[i].MolecularMassFraction;
#endif
#ifdef COOLING
#ifdef RT_CHEM_PHOTOION
                    in.ir_x_H0 = CellP[i].HI;
                    in.ir_x_Hp = CellP[i].HII;
#else
                    {
                        double u_in = CellP[i].InternalEnergy, rho_in = CellP[i].Density * All.cf_a3inv;
                        double mu = 1, ne = 1, nHI = 0, nHII = 0;
                        (void) ThermalProperties(u_in, rho_in, i, &mu, &ne, &nHI, &nHII, P, CellP);
                        in.ir_x_H0 = nHI;
                        in.ir_x_Hp = nHII;
                    }
#endif
#endif
#endif /* RT_INFRARED */
#endif /* RT_RAD_PRESSURE_FORCES && RT_EVOLVE_FLUX */
                };
                h2d_rc = hfinal_stream_h2d_gather(g_hfinal_dev_pool.d_in, corridor_csr->active_indices, n_act, pack_hf_in);
            }
            if(h2d_rc == 0) {
                hfinal_aux.d_hfinal_in       = hfinal_in_place ? nullptr : (void *)g_hfinal_dev_pool.d_in;
                hfinal_aux.d_hfinal_out      = hfinal_in_place ? nullptr : (void *)g_hfinal_dev_pool.d_out;
                hfinal_aux.fac_mu            = 1.0 / All.cf_atime;
                hfinal_aux.use_gpu_writeback = 1;
                hfinal_aux.gpu_in_place      = hfinal_in_place ? 1 : 0;
                hfinal_aux.gpu_num_active    = n_act;
                ran_gpu_hydro_final          = true;
            }
        }
    }
#endif

    if(!nothing_to_do) {
        neighbor_loop_args args = nlr_default_args();
#if GIZMO_HYDRO_FINAL_GPU_FUSED
        if(ran_gpu_hydro_final) { args.aux = &hfinal_aux; }
#endif
        if(corridor_csr != nullptr) {
            args.active_list       = corridor_csr->active_indices;
            args.num_active        = corridor_csr->num_active;
            args.external_csr      = corridor_csr;
            args.dispatch_override = NlrForceMode::A;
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
            }
        }
        run_neighbor_loop<HydroForceSpec>(args);
    }

#if GIZMO_HYDRO_FINAL_GPU_FUSED
    if(ran_gpu_hydro_final && !hfinal_in_place && gizmo_controlled_stop_local_reason() == NULL) {
        auto unpack_hf_out = [](int i, const HydroFinalOut &o) {
            CellP[i].HydroAccel       = o.HydroAccel;
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX) && defined(RT_RAD_PRESSURE_OUTPUT)
            CellP[i].Rad_Accel        = o.Rad_Accel;
#endif
            CellP[i].DtInternalEnergy = o.DtInternalEnergy;
            CellP[i].MaxSignalVel     = o.MaxSignalVel;
#ifdef OUTPUT_SHOCK_MACH_NUMBER
            CellP[i].ShockMachNumber  = o.ShockMachNumber;
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
            CellP[i].MaxKineticEnergyNgb = o.MaxKineticEnergyNgb;
#endif
#if defined(TURB_DIFF_METALS)
            const double mass_i = (double)P[i].Mass;
            for(int k = 0; k < NUM_METAL_SPECIES; k++) {
                CellP[i].Dyield[k] = o.Dyield[k];
                if(mass_i > 0) {
                    P[i].Metallicity[k] = DMAX(P[i].Metallicity[k] + o.Dyield[k] / mass_i, 0.01 * P[i].Metallicity[k]);
                }
            }
#endif
#ifdef MAGNETIC
            CellP[i].DtB       = o.DtB;
            CellP[i].Face_Area = o.Face_Area;
            CellP[i].divB      = o.divB;
#ifdef DIVBCLEANING_DEDNER
            CellP[i].DtB_PhiCorr = o.DtB_PhiCorr;
            CellP[i].DtPhi       = o.DtPhi;
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                CellP[i].Dt_Rad_E_gamma[k] = o.Dt_Rad_E_gamma[k];
#if defined(TRANSPORT_SUBCYCLE) && defined(RT_RAD_PRESSURE_FORCES)
                CellP[i].Dt_Rad_E_gamma_Work[k] = o.Dt_Rad_E_gamma_Work[k];
#endif
            }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            for(int k = 0; k < N_RT_FREQ_BINS; k++) { CellP[i].Dt_Rad_Flux[k] = o.Dt_Rad_Flux[k]; }
#endif
#if defined(RT_INFRARED)
            CellP[i].Dt_Rad_E_gamma_T_weighted_IR = o.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#endif
        };
        (void) hfinal_stream_d2h_scatter(g_hfinal_dev_pool.d_out, corridor_csr->active_indices, corridor_csr->num_active, unpack_hf_out);
        gpu_particles_arena_invalidate();
    }
#endif

    /* Model 2 requests authoritative shock endpoints to estimate crossing
     * balances. The closing kick and cooling pay them from applied heat. */
    cr_shock_surface_reconstruction();

    double t_postloop_start = my_second();
    if(!ran_gpu_hydro_final) {
        hydro_final_operations_and_cleanup();
    } else {
#ifdef TURB_DRIVING
        add_turb_accel();
#endif
    }
    double t_postloop = timediff(t_postloop_start, my_second());
    (void)t_postloop;

    gizmo_hydro_cleanup_symlist_and_ghosts();

    double t1 = my_second(); cpu_chain_sync(t1);
    (void)t1; (void)t00_truestart;
}
