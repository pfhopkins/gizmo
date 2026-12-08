/* density_gpu.cc — GPU-accelerated hydro evaluator via Kokkos.
 *
 * GPU translation unit (Kokkos/nvcc_wrapper). Provides hydro_evaluate_gpu()
 * — Riemann/flux loop.
 *
 * The legacy density_evaluate_gpu / density_gpu_session_* path was retired
 * when density() migrated to the runner template (hydro/density_loop.cc).
 * The legacy gradient_evaluate_gpu walker was retired when gradients moved
 * to the runner Spec contract (GradientsSpec) — gradients now live in
 * hydro/gradients_loop.{h,cc}.
 *
 * Architecture follows the cooling.cc pattern:
 *   - declarations/gpu_all_mirror.h provides static __managed__ AllDeviceMirror
 *     per TU with device-pass `#define All AllDeviceMirror` redirect
 *   - Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE> for device-accessible data
 *   - CPU gather → GPU kernel → CPU scatter
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

/* Standard and Kokkos headers before global_data_all_struct.h
 * (its macros may conflict with stdlib names). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <type_traits>
#include <Kokkos_Core.hpp>

/* GPU All mirror: per-TU managed pointer to shared UVM allocation. */
#include "../declarations/gpu_all_mirror.h"

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../mesh/kernel.h"
#include "../declarations/multifluid_helpers.h"
#include "../mesh/neighbor_list.h"
#include "../mesh/sfc_tiles.h"
#include "../mesh/sfc_tiles_functions.h"
#include "../system/gpu_particles_arena.h"
#include "gradient_functions.h"
#include "hydro_structs.h"
#include "../declarations/gpu_numeric_macros.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"
#ifndef HYDRO_SPH
#include "reimann.h"
#endif
/* Define xchange macro names so hydro_functions.h can reference the structs */
#define INPUT_STRUCT_NAME hydro_data_in
#define OUTPUT_STRUCT_NAME hydro_data_out
#include "hydro_functions.h"
#undef INPUT_STRUCT_NAME
#undef OUTPUT_STRUCT_NAME


/* TILE_PERIODIC_X/Y/Z defined in sfc_tiles.h (included via gpu_neighbor_list.h) */

/* Per-TU init function: sets this TU's All_ptr to the shared UVM allocation */


/* ================================================================
   GPU neighbor list construction
   ================================================================
   Strategy:
   - Build tiles + BVH on CPU (recursive, serial — fine for ~100s of tiles)
   - Copy tiles, BVH, pool, active_indices to SharedSpace
   - Pass 1: Kokkos::parallel_for counting neighbors per particle
   - Exclusive prefix scan → CSR offsets
   - Pass 2: Kokkos::parallel_for filling neighbor indices
   ================================================================ */

/* Structs and build/free functions are in mesh/gpu_neighbor_list.h/.cc,
   shared with the symmetric neighbor list build in accel.cc. */
#include "../mesh/gpu_neighbor_list.h"

/* Density's spatial index is now the module-shared g_step_sidx
 * (mesh/gpu_neighbor_list.cc). */

/* gradient_evaluate_gpu retired in hydro corridor commit 7 (GradientsSpec) +
 * cleanup commit 7b. Gradients now run via the runner Spec contract — see
 * hydro/gradients_loop.{h,cc}. */

/* ================================================================
   Transport sub-step pair kernel (core/transport_subcycle.cc)
   ----------------------------------------------------------------
   substep_mode is HYDRO_PAIR_SUBSTEP_FIRST or HYDRO_PAIR_SUBSTEP_LATER
   (hydro_accumulate_neighbor). substep_vsig, when not NULL, holds one pair
   signal speed per CSR entry: the first sub-step writes it, later ones read
   it (it must then be non-NULL). Only the first sub-step raises wake-ups.
   levels: with per-cell sub-step levels, how many sub-steps each row's update
   covers (n_classes = 0: one).
   Kernel writes (host-visible, by index):
     i-side (active sources, indexed by aa->ii):
       kout[aa]                            — per-active output (flux deltas, MaxSignalVel, etc.)
     j-side (neighbors, indexed by j = neighbors[idx]):
       P_gpu[j].wakeup                     — HYDRO_ATOMIC_MAX
     (no MFV mass flux to j: the hydro pass already moved it this step)
     scalar:
       *NeedToWakeup                       — HYDRO_ATOMIC_STORE on wakeup trigger

   Sparse-scatter target: walk neighbors[0..csr_total_pairs] and scatter
   only the (deduplicated by idempotent assignment) j fields above. NEVER
   memcpy the full P/CellP arrays — those are populated host->arena once
   per arena cycle and not mutated by the hydro kernel.
   ================================================================ */

void hydro_evaluate_gpu(struct particle_data *P_host, struct gas_cell_data *CellP_host,
                        int num_total, int *active_indices_host, int num_active,
                        int64_t *csr_offsets_host, int *csr_neighbors_host, int64_t csr_total_pairs,
                        void *out_host_void, int substep_mode, double *substep_vsig,
                        struct transport_substep_pair_geom *substep_geom, int64_t substep_geom_pairs,
                        struct transport_level_rows levels, int direct_cellp_out)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    struct hydro_data_out *out_host = (struct hydro_data_out *)out_host_void;
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
    const bool use_cached_kernel = (substep_mode == HYDRO_PAIR_SUBSTEP_LATER && substep_geom != nullptr && csr_total_pairs <= substep_geom_pairs);
#else
    const bool use_cached_kernel = false;
#endif
    const bool use_direct_cellp = (direct_cellp_out != 0);
    if(use_direct_cellp && !use_cached_kernel) {
        gizmo_request_controlled_stop(7716,
            "hydro_evaluate_gpu: direct_cellp_out requested without active cached-geometry substep kernel",
            __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    if(!use_direct_cellp && out_host == nullptr && num_active > 0) {
        gizmo_request_controlled_stop(7716,
            "hydro_evaluate_gpu: null out_host on non-direct hydro evaluation path",
            __FILE__, __LINE__, __FUNCTION__);
        return;
    }

    /* Persistent decomp-scoped arena. Replaces per-call
     * SharedSpace alloc+memcpy. Fast path skips memcpy when arena is valid. */
    gpu_particles_arena_set_site("density_gpu_hydro");
    gpu_particles_arena_acquire(num_total, P_host, CellP_host);
    struct particle_data *P_gpu = gpu_particles_arena_P();
    struct gas_cell_data *CellP_gpu = gpu_particles_arena_CellP();

#if defined(GALSF_ISMDUSTCHEM_MODEL)
    /* Pre-compute ISMDustChem passive scalar diffusion values on host.
     * return_ismdustchem_species_of_interest_for_diffusion_and_yields() reads
     * All.* grain tables not mirrored to All_dev, so it is not device-callable.
     * Staged before the neighbour list so that a refusal here has nothing to
     * release. The kernel reads it per active particle, so there is no version
     * of this call that proceeds without it. */
    double *d_ismdc = nullptr;
    const int n_ismdc = NUM_ISMDUSTCHEM_PASSIVE_SCALARS;
    if(n_ismdc > 0 && num_active > 0) {
        double *ismdc_host = new double[(size_t)num_active * n_ismdc];
        for(int aa = 0; aa < num_active; aa++) {
            int ii = active_indices_host[aa];
            for(int ki = 0; ki < n_ismdc; ki++) {
                ismdc_host[aa * n_ismdc + ki] =
                    return_ismdustchem_species_of_interest_for_diffusion_and_yields(
                        ii, ISMDUSTCHEM_SPECIES_OFFSET_IN_METALLICITY + ki, 0, CellP_host);
            }
        }
        const size_t d_ismdc_bytes = (size_t)num_active * n_ismdc * sizeof(double);
        d_ismdc = (double *) gizmo_gpu_alloc_shared(d_ismdc_bytes, NULL);
        if(d_ismdc) {memcpy(d_ismdc, ismdc_host, d_ismdc_bytes);}
        delete[] ismdc_host;
        if(!d_ismdc) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "hydro_evaluate_gpu: could not stage the dust-chemistry diffusion "
                     "species (%.1f MB) for %d active particles; the hydro forces are "
                     "not computed",
                     (double) d_ismdc_bytes / (1024.0 * 1024.0), num_active);
            gizmo_request_controlled_stop(7714, msg, __FILE__, __LINE__, __FUNCTION__);
            return;
        }
    }
#endif

    /* Copy CSR neighbor list to SharedSpace (offsets 64-bit; neighbor values int),
     * plus TimeBinActive, the wakeup flag and the output array. On host-default
     * execution spaces (OpenMP / Serial), Kokkos::parallel_for executes directly
     * on host pointers so we zero-copy alias the caller arrays and avoid 6
     * SharedSpace allocations + memcpys per sub-step. */
    const bool host_zero_copy = (gizmo_gpu_default_space_is_host() != 0);
    const bool need_wakeup_stage = (substep_mode != HYDRO_PAIR_SUBSTEP_LATER);
    int64_t *d_offsets = nullptr;
    int *d_neighbors = nullptr;
    int *d_active = nullptr;
    int *d_TimeBinActive = nullptr;
    int *d_NeedToWakeup = nullptr;
    struct hydro_data_out *d_out = nullptr;
    int need_wakeup_host = 0;

    if(host_zero_copy) {
        d_offsets = csr_offsets_host;
        d_neighbors = csr_neighbors_host;
        d_active = active_indices_host;
        d_TimeBinActive = need_wakeup_stage ? TimeBinActive : nullptr;
        d_NeedToWakeup = need_wakeup_stage ? &need_wakeup_host : nullptr;
        d_out = use_direct_cellp ? nullptr : out_host;
    } else {
        const size_t d_offsets_bytes   = (size_t)(num_active + 1) * sizeof(int64_t);
        const size_t d_neighbors_bytes = (size_t)((csr_total_pairs > 0) ? csr_total_pairs : 1) * sizeof(int);
        const size_t d_active_bytes    = (size_t)((num_active > 0) ? num_active : 1) * sizeof(int);
        const size_t d_timebin_bytes   = (size_t) TIMEBINS * sizeof(int);
        const size_t d_out_bytes       = use_direct_cellp ? 0 : (size_t)((num_active > 0) ? num_active : 1) * sizeof(struct hydro_data_out);
        d_offsets = (int64_t *) gizmo_gpu_alloc_shared(d_offsets_bytes, NULL);
        d_neighbors = (int *) gizmo_gpu_alloc_shared(d_neighbors_bytes, NULL);
        d_active = (int *) gizmo_gpu_alloc_shared(d_active_bytes, NULL);
        if(need_wakeup_stage) {
            d_TimeBinActive = (int *) gizmo_gpu_alloc_shared(d_timebin_bytes, NULL);
            d_NeedToWakeup = (int *) gizmo_gpu_alloc_shared(sizeof(int), NULL);
        }
        if(!use_direct_cellp) {
            d_out = (struct hydro_data_out *) gizmo_gpu_alloc_shared(d_out_bytes, NULL);
        }
        if(!d_offsets || !d_neighbors || !d_active || (!use_direct_cellp && !d_out)
           || (need_wakeup_stage && (!d_TimeBinActive || !d_NeedToWakeup))) {
            if(d_out)           {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_out);}
            if(d_NeedToWakeup)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_NeedToWakeup);}
            if(d_TimeBinActive) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_TimeBinActive);}
            if(d_active)        {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_active);}
            if(d_neighbors)     {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_neighbors);}
            if(d_offsets)       {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_offsets);}
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            if(d_ismdc)         {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_ismdc);}
#endif
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "hydro_evaluate_gpu: could not stage the neighbour list and outputs "
                     "(%.1f MB) for %d active particles; the hydro forces are not computed",
                     (double)(d_offsets_bytes + d_neighbors_bytes + d_active_bytes
                              + (need_wakeup_stage ? (d_timebin_bytes + sizeof(int)) : 0)
                              + d_out_bytes) / (1024.0 * 1024.0),
                     num_active);
            gizmo_request_controlled_stop(7714, msg, __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        memcpy(d_offsets, csr_offsets_host, (size_t)(num_active + 1) * sizeof(int64_t));
        if(csr_total_pairs > 0) {memcpy(d_neighbors, csr_neighbors_host, (size_t)csr_total_pairs * sizeof(int));}
        if(num_active > 0) {memcpy(d_active, active_indices_host, (size_t)num_active * sizeof(int));}
        if(need_wakeup_stage) {
            memcpy(d_TimeBinActive, TimeBinActive, TIMEBINS * sizeof(int));
            *d_NeedToWakeup = 0;
        }
    }

    PRINT_STATUS("  GPU hydro: %d active, %lld pairs", num_active, (long long)csr_total_pairs);

    /* GPU hydro force kernel */
    {
        int64_t *offsets = d_offsets;
        int *neighbors = d_neighbors;
        int *active = d_active;
        struct particle_data *kp = P_gpu;
        struct gas_cell_data *kc = CellP_gpu;
        struct hydro_data_out *kout = d_out;
        int *kTimeBinActive = d_TimeBinActive;
        int *kNeedWakeup = d_NeedToWakeup;
        const int kmode = substep_mode;
        double *kvsig = substep_vsig;
        struct transport_substep_pair_geom *kgeom = substep_geom;
        const int64_t kgeom_pairs = substep_geom_pairs;
        const struct transport_level_rows klevels = levels;
        unsigned char *kWakeupDirty = WakeupDirty;   /* global UVM sidecar base; kernel marks WakeupDirty[j] on wakeup */
#if defined(GALSF_ISMDUSTCHEM_MODEL)
        double *ismdc = d_ismdc;
        const int ismdc_n = n_ismdc;
#endif

#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
        if(use_cached_kernel) {
            const bool kdirect_out = use_direct_cellp;
            const double k_inv_a3inv = 1.0 / All.cf_a3inv;
            const double k_inv_atime = 1.0 / All.cf_atime;
            const bool host_dynamic = (gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)num_active) != 0);
            gizmo_gpu_kernel_launch_host_dynamic("hydro_substep_cached_kernel", num_active, host_dynamic, KOKKOS_LAMBDA(int aa) {
                int ii = active[aa];
                struct transport_substep_local local;
                local.Mass = kp[ii].Mass;
                const bool valid_i = (local.Mass > 0 && kc[ii].Density > 0);
                const double V_i = valid_i ? ((double)local.Mass / (double)kc[ii].Density) : 0.0;
                const double V_i_phys = V_i * k_inv_a3inv;
                const double inv_V_i_phys = valid_i ? (All.cf_a3inv * (double)kc[ii].Density / (double)local.Mass) : 0.0;
                local.dt_hydrostep_i = get_particle_timestep_in_physical(ii, kp);
                local.dt_hydrostep_i *= (double)transport_level_span_of_row(klevels, aa);
#if defined(RT_SOLVER_EXPLICIT) && defined(SHEARING_BOX)
                local.Pos = kp[ii].Pos;
#endif
#ifdef RT_SOLVER_EXPLICIT
                local.Vel = kc[ii].VelPred;
#ifdef SINK_WIND_SPAWN
                local.ConditionNumber = kc[ii].ConditionNumber;
#ifdef MHD_CONSTRAINED_GRADIENT
                if(kc[ii].FlagForConstrainedGradients == 0) {local.ConditionNumber *= -1;}
#endif
#endif
                for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                    local.Rad_E_gamma[k] = kc[ii].Rad_E_gamma_Pred[k];
                    local.RT_DiffusionCoeff[k] = rt_diffusion_coefficient(ii, k, kc);
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    local.ET[k] = kc[ii].ET[k];
#endif
                    local.Rad_Flux[k] = kc[ii].Rad_Flux_Pred[k];
                }
#ifdef RT_INFRARED
                local.Radiation_Temperature = kc[ii].Radiation_Temperature;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
                for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                    local.CosmicRayScalar[k] = Get_Gas_CosmicRayPressure(ii, k, kc) * All.cf_a3inv;
                    local.CosmicRayDiffusionCoeff[k] = kc[ii].CosmicRayDiffusionCoeff[k];
                    local.CosmicRayFluxPhys[k] = kc[ii].CosmicRayFluxPred[k] * inv_V_i_phys;
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    local.CR_inv_gamma_m1[k] = 1.0 / (GAMMA_COSMICRAY(k) - 1.);
                    local.CR_number_to_energy_ratio[k] = kc[ii].CosmicRay_Number_in_Bin[k] / (kc[ii].CosmicRayEnergy[k] + MIN_REAL_NUMBER);
                    local.CR_number_to_energy_ratio[k] *= kc[ii].Flux_Number_to_Energy_Correction_Factor[k];
#endif
                }
#endif

                struct transport_substep_out tout = {};
                if(valid_i) {
#if (NUMDIMS == 3)
                    const double Particle_Size_i = cbrt(V_i) * All.cf_atime;
#elif (NUMDIMS == 2)
                    const double Particle_Size_i = sqrt(V_i) * All.cf_atime;
#else
                    const double Particle_Size_i = V_i * All.cf_atime;
#endif
                    for(int64_t idx = offsets[aa]; idx < offsets[aa + 1]; idx++) {
                        if(idx >= kgeom_pairs) {continue;}
                        const struct transport_substep_pair_geom &g = kgeom[idx];
                        if(!(g.Face_Area_Norm > 0.0)) {continue;}
                        hydro_accumulate_neighbor_substep_cached(
                            local, tout, neighbors[idx], V_i, V_i_phys, inv_V_i_phys,
                            k_inv_a3inv, k_inv_atime, Particle_Size_i, g, kp, kc);
                    }
                }

                /* Store only the transport rate outputs consumed by transport_subcycle.cc */
                if(kdirect_out) {
                    if(kp[ii].Type == 0 && kp[ii].Mass > 0) {
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
#ifdef RT_RAD_PRESSURE_FORCES
                            kc[ii].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k] + kc[ii].Dt_Rad_E_gamma_Work[k];
#else
                            kc[ii].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k];
#endif
                        }
#elif defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                            kc[ii].Dt_Rad_E_gamma[k] = kc[ii].Dt_Rad_E_gamma_Work[k];
                        }
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {kc[ii].Dt_Rad_Flux[k] = tout.Dt_Rad_Flux[k];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
                        kc[ii].Dt_Rad_E_gamma_T_weighted_IR = tout.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#ifdef COSMIC_RAY_FLUID
                        for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
                            kc[ii].DtCosmicRayEnergy[k] = tout.DtCosmicRayEnergy[k] + kc[ii].DtCosmicRayEnergy_StreamingLoss[k];
#else
                            kc[ii].DtCosmicRayEnergy[k] = tout.DtCosmicRayEnergy[k];
#endif
#if defined(CRFLUID_EVOLVE_SPECTRUM)
                            kc[ii].DtCosmicRay_Number_in_Bin[k] = tout.DtCosmicRay_Number_in_Bin[k];
#endif
                        }
#endif
                    }
                } else {
                    struct hydro_data_out &dst = kout[aa];
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {dst.Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {dst.Dt_Rad_Flux[k] = tout.Dt_Rad_Flux[k];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
                    dst.Dt_Rad_E_gamma_T_weighted_IR = tout.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#ifdef COSMIC_RAY_FLUID
                    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                        dst.DtCosmicRayEnergy[k] = tout.DtCosmicRayEnergy[k];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
                        dst.DtCosmicRay_Number_in_Bin[k] = tout.DtCosmicRay_Number_in_Bin[k];
#endif
                    }
#endif
                    (void)dst;
                }
                (void)tout;
            });
        } else
#endif /* HYDRO_PAIR_SUBSTEP_CACHED_GEOM */
        {
        auto hydro_body = KOKKOS_LAMBDA(int aa) {
            int ii = active[aa];

            /* particle2in equivalent: load searching particle data */
            struct hydro_data_in local;
            memset(&local, 0, sizeof(local));
            local.Pos = kp[ii].Pos;
            local.Vel = kc[ii].VelPred;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            local.ParticleVel = kc[ii].ParticleVel; /* the faces move with the mesh-generating points, not with the fluid */
#endif
            local.KernelRadius = kp[ii].KernelRadius;
            local.Mass = kp[ii].Mass;
            local.Density = kc[ii].Density;
            local.Pressure = kc[ii].Pressure;
            local.ConditionNumber = kc[ii].ConditionNumber;
#ifdef MHD_CONSTRAINED_GRADIENT
            if(kc[ii].FlagForConstrainedGradients == 0) {local.ConditionNumber *= -1;} /* sign encodes gradient flag status, matching particle2in_hydra */
#endif
            local.FaceClosureError = kc[ii].FaceClosureError;
            local.InternalEnergyPred = kc[ii].InternalEnergyPred;
            local.SoundSpeed = kc[ii].effective_soundspeed();
            local.dt_hydrostep_i = get_particle_timestep_in_physical(ii, kp);
            local.dt_hydrostep_i *= (double)transport_level_span_of_row(klevels, aa);   /* the face limiters act over the sub-steps this row's update covers */
            local.DrkernNgbFactor = kp[ii].DrkernNgbFactor;
#ifdef EOS_ANEOS
            local.Temperature = kc[ii].Temperature;
#endif
            local.Gradients.Density = kc[ii].Gradients.Density;
            local.Gradients.Pressure = kc[ii].Gradients.Pressure;
            local.Gradients.Velocity = kc[ii].Gradients.Velocity;
            local.NV_T = kc[ii].NV_T;
            local.TimeBin = kp[ii].TimeBin;
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
            local.CBE_Rad_dt_face=get_particle_timestep_in_physical(ii,kp);
            for(int kf=0;kf<N_RT_FREQ_BINS;kf++) {
                local.Rad_Kappa[kf]=kc[ii].Rad_Kappa[kf];
                for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++)
                    local.CBE_Rad_moments_pred[kf][kb][km]=kc[ii].CBE_Rad_moments_pred[kf][kb][km];
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
                for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++) for(int kd=0;kd<3;kd++)
                    local.CBE_Rad_gradients[kf][kb][km][kd]=kc[ii].CBE_Rad_gradients[kf][kb][km][kd];
#endif
            }
#ifdef RT_INFRARED
            for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
                local.CBE_Rad_IR_S_pred[kb]=kc[ii].CBE_Rad_IR_S_pred[kb];
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
                for(int kd=0;kd<3;kd++) local.CBE_Rad_IR_S_gradients[kb][kd]=kc[ii].CBE_Rad_IR_S_gradients[kb][kd];
#endif
            }
#endif
#endif
#ifdef MAGNETIC
            local.BPred = kc[ii].Bfield(); /* Bfield() = BPred * Density/Mass: convert from mass-weighted storage to physical B */
            local.Gradients.B = kc[ii].Gradients.B;
#ifdef MHD_BATTERY_MECHANISMS
#if (MHD_BATTERY_MECHANISMS & 1)
            local.Gradients.ElectronNumberDensity = kc[ii].Gradients.ElectronNumberDensity;
            local.Gradients.ElectronTemperature = kc[ii].Gradients.ElectronTemperature;
#endif
#endif
#ifdef DIVBCLEANING_DEDNER
            local.PhiPred = kc[ii].PhiPred / kp[ii].Mass;
            local.Gradients.Phi = kc[ii].Gradients.Phi;
#endif
#ifdef MHD_MODIFIED_GRADIENT
            local.MG_cgcoeff = kc[ii].MG_cgcoeff;
            local.MG_piece_token = kc[ii].MG_piece_token;
            local.MG_envelope = kc[ii].MG_envelope;
#endif
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
            local.Gradients.InternalEnergy = kc[ii].Gradients.InternalEnergy;
#endif
#ifdef DOGRAD_SOUNDSPEED
            local.Gradients.SoundSpeed = kc[ii].Gradients.SoundSpeed;
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
            for(int k=0;k<NUM_METAL_SPECIES;k++) {local.Metallicity[k] = kp[ii].Metallicity[k];}
#endif
#ifdef COSMIC_RAY_FLUID
            for(int k=0;k<N_CR_PARTICLE_BINS;k++) {local.CosmicRayPressure[k] = Get_Gas_CosmicRayPressure(ii, k, kc);}
#endif
#ifdef CONDUCTION
            local.Kappa_Conduction = kc[ii].Kappa_Conduction;
#endif
#ifdef VISCOSITY
            local.Eta_ShearViscosity = kc[ii].Eta_ShearViscosity;
            local.Zeta_BulkViscosity = kc[ii].Zeta_BulkViscosity;
#endif
#ifdef TURB_DIFFUSION
            local.TD_DiffCoeff = kc[ii].TD_DiffCoeff;
#endif
#if defined(KERNEL_CRK_FACES)
            for(int k=0;k<16;k++) {local.Tensor_CRK_Face_Corrections[k] = kc[ii].Tensor_CRK_Face_Corrections[k];}
#endif
#ifdef HYDRO_SPH
            local.DrkernHydroSumFactor = kc[ii].DrkernHydroSumFactor;
#if defined(SPHAV_CD10_VISCOSITY_SWITCH)
            local.alpha = kc[ii].alpha_limiter * kc[ii].alpha;
#else
            local.alpha = kc[ii].alpha_limiter;
#endif
#endif
#ifdef HYDRO_PRESSURE_SPH
            local.EgyWtRho = kc[ii].EgyWtDensity;
#endif
#ifdef MHD_NON_IDEAL
            local.Eta_MHD_OhmicResistivity_Coeff = kc[ii].Eta_MHD_OhmicResistivity_Coeff;
            local.Eta_MHD_HallEffect_Coeff = kc[ii].Eta_MHD_HallEffect_Coeff;
            local.Eta_MHD_AmbiPolarDiffusion_Coeff = kc[ii].Eta_MHD_AmbiPolarDiffusion_Coeff;
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
            local.NonIdealMHDFlux = kc[ii].NonIdealMHDFluxPred;
#endif
#endif
#if defined(SPH_TP12_ARTIFICIAL_RESISTIVITY)
            local.Balpha = kc[ii].Balpha;
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
            for(int k=0;k<NUM_METAL_SPECIES;k++) {local.Gradients.Metallicity[k] = kc[ii].Gradients.Metallicity[k];}
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
            /* local.Metallicity field gated by TURB_DIFF_METALS||(METALS&&MFV)
             * in hydro_structs.h:129 — original bare ISMDUSTCHEM gate here
             * was over-broad and never compiled for METALS+MFM+ISMDC. */
            for(int ki=0;ki<ismdc_n;ki++) {local.Metallicity[ISMDUSTCHEM_SPECIES_OFFSET_IN_METALLICITY+ki] = ismdc[aa*ismdc_n+ki];}
#endif
#ifdef CHIMES_TURB_DIFF_IONS
            for(int k=0;k<All.ChimesNumSpecies;k++) {local.ChimesNIons[k] = kc[ii].ChimesNIons[k];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
            for(int k=0;k<N_RT_FREQ_BINS;k++) {local.Gradients.Rad_E_gamma_ET[k] = kc[ii].Gradients.Rad_E_gamma_ET[k];}
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
            for(int k=0;k<N_RT_FREQ_BINS;k++) {
                for(int k2=0;k2<3;k2++) {local.Gradients.Rad_E_gamma_Grad[k][k2] = kc[ii].Gradients.Rad_E_gamma_Grad[k][k2];}
                for(int k2=0;k2<3;k2++) {for(int k3=0;k3<3;k3++) {local.Gradients.Rad_Flux_Grad[k][k2][k3] = kc[ii].Gradients.Rad_Flux_Grad[k][k2][k3];}}
            }
#endif
#ifdef RT_SOLVER_EXPLICIT
            for(int k=0;k<N_RT_FREQ_BINS;k++) {
                local.Rad_E_gamma[k] = kc[ii].Rad_E_gamma_Pred[k];
                local.Rad_Kappa[k] = kc[ii].Rad_Kappa[k];
                local.RT_DiffusionCoeff[k] = rt_diffusion_coefficient(ii, k, kc);
#if defined(RT_EVOLVE_FLUX) || defined(HYDRO_SPH)
                local.ET[k] = kc[ii].ET[k];
#endif
#ifdef RT_EVOLVE_FLUX
                local.Rad_Flux[k] = kc[ii].Rad_Flux_Pred[k];
#endif
#if defined(RT_EVOLVE_INTENSITIES)
                for(int k2=0;k2<N_RT_INTENSITY_BINS;k2++) {local.Rad_Intensity_Pred[k][k2] = kc[ii].Rad_Intensity_Pred[k][k2];}
#endif
            }
#ifdef RT_INFRARED
            local.Radiation_Temperature = kc[ii].Radiation_Temperature;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
            for(int k=0;k<N_CR_PARTICLE_BINS;k++) {
                local.CosmicRayDiffusionCoeff[k] = kc[ii].CosmicRayDiffusionCoeff[k];
                local.CosmicRayFlux[k] = kc[ii].CosmicRayFluxPred[k];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                for(int k2=0;k2<2;k2++) {local.CosmicRayAlfvenEnergy[k][k2] = kc[ii].CosmicRayAlfvenEnergyPred[k][k2];}
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
                local.CR_number_to_energy_ratio[k] = kc[ii].CosmicRay_Number_in_Bin[k] / (kc[ii].CosmicRayEnergy[k] + MIN_REAL_NUMBER);
                local.CR_number_to_energy_ratio[k] *= kc[ii].Flux_Number_to_Energy_Correction_Factor[k];
#endif
            }
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
            local.CompositionType = kc[ii].CompositionType;
#endif
#ifdef EOS_ELASTIC
            for(int k=0;k<3;k++) {for(int k2=0;k2<3;k2++) {local.Elastic_Stress_Tensor[k][k2] = kc[ii].Elastic_Stress_Tensor_Pred[k][k2];}}
            local.RecentYieldMemory = kc[ii].RecentYieldMemory;
#ifdef EOS_ELASTIC_MELT
            local.StrengthFraction = kc[ii].StrengthFractionPred;
#endif
#endif
#if defined(EOS_DAMAGE_POROSITY) && ((EOS_DAMAGE_POROSITY) & 1)
            local.Damage = kc[ii].Damage;
#endif
#ifdef GALSF_SUBGRID_WINDS
            local.DelayTime = kc[ii].DelayTime;
#endif

            /* Initialize output and workspace */
            struct hydro_data_out out;
            memset(&out, 0, sizeof(out));
            struct kernel_hydra kernel;
            memset(&kernel, 0, sizeof(kernel));
            struct Conserved_var_Riemann Fluxes;

            kernel.h_i = local.KernelRadius;
            kernel.sound_i = local.SoundSpeed;
            kernel.spec_egy_u_i = local.InternalEnergyPred;
            out.MaxSignalVel = kernel.sound_i; /* must match hydro_evaluate.h line 82 */
#ifdef MAGNETIC
            {
                double fac_magnetic_pressure_loc = 1.0 / All.cf_atime; /* B*B*fac = pressure units */
                kernel.b2_i = local.BPred.norm_sq(); /* raw B^2, without fac_magnetic_pressure */
                kernel.alfven2_i = kernel.b2_i * fac_magnetic_pressure_loc / local.Density;
                kernel.alfven2_i = DMIN(kernel.alfven2_i, 1000. * kernel.sound_i * kernel.sound_i);
            }
#endif

            /* Precompute row-invariant geometry once per active particle */
            const struct hydro_row_precomp row_precomp = hydro_row_precomp_init(local);

            /* Accumulate over symmetric neighbors */
            for(int64_t idx = offsets[aa]; idx < offsets[aa + 1]; idx++)
            {
                struct transport_substep_pair_geom *geom_slot =
                    (kmode == HYDRO_PAIR_SUBSTEP_FIRST && kgeom != nullptr && idx < kgeom_pairs)
                    ? &kgeom[idx] : nullptr;
                if(geom_slot) {geom_slot->Face_Area_Norm = 0.0;} /* sentinel before any possible skip */
                int j = neighbors[idx];
#ifdef HYDRO_MULTIFLUID
                if(!same_lagrangian_fluid_id(kp[ii].FluidType, kp[j].FluidType)) {continue;} /* different fluids exchange no fluxes, as in the hydro pass */
#endif
                hydro_accumulate_neighbor(local, out, kernel, Fluxes, j,
                                          local.dt_hydrostep_i, kp, kc,
                                          kTimeBinActive, kNeedWakeup, kWakeupDirty,
                                          kmode, kvsig ? &kvsig[idx] : nullptr,
                                          row_precomp, geom_slot);
            }

            /* Store output for this particle */
            kout[aa] = out;
        }; /* end KOKKOS_LAMBDA */
        if(substep_mode != HYDRO_PAIR_HYDRO_PASS) {
            /* Transport sub-step rows are level-sorted with uneven per-row work;
             * dynamic host scheduling balances them while the Morton-ordered
             * hydro pass keeps static scheduling for L1/L2 spatial locality. */
            const bool host_dynamic = (gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)num_active) != 0);
            gizmo_gpu_kernel_launch_host_dynamic("hydro_kernel", num_active, host_dynamic, hydro_body);
        } else {
            gizmo_gpu_kernel_launch("hydro_kernel", num_active, hydro_body);
        }
        }
    }

    /* Copy output back to host (already written in place on host zero-copy or direct CellP path) */
    if(!host_zero_copy && !use_direct_cellp && num_active > 0) {
        memcpy(out_host, d_out, (size_t)num_active * sizeof(struct hydro_data_out));
    }

    /* Copy wakeup flag back (Kokkos::fence() above guarantees visibility before read/return) */
    if(d_NeedToWakeup && *d_NeedToWakeup) NeedToWakeupParticles_local = 1;

    /* SPARSE scatter (replaces former full-num_total loop). The kernel writes
     * only P_gpu[j].wakeup (atomic_max) — and only for j's that appear in the CSR neighbors[].
     * Skip when P_gpu aliases P_host directly (already updated in place). */
    if(substep_mode == HYDRO_PAIR_SUBSTEP_FIRST && P_gpu != P_host) {   /* later sub-steps raise no wake-ups */
        for(int64_t idx = 0; idx < csr_total_pairs; idx++) {
            int j = csr_neighbors_host[idx];
            P_host[j].wakeup = P_gpu[j].wakeup;
        }
    }

    /* Cleanup SharedSpace (P/CellP owned by arena — do NOT free here). */
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    if(d_ismdc) { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_ismdc); }
#endif
    if(!host_zero_copy) {
        if(d_out)           {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_out);}
        if(d_NeedToWakeup)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_NeedToWakeup);}
        if(d_TimeBinActive) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_TimeBinActive);}
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_active);
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_neighbors);
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_offsets);
    }
    gpu_particles_arena_invalidate();

}

#ifdef TRANSPORT_GRADIENTS_DIRECT_FASTPATH
/* Direct fused Kokkos kernel for transported-fields-only gradient refresh
 * (TRANSPORT_SUBCYCLE_REFRESH_GRADIENTS when neither slope-limiter extrema nor
 * in-loop Eddington-tensor differencing is active). Replaces Mode-A ActiveData /
 * AccumData staging and replays cached 24-byte pair weights on s > 0 for the
 * later-active prefix, writing normalized gradients (and simple CR diffusion
 * coefficients) directly into CellP[i] (which no neighbor read touches). */
void transport_gradients_evaluate_gpu(
    struct particle_data *P_host, struct gas_cell_data *CellP_host,
    int num_total, int *active_indices_host, int num_active,
    int64_t *csr_offsets_host, int *csr_neighbors_host, int64_t csr_total_pairs,
    int transport_sub, struct transport_grad_pair_weight *grad_weights, int64_t grad_weight_pairs)
{
    if(num_active <= 0) {return;}
    GIZMO_GPU_ENSURE_ALL_FRESH();

    gpu_particles_arena_set_site("density_gpu_transport_grad");
    gpu_particles_arena_acquire(num_total, P_host, CellP_host);
    struct particle_data *P_gpu = gpu_particles_arena_P();
    struct gas_cell_data *CellP_gpu = gpu_particles_arena_CellP();

    const bool host_zero_copy = (gizmo_gpu_default_space_is_host() != 0);
    int64_t *d_offsets = nullptr;
    int *d_neighbors = nullptr;
    int *d_active = nullptr;

    if(host_zero_copy) {
        d_offsets = csr_offsets_host;
        d_neighbors = csr_neighbors_host;
        d_active = active_indices_host;
    } else {
        const size_t d_offsets_bytes   = (size_t)(num_active + 1) * sizeof(int64_t);
        const size_t d_neighbors_bytes = (size_t)((csr_total_pairs > 0) ? csr_total_pairs : 1) * sizeof(int);
        const size_t d_active_bytes    = (size_t)num_active * sizeof(int);
        d_offsets   = (int64_t *) gizmo_gpu_alloc_shared(d_offsets_bytes, NULL);
        d_neighbors = (int *)     gizmo_gpu_alloc_shared(d_neighbors_bytes, NULL);
        d_active    = (int *)     gizmo_gpu_alloc_shared(d_active_bytes, NULL);
        if(!d_offsets || !d_neighbors || !d_active) {
            if(d_active)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_active);}
            if(d_neighbors) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_neighbors);}
            if(d_offsets)   {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_offsets);}
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "transport_gradients_evaluate_gpu: could not stage CSR (%.1f MB) for %d active cells",
                     (double)(d_offsets_bytes + d_neighbors_bytes + d_active_bytes) / (1024.0 * 1024.0),
                     num_active);
            gizmo_request_controlled_stop(7715, msg, __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        memcpy(d_offsets, csr_offsets_host, d_offsets_bytes);
        if(csr_total_pairs > 0) {memcpy(d_neighbors, csr_neighbors_host, (size_t)csr_total_pairs * sizeof(int));}
        memcpy(d_active, active_indices_host, d_active_bytes);
    }

    {
        int64_t *offsets = d_offsets;
        int *neighbors = d_neighbors;
        int *active = d_active;
        struct particle_data *kp = P_gpu;
        struct gas_cell_data *kc = CellP_gpu;
        const int ksub = transport_sub;
        struct transport_grad_pair_weight *kweights = grad_weights;
        const int64_t kweight_pairs = grad_weight_pairs;

        const bool host_dynamic = (gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)num_active) != 0);
        gizmo_gpu_kernel_launch_host_dynamic("transport_grad_direct_kernel", num_active, host_dynamic, KOKKOS_LAMBDA(int aa) {
            const int i = active[aa];
            const bool enabled = (kp[i].Mass > 0 && kc[i].Density > 0);
            if(!enabled) {
#ifdef COSMIC_RAY_FLUID
                for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {kc[i].Gradients.CosmicRayPressure[k] = {};}
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_SIMPLE_DEVICE)
                for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {kc[i].CosmicRayDiffusionCoeff[k] = 0;}
#endif
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
                for(int k = 0; k < N_RT_FREQ_BINS; k++) {kc[i].Gradients.Rad_E_gamma_ET[k] = {};}
#endif
                if(ksub == 0 && kweights != nullptr) {
                    for(int64_t idx = offsets[aa]; idx < offsets[aa + 1]; idx++) {
                        if(idx < kweight_pairs) {kweights[idx].w[0] = kweights[idx].w[1] = kweights[idx].w[2] = 0.0;}
                    }
                }
                return;
            }

            const Vec3<MyDouble> pos_i = kp[i].Pos;
            const double h_i = kp[i].KernelRadius;
            const double h2_i = h_i * h_i;
            const int sph_gradients_flag_i = SHOULD_I_USE_SPH_GRADIENTS(kc[i].ConditionNumber);
            const int kernel_mode_i = sph_gradients_flag_i ? 0 : -1;
            double hinv = 0, hinv3 = 0, hinv4 = 0;
            const int64_t row_beg = offsets[aa], row_end = offsets[aa + 1];
            const bool need_geom = (ksub == 0) || (kweights == nullptr) || (row_end > kweight_pairs);
            if(need_geom && h_i > 0) {kernel_hinv(h_i, &hinv, &hinv3, &hinv4);}

#ifdef COSMIC_RAY_FLUID
            double local_pCR[N_CR_PARTICLE_BINS];
            double g_cr[N_CR_PARTICLE_BINS][3];
            const double cr_inv_vol_i = (kc[i].Mass > 0 && kc[i].Density > 0) ? (kc[i].Density / kc[i].Mass) : 0.0;
            for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                double ecr_i = kc[i].CosmicRayEnergyPred[k];
                local_pCR[k] = (ecr_i > 0) ? ((GAMMA_COSMICRAY(k) - 1.) * ecr_i * cr_inv_vol_i) : 0.0;
                g_cr[k][0] = g_cr[k][1] = g_cr[k][2] = 0.0;
            }
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
            const double V_i = (MyFloat)kp[i].Mass / (MyDouble)kc[i].Density;
            const double V_i_inv = 1.0 / V_i;
            double local_rad_n[N_RT_FREQ_BINS];
            double g_rt[N_RT_FREQ_BINS][3];
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                local_rad_n[k] = kc[i].Rad_E_gamma_Pred[k] * V_i_inv;
                g_rt[k][0] = g_rt[k][1] = g_rt[k][2] = 0.0;
            }
#endif

            for(int64_t idx = row_beg; idx < row_end; idx++) {
                const int j = neighbors[idx];
                double wx = 0.0, wy = 0.0, wz = 0.0;
                if(ksub > 0 && kweights != nullptr && idx < kweight_pairs) {
                    wx = kweights[idx].w[0];
                    wy = kweights[idx].w[1];
                    wz = kweights[idx].w[2];
                    if(wx == 0.0 && wy == 0.0 && wz == 0.0) {continue;}
                } else {
                    const bool store_w = (ksub == 0 && kweights != nullptr && idx < kweight_pairs);
                    if(store_w) {kweights[idx].w[0] = kweights[idx].w[1] = kweights[idx].w[2] = 0.0;}
#ifdef HYDRO_MULTIFLUID
                    if(!same_lagrangian_fluid_id(kp[i].FluidType, kp[j].FluidType)) {continue;}
#endif
                    struct kernel_GasGrad kernel;
                    kernel.h_i = h_i;
                    double r2 = 0, h_j = 0;
                    if(!gradient_pair_separation(pos_i, &kernel, j, kp, kc, &r2, &h_j)) {continue;}
                    if(r2 >= h2_i) {continue;}
                    kernel.r = sqrt(r2);
                    double u = kernel.r * hinv;
                    kernel_main(u, hinv3, hinv4, &kernel.wk_i, &kernel.dwk_i, kernel_mode_i);
                    const double wk = gradient_pair_weight(&kernel, sph_gradients_flag_i, kp[j].Mass);
                    wx = -wk * kernel.dp[0];
                    wy = -wk * kernel.dp[1];
                    wz = -wk * kernel.dp[2];
                    if(store_w) {
                        kweights[idx].w[0] = wx;
                        kweights[idx].w[1] = wy;
                        kweights[idx].w[2] = wz;
                    }
                    if(wx == 0.0 && wy == 0.0 && wz == 0.0) {continue;}
                }

#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
                const double V_j_inv = kc[j].Density / kp[j].Mass;
#endif
#ifdef COSMIC_RAY_FLUID
                {
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
                    const double cr_inv_vol_j = (kc[j].Mass > 0 && kc[j].Density > 0)
                                                ? ((kc[j].Mass == kp[j].Mass) ? V_j_inv : (kc[j].Density / kc[j].Mass))
                                                : 0.0;
#else
                    const double cr_inv_vol_j = (kc[j].Mass > 0 && kc[j].Density > 0) ? (kc[j].Density / kc[j].Mass) : 0.0;
#endif
                    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                        const double ecr_j = kc[j].CosmicRayEnergyPred[k];
                        const double pcr_j = (ecr_j > 0) ? ((GAMMA_COSMICRAY(k) - 1.) * ecr_j * cr_inv_vol_j) : 0.0;
                        const double d = pcr_j - local_pCR[k];
                        g_cr[k][0] += wx * d;
                        g_cr[k][1] += wy * d;
                        g_cr[k][2] += wz * d;
                    }
                }
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
                {
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                        const double d = kc[j].Rad_E_gamma_Pred[k] * V_j_inv - local_rad_n[k];
                        g_rt[k][0] += wx * d;
                        g_rt[k][1] += wy * d;
                        g_rt[k][2] += wz * d;
                    }
                }
#endif
            }

            /* Fused NV_T / SPH gradient normalization + ET projection + simple CR diffusivity */
            const double sph_fac = (sph_gradients_flag_i && kc[i].Density > 0) ? ((double)kp[i].DrkernNgbFactor / (double)kc[i].Density) : 1.0;
#ifdef COSMIC_RAY_FLUID
            for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                Vec3<MyDouble> gv = {{g_cr[k][0], g_cr[k][1], g_cr[k][2]}};
                if(sph_gradients_flag_i) {gv *= sph_fac;} else {gv = kc[i].NV_T.matvec(gv);}
                kc[i].Gradients.CosmicRayPressure[k] = gv;
            }
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_SIMPLE_DEVICE)
            CR_assign_diffusion_coeff_simple(i, kp, kc);
#endif
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                Vec3<MyDouble> gv = {{(MyDouble)(MyFloat)g_rt[k][0], (MyDouble)(MyFloat)g_rt[k][1], (MyDouble)(MyFloat)g_rt[k][2]}};
                if(sph_gradients_flag_i) {gv *= sph_fac;} else {gv = kc[i].NV_T.matvec(gv);}
                kc[i].Gradients.Rad_E_gamma_ET[k] = kc[i].ET[k].matvec(gv);
            }
#endif
            (void)sph_fac;
        });
    }

    if(!host_zero_copy) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_active);
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_neighbors);
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_offsets);
    }
    gpu_particles_arena_invalidate();
}
#endif /* TRANSPORT_GRADIENTS_DIRECT_FASTPATH */

