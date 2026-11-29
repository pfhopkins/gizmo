/* --------------------------------------------------------------------------------- */
/* --------------------------------------------------------------------------------- */
/*! This function is the 'core' of the hydro force computation. A target
*  particle is specified which may either be local, or reside in the
*  communication buffer.
*   In this routine, we find the gas particle neighbors, and do the loop over
*  neighbors to calculate the hydro fluxes. The actual flux calculation,
*  and the returned values, should be in PHYSICAL (not comoving) units */
/*!
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */
/* --------------------------------------------------------------------------------- */
/*!   -- this subroutine writes to shared memory [updating -some- essential neighbor values, setting wakeups, etc.]:
  this should ideally be avoided whenever possible; need to protect these write operations for openmp below.
  note that the 'j_is_active_for_fluxes' flag much more aggressively
  does this, but that is restricted to ONLY be active when OPENMP is not active [see notes in gradients.c,
  given the locks necessary to preserve thread safety, there is no performance improvement using this
  method in openmp runs]. So those can be ignored, since they will only ever occur when the routine
  is ensured safe. but we do have other flags set for manifest conservation in some hydro solvers,
  for wakeups, and other key routines. those must all be protected if openmp is used -- */
/* --------------------------------------------------------------------------------- */
int hydro_force_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)
{
    int j, k, n, startnode, numngb, kernel_mode, listindex;
    double hinv_i,hinv3_i,hinv4_i,hinv_j,hinv3_j,hinv4_j,V_i,V_j,dt_hydrostep_i,dt_hydrostep_j,dt_hydrostep,r2,rinv,rinv_soft,u,Particle_Size_i;
    double v_hll,k_hll,b_hll; v_hll=k_hll=0,b_hll=1;
    struct kernel_hydra kernel;
    struct INPUT_STRUCT_NAME local;
    struct OUTPUT_STRUCT_NAME out;
    struct Conserved_var_Riemann Fluxes;
    listindex = 0;
    memset(&out, 0, sizeof(struct OUTPUT_STRUCT_NAME));
    memset(&kernel, 0, sizeof(struct kernel_hydra));
    memset(&Fluxes, 0, sizeof(struct Conserved_var_Riemann));
#ifndef HYDRO_SPH
    struct Input_vec_Riemann Riemann_vec;
    struct Riemann_outputs Riemann_out;
    memset(&Riemann_vec, 0, sizeof(struct Input_vec_Riemann));
    memset(&Riemann_out, 0, sizeof(struct Riemann_outputs));
    double face_area_dot_vel;
    face_area_dot_vel = 0;
#endif
    double face_vel_i=0, face_vel_j=0, Face_Area_Norm=0; Vec3<double> Face_Area_Vec;

#ifdef HYDRO_MESHLESS_FINITE_MASS
    double epsilon_entropic_eos_big, epsilon_entropic_eos_small;
    epsilon_entropic_eos_big = 0.5; // can be anything from (small number=more diffusive, less accurate entropy conservation) to ~1.1-1.3 (least diffusive, most noisy)
    epsilon_entropic_eos_small = 1.e-3; // should be << epsilon_entropic_eos_big
#if defined(FORCE_ENTROPIC_EOS_BELOW)
    epsilon_entropic_eos_small = FORCE_ENTROPIC_EOS_BELOW; // if set manually
#elif !defined(SELFGRAVITY_OFF)
    epsilon_entropic_eos_small = 1.e-2; epsilon_entropic_eos_big = 0.6; // with gravity larger tolerance behaves better on hydrostatic equilibrium problems //
#endif
#endif

    if(mode == 0)
    {
        particle2in_hydra(&local, target, loop_iteration); // this setup allows for all the fields we need to define (don't hard-code here)
    }
    else
    {
        local = DATAGET_NAME[target]; // this setup allows for all the fields we need to define (don't hard-code here)
    }

    /* certain particles should never enter the loop: check for these */
    if(local.Mass <= 0) return 0;
    if(local.Density <= 0) return 0;
#ifdef GALSF_SUBGRID_WINDS
    if(local.DelayTime > 0) {return 0;}
#endif

    /* --------------------------------------------------------------------------------- */
    /* pre-define Particle-i based variables (so we save time in the loop below) */
    /* --------------------------------------------------------------------------------- */
    dt_hydrostep_i = local.dt_hydrostep_i; /* (physical) timestep of particle i, read by the flux limiters below */
    kernel.sound_i = local.SoundSpeed;
    kernel.spec_egy_u_i = local.InternalEnergyPred;
    kernel.h_i = local.KernelRadius;
    kernel_hinv(kernel.h_i, &hinv_i, &hinv3_i, &hinv4_i);
    hinv_j=hinv3_j=hinv4_j=0;
    V_i = local.Mass / local.Density;
    Particle_Size_i = pow(V_i,1./NUMDIMS) * All.cf_atime; // in physical, used below in some routines //
    out.MaxSignalVel = kernel.sound_i;
    kernel_mode = 0; /* need dwk and wk */
    double cnumcrit2; cnumcrit2 = ((double)CONDITION_NUMBER_DANGER)*((double)CONDITION_NUMBER_DANGER) - local.ConditionNumber*local.ConditionNumber;
#if defined(HYDRO_SPH)
#ifdef HYDRO_PRESSURE_SPH
    kernel.p_over_rho2_i = local.Pressure / (local.EgyWtRho*local.EgyWtRho);
#else
    kernel.p_over_rho2_i = local.Pressure / (local.Density*local.Density);
#endif
#endif

#ifdef MAGNETIC
    kernel.b2_i = local.BPred.norm_sq();
#if defined(HYDRO_SPH)
    Vec3<double> magfluxv = {}; double resistivity_heatflux=0;
    kernel.mf_i = local.Mass * fac_magnetic_pressure / (local.Density * local.Density);
    kernel.mf_j = local.Mass * fac_magnetic_pressure;
    // PFH: comoving factors here to convert from B*B/rho to P/rho for accelerations //
    double mm_i[3][3], mm_j[3][3];
    for(k = 0; k < 3; k++)
    {
        for(j = 0; j < 3; j++)
            mm_i[k][j] = local.BPred[k] * local.BPred[j];
    }
    for(k = 0; k < 3; k++)
        mm_i[k][k] -= 0.5 * kernel.b2_i;
#endif
    kernel.alfven2_i = kernel.b2_i * fac_magnetic_pressure / local.Density;
    kernel.alfven2_i = DMIN(kernel.alfven2_i, 1000. * kernel.sound_i*kernel.sound_i);
    double vcsa2_i = kernel.sound_i*kernel.sound_i + kernel.alfven2_i;
#endif // MAGNETIC //

#ifdef RT_SOLVER_EXPLICIT
    double tau_c_i[N_RT_FREQ_BINS]; for(k=0;k<N_RT_FREQ_BINS;k++) {tau_c_i[k] = Particle_Size_i * local.Rad_Kappa[k]*local.Density*All.cf_a3inv;}
#endif

    /* --------------------------------------------------------------------------------- */
    /* Now start the actual hydrodynamic force computation for this particle */
    /* --------------------------------------------------------------------------------- */
    if(mode == 0)
    {
        startnode = All.MaxPart;	/* root node */
    }
    else
    {
        startnode = DATAGET_NAME[target].NodeList[0];
        startnode = Nodes[startnode].u.d.nextnode;	/* open it */
    }

    while(startnode >= 0)
    {
        while(startnode >= 0)
        {
            /* --------------------------------------------------------------------------------- */
            /* get the neighbor list */
            /* --------------------------------------------------------------------------------- */
            numngb = ngb_treefind_pairs_threads(local.Pos, kernel.h_i, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);
            if(numngb < 0) {return -2;}

            for(n = 0; n < numngb; n++)
            {
                j = ngblist[n]; /* since we use the -threaded- version above of ngb-finding, its super-important this is the lower-case ngblist here! */
                if(P[j].Mass <= 0) {continue;}
                if(CellP[j].Density <= 0) {continue;}
#ifdef GALSF_SUBGRID_WINDS
                if(CellP[j].DelayTime > 0) {continue;} /* no hydro forces for decoupled wind particles */
#endif

                /* check if I need to compute this pair-wise interaction from "i" to "j", or skip it and let it be computed from "j" to "i" */
                dt_hydrostep_j = get_particle_timestep_in_physical(j);
                dt_hydrostep = DMAX(dt_hydrostep_i , dt_hydrostep_j); // this is used for flux-limiting, so we always want to be more conservative and use the larger timestep //
                double FluxCorrectionFactor_to_i = 1, FluxCorrectionFactor_to_j = 1; // these, by default, won't do anything, but will be used below in final flux assignment
                int j_is_active_for_fluxes = 0;
#ifdef HYDRO_PAIR_ONCE
                /* both active: evaluate the pair once, from the element with the smaller timestep (ties: position order), and hand j
                   the opposite rates through the j_is_active_for_fluxes blocks; j's own evaluation skips i by the same rule */
                if(TimeBinActive[P[j].TimeBin])
                {
                    if(dt_hydrostep_i > dt_hydrostep_j) {continue;}
                    if(dt_hydrostep_i == dt_hydrostep_j)
                    {
                        int n0=0; if(local.Pos[n0] == P[j].Pos[n0]) {n0++; if(local.Pos[n0] == P[j].Pos[n0]) {n0++;}}
                        if(local.Pos[n0] < P[j].Pos[n0]) {continue;}
                    }
                    j_is_active_for_fluxes = 1;
                }
#endif
                kernel.dp = local.Pos - P[j].Pos;
                nearest_xyz(kernel.dp); /* find the closest image in the given box size  */
                r2 = kernel.dp.norm_sq();
                kernel.h_j = P[j].KernelRadius;

                /* force applied for all particles inside each-others kernels! */
                if((r2 >= kernel.h_i * kernel.h_i) && (r2 >= kernel.h_j * kernel.h_j)) continue;
                if(r2 <= 0) continue;

                /* --------------------------------------------------------------------------------- */
                /* ok, now we definitely have two interacting particles */
                /* --------------------------------------------------------------------------------- */

                /* --------------------------------------------------------------------------------- */
                /* calculate a couple basic properties needed: separation, velocity difference (needed for timestepping) */
                kernel.r = sqrt(r2);
#ifdef HYDRO_REGULAR_GRID
                if(kernel.r > 1.1 * Particle_Size_i * sqrt(NUMDIMS)) continue; // only do interactions for the immediate neighbors //
#endif
                rinv = 1 / kernel.r;
                /* we require a 'softener' to prevent numerical madness in interpolating functions */
                rinv_soft = 1.0 / sqrt(r2 + 0.0001*kernel.h_i*kernel.h_i);
                Vec3<MyDouble> VelPred_j = CellP[j].VelPred; // set the velocity of neighbor
                NGB_SHEARBOX_BOUNDARY_VELCORR_(local.Pos,P[j].Pos,VelPred_j,-1); /* in a shearing box, wrap velocities for shearing boxes if needed [literally does nothing if not shearing box here] */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                Vec3<MyDouble> ParticleVel_j = CellP[j].VelPred; // set the com-element velocity of neighbor
                NGB_SHEARBOX_BOUNDARY_VELCORR_(local.Pos,P[j].Pos,ParticleVel_j,-1); /* wrap velocities for shearing boxes if needed */
#endif
                kernel.dv = local.Vel - VelPred_j;
                kernel.rho_ij_inv = 2.0 / (local.Density + CellP[j].Density);
                double Particle_Size_j = pow(P[j].Mass / CellP[j].Density, 1.0/NUMDIMS) * All.cf_atime; /* physical; from the cell volume, as Particle_Size_i, so pair quantities are the same from either cell */

                /* --------------------------------------------------------------------------------- */
                /* sound speed, relative velocity, and signal velocity computation */
                kernel.sound_j = CellP[j].effective_soundspeed();
                kernel.vsig = kernel.sound_i + kernel.sound_j;
#ifdef COSMIC_RAY_FLUID
                double CosmicRayPressure_j[N_CR_PARTICLE_BINS]; for(k=0;k<N_CR_PARTICLE_BINS;k++) {CosmicRayPressure_j[k] = Get_Gas_CosmicRayPressure(j, k, CellP);} /* compute this for use below */
                //double Streaming_Loss_Term = 0; // alternative evaluation of streaming+diffusion losses: still experimental //
#endif
#ifdef MAGNETIC
                Vec3<double> BPred_j = CellP[j].Bfield(); /* defined j b-field in appropriate units for everything */
                NGB_SHEARBOX_BOUNDARY_BCORR_(local.Pos,P[j].Pos,BPred_j,-1); /* in a shearing box, wrap magnetic fields for shearing boxes if needed [literally does nothing if not shearing box here] */
#ifdef DIVBCLEANING_DEDNER
                double PhiPred_j = Get_Gas_PhiField(j); /* define j phi-field in appropriate units */
#endif
                kernel.b2_j = BPred_j.norm_sq();
                kernel.alfven2_j = kernel.b2_j * fac_magnetic_pressure / CellP[j].Density;
                kernel.alfven2_j = DMIN(kernel.alfven2_j, 1000. * kernel.sound_j*kernel.sound_j);
                double vcsa2_j = kernel.sound_j*kernel.sound_j + kernel.alfven2_j;
                double Bpro2_j = dot(BPred_j, kernel.dp) / kernel.r;
                Bpro2_j *= Bpro2_j;
                double magneticspeed_j = sqrt(0.5 * (vcsa2_j + sqrt(DMAX((vcsa2_j*vcsa2_j -
                        4 * kernel.sound_j*kernel.sound_j * Bpro2_j*fac_magnetic_pressure/CellP[j].Density), 0))));
                double Bpro2_i = dot(local.BPred, kernel.dp) / kernel.r;
                Bpro2_i *= Bpro2_i;
                double magneticspeed_i = sqrt(0.5 * (vcsa2_i + sqrt(DMAX((vcsa2_i*vcsa2_i -
                        4 * kernel.sound_i*kernel.sound_i * Bpro2_i*fac_magnetic_pressure/local.Density), 0))));
                kernel.vsig = magneticspeed_i + magneticspeed_j;
                Bpro2_i /= kernel.b2_i; Bpro2_j /= kernel.b2_j;
#endif
                kernel.vdotr2 = dot(kernel.dp, kernel.dv);
                // hubble-flow correction: need in -code- units, hence extra a2 appearing here //
                if(All.ComovingIntegrationOn) {kernel.vdotr2 += All.cf_hubble_a2 * r2;}
                if(kernel.vdotr2 < 0)
                {
#if defined(HYDRO_SPH) || defined(HYDRO_MESHLESS_FINITE_VOLUME)
                    kernel.vsig -= 3 * fac_mu * kernel.vdotr2 * rinv;
#else
                    kernel.vsig -= fac_mu * kernel.vdotr2 * rinv;
#endif
                }
                double vsig_j = kernel.vsig; /* the signal velocity as j sees it: equal to vsig unless the core below replaces it with a one-sided form */
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
                double KE = kernel.dv.norm_sq();
                if(KE > out.MaxKineticEnergyNgb) {out.MaxKineticEnergyNgb = KE;}
                if(j_is_active_for_fluxes) {if(KE > CellP[j].MaxKineticEnergyNgb) CellP[j].MaxKineticEnergyNgb = KE;}
#endif
#ifdef TURB_DIFF_METALS
                double mdot_estimated = 0;
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
                double tensile_correction_factor = get_negative_pressure_tensilecorrfac(kernel.r, kernel.h_i, kernel.h_j);
#endif
#if defined(EOS_ELASTIC) && !defined(HYDRO_SPH)
                Vec3<double> face_velocity_jump = {}; /* velocity jump (i minus j) between the reconstructed face states, for the elastic face dissipation */
#endif
                
                /* --------------------------------------------------------------------------------- */
                /* calculate the kernel functions (centered on both 'i' and 'j') */
                if(kernel.r < kernel.h_i)
                {
                    u = kernel.r * hinv_i;
                    kernel_main(u, hinv3_i, hinv4_i, &kernel.wk_i, &kernel.dwk_i, kernel_mode);
                }
                else
                {
                    kernel.dwk_i = 0;
                    kernel.wk_i = 0;
                }
                if(kernel.r < kernel.h_j)
                {
                    kernel_hinv(kernel.h_j, &hinv_j, &hinv3_j, &hinv4_j);
                    u = kernel.r * hinv_j;
                    kernel_main(u, hinv3_j, hinv4_j, &kernel.wk_j, &kernel.dwk_j, kernel_mode);
                }
                else
                {
                    kernel.dwk_j = 0;
                    kernel.wk_j = 0;
                }

                /* --------------------------------------------------------------------------------- */
                /* with the overhead numbers above calculated, we now 'feed into' the "core"
                    hydro computation (SPH, meshless godunov, etc -- doesn't matter, should all take the same inputs)
                    the core code is -inserted- here from the appropriate .h file, depending on the mode
                    the code has been compiled in */
                /* --------------------------------------------------------------------------------- */
#ifdef HYDRO_SPH
#include "hydro_core_sph.h"
#else
#include "hydro_core_meshless.h"
#endif

#ifdef FREEZE_HYDRO
                memset(&Fluxes, 0, sizeof(struct Conserved_var_Riemann));
#endif




                /* the following macros are useful for all the diffusion operations below: this is the diffusion term associated
                    with the HLL reimann problem solution. This adds numerical diffusion (albeit limited to the magnitude of the
                    physical diffusion coefficients), but stabilizes the relevant equations */
#ifdef HYDRO_SPH
                face_vel_i = dot(local.Vel, kernel.dp) / (kernel.r * All.cf_atime);
                face_vel_j = dot(VelPred_j, kernel.dp) / (kernel.r * All.cf_atime);
                // SPH: use the sph 'effective areas' oriented along the lines between particles and direct-difference gradients
                Face_Area_Norm = local.Mass * P[j].Mass * fabs(kernel.dwk_i+kernel.dwk_j) / (local.Density * CellP[j].Density) * All.cf_atime*All.cf_atime;
                Face_Area_Vec = kernel.dp * (Face_Area_Norm / kernel.r);
#endif

#ifdef MAGNETIC
                Vec3<double> bhat = 0.5 * (local.BPred + BPred_j) * All.cf_a2inv;
                double bhat_mag = bhat.norm_sq();
                if(bhat_mag>0) {bhat_mag=sqrt(bhat_mag); bhat /= bhat_mag;}
                v_hll = 0.5*fabs(face_vel_i-face_vel_j) + DMAX(magneticspeed_i,magneticspeed_j);
#define B_dot_grad_weights(grad_i,grad_j) {if(bhat_mag<=0) {b_hll=1;} else {double q_tmp_sum=0,b_tmp_sum=0; for(k=0;k<3;k++) {\
                                           double q_tmp=0.5*(grad_i[k]+grad_j[k]); q_tmp_sum+=q_tmp*q_tmp; b_tmp_sum+=bhat[k]*q_tmp;}\
                                           if((b_tmp_sum!=0)&&(q_tmp_sum>0)) {b_hll=fabs(b_tmp_sum)/sqrt(q_tmp_sum); b_hll*=b_hll;} else {b_hll=0;}}}
#define HLL_DIFFUSION_COMPROMISE_FACTOR 1.1
#else
                v_hll = 0.5*fabs(face_vel_i-face_vel_j) + DMAX(kernel.sound_i,kernel.sound_j);
#define B_dot_grad_weights(grad_i,grad_j) {b_hll=1;}
#define HLL_DIFFUSION_COMPROMISE_FACTOR 1.5
#endif
#define HLL_correction(ui,uj,wt,kappa) (k_hll = v_hll * (wt) * kernel.r * All.cf_atime / fabs(kappa),\
                                        k_hll = (0.2 + k_hll) / (0.2 + k_hll + k_hll*k_hll),\
                                        -1.0*k_hll*Face_Area_Norm*v_hll*((ui)-(uj)))
#if !defined(MAGNETIC) || defined(GALSF) || defined(COOLING) || defined(SINK_PARTICLES)
#define HLL_DIFFUSION_OVERSHOOT_FACTOR  0.005
#else
#define HLL_DIFFUSION_OVERSHOOT_FACTOR  1.0
#endif

#ifdef EOS_ELASTIC
#include "../solids/elastic_stress_tensor_force.h"
#endif

#ifdef MHD_NON_IDEAL
#include "nonideal_mhd.h"
#endif

#ifdef CONDUCTION
#include "conduction.h"
#endif

#ifdef VISCOSITY
#include "viscosity.h"
#endif

#ifdef TURB_DIFFUSION
#include "../turb/turbulent_diffusion.h"
#endif

#ifdef CHIMES_TURB_DIFF_IONS
#include "../turb/chimes_turbulent_ion_diffusion.h"
#endif

#ifdef COSMIC_RAY_FLUID
#include "../eos/cosmic_ray_fluid/cosmic_ray_diffusion.h"
#endif

#ifdef RT_SOLVER_EXPLICIT
#if defined(RT_EVOLVE_INTENSITIES)
#include "../radiation/rt_direct_ray_transport.h"
#else
#include "../radiation/rt_diffusion_explicit.h"
#endif
#endif


                /* --------------------------------------------------------------------------------- */
                /* now we will actually assign the hydro variables for the evolution step */
                /* --------------------------------------------------------------------------------- */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                double dmass_holder = Fluxes.rho * dt_hydrostep_i, dmass_limiter;
                if(dmass_holder > 0) {dmass_limiter=P[j].Mass;} else {dmass_limiter=local.Mass;}
                dmass_limiter *= 0.1;
                double mass_flux_accepted = Fluxes.rho; /* the part of this pair's mass flux that this evaluation transfers (to both cells) */
                if(fabs(dmass_holder) > dmass_limiter) {mass_flux_accepted *= dmass_limiter / fabs(dmass_holder); dmass_holder *= dmass_limiter / fabs(dmass_holder);}
                if(local.dt_hydrostep_i > dt_hydrostep_j) {mass_flux_accepted = 0;} /* j transfers it */
                if((local.dt_hydrostep_i < dt_hydrostep_j) || (local.dt_hydrostep_i==dt_hydrostep_j && j_is_active_for_fluxes==1)) {
                    out.dMass += FluxCorrectionFactor_to_i * dmass_holder;
                    #pragma omp atomic
                    CellP[j].dMass -= FluxCorrectionFactor_to_j * dmass_holder; // here to ensure machine-accurate conservation with different timesteps we need to set this: careful to be thread-safe
                }
                if(local.dt_hydrostep_i==dt_hydrostep_j && j_is_active_for_fluxes==0) {
                    mass_flux_accepted *= 0.5; /* j transfers the other half */
                    out.dMass += FluxCorrectionFactor_to_i * 0.5*dmass_holder;
                    #pragma omp atomic
                    CellP[j].dMass -= FluxCorrectionFactor_to_j * 0.5*dmass_holder; // here to ensure machine-accurate conservation with different timesteps we need to set this: careful to be thread-safe
                }
                 /* this gets subtracted here to ensure the exchange is exact */
                out.DtMass += FluxCorrectionFactor_to_i * Fluxes.rho;
                /* mass dm moved from x_j to x_i changes the potential energy by -dm g.(x_i-x_j): the thermal energy of the cell that
                   transfers it repays that, so the pair's total energy is conserved (normalised per unit mass in hydro_toplevel) */
                out.GravWorkTerm += kernel.dp * (FluxCorrectionFactor_to_i * mass_flux_accepted);
#ifdef METALS   /* if we have mass fluxes, we need to have metal fluxes if we're using them (or any other passive scalars) */
                if(Fluxes.rho > 0) {for(k=0;k<NUM_METAL_SPECIES;k++) {out.Dyield[k] += FluxCorrectionFactor_to_i * (P[j].Metallicity[k] - local.Metallicity[k]) * dmass_holder;}}
#endif
#ifdef ORIGIN_LABELS_MFV_ADVECTION /* the labels with the same flux as the metals (STL-511) */
                if(Fluxes.rho > 0) {for(k=0;k<N_METAL_ORIGIN_SLOTS;k++) {out.DMetalFrom[k] += FluxCorrectionFactor_to_i * (CellP[j].MetalMassFrom[k] - local.MetalMassFrom[k]) * dmass_holder;}}
#endif
#endif
                out.Acc += FluxCorrectionFactor_to_i * Fluxes.v;
                out.DtInternalEnergy += FluxCorrectionFactor_to_i * Fluxes.p;
#ifdef MAGNETIC
#ifndef HYDRO_SPH
                out.Face_Area += Face_Area_Vec;
#endif
#ifndef FREEZE_HYDRO
                out.DtB += FluxCorrectionFactor_to_i * Fluxes.B;
                out.divB += Fluxes.B_normal_corrected;
#if defined(DIVBCLEANING_DEDNER) && defined(HYDRO_MESHLESS_FINITE_VOLUME) // mass-based phi-flux
                out.DtPhi += FluxCorrectionFactor_to_i * Fluxes.phi;
#endif
#ifdef HYDRO_SPH
                out.DtInternalEnergy += FluxCorrectionFactor_to_i * dot(magfluxv, local.Vel) / All.cf_atime;
                out.DtInternalEnergy += FluxCorrectionFactor_to_i * resistivity_heatflux;
#else
                double wt_face_sum = Face_Area_Norm * (-face_area_dot_vel+face_vel_i);
                out.DtInternalEnergy += FluxCorrectionFactor_to_i * 0.5 * kernel.b2_i*All.cf_a2inv*All.cf_a2inv * wt_face_sum;
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
                out.DtE_MHDLedger[4] += FluxCorrectionFactor_to_i * 0.5 * kernel.b2_i*All.cf_a2inv*All.cf_a2inv * wt_face_sum;
#endif
#if defined(MHD_CONSERVE_ENERGY_ON_KERNEL_VOLUME_CHANGE) || defined(MHD_RESCALE_B_TO_BOOKED_MAGNETIC_ENERGY)
                out.DtEB_facevol += FluxCorrectionFactor_to_i * 0.5 * kernel.b2_i*All.cf_a2inv*All.cf_a2inv * wt_face_sum;
#endif
#ifdef DIVBCLEANING_DEDNER
                for(k=0; k<3; k++)
                {
                    out.DtB_PhiCorr[k] += FluxCorrectionFactor_to_i * Riemann_out.phi_normal_db * Face_Area_Vec[k];
                    out.DtB[k] += FluxCorrectionFactor_to_i * Riemann_out.phi_normal_mean * Face_Area_Vec[k];
                    out.DtInternalEnergy += FluxCorrectionFactor_to_i * Riemann_out.phi_normal_mean * Face_Area_Vec[k] * local.BPred[k]*All.cf_a2inv;
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
                    out.DtE_MHDLedger[1] += FluxCorrectionFactor_to_i * Riemann_out.phi_normal_mean * Face_Area_Vec[k] * local.BPred[k]*All.cf_a2inv;
#endif
                }
#endif
#ifdef MHD_NON_IDEAL
                out.DtInternalEnergy += FluxCorrectionFactor_to_i * dot(local.BPred, bflux_from_nonideal_effects) * All.cf_a2inv;
#endif
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
                /* outward area of i is -Face_Area_Vec: -V grad psi = -sum S (psi_i+psi_j)/2 (symmetric), V div.B = sum S.(B_j-B_i)/2 (difference) */
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH_SYMMETRIC_DIVB
                /* TP12 sec. 4.2.2 pair: V div.B = sum S.(B_i+B_j)/2 (symmetric, the form in the MFM Powell term), -V grad psi = sum S (psi_i-psi_j)/2 (difference), same sign on i and j */
                Vec3<double> dB_psicons = Face_Area_Vec * (-0.5 * (local.PsiCons - Get_Gas_Psi_Conservative(j)));
                double divb_diff_ij = -0.5 * dot(Face_Area_Vec, BPred_j + local.BPred) * All.cf_a2inv;
#else
                Vec3<double> dB_psicons = Face_Area_Vec * (0.5 * (local.PsiCons + Get_Gas_Psi_Conservative(j)));
                double divb_diff_ij = -0.5 * dot(Face_Area_Vec, BPred_j - local.BPred) * All.cf_a2inv;
#endif
                out.DtB_PsiCons += dB_psicons * FluxCorrectionFactor_to_i;
                out.DivBDiff += divb_diff_ij;
#endif
#endif
#endif
#endif // magnetic //

#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
                { /* the pair's exchanged fluxes: summed into both cells' rates as before, and recorded for j's exact share */
                    Vec3<double> pf_B = {}, pf_Bded = {};
#if defined(MAGNETIC) && !defined(FREEZE_HYDRO)
#ifdef DIVBCLEANING_DEDNER
                    pf_Bded = Face_Area_Vec * (Riemann_out.phi_normal_mean + Riemann_out.phi_normal_db); /* mean-phi and correction face terms: u gets B.dB back for both */
#endif
                    pf_B = Fluxes.B + pf_Bded;
#endif
                    out.PairFluxSumMom += Fluxes.v; out.PairFluxSumEgy += Fluxes.p;
#ifdef MAGNETIC
                    out.PairFluxSumB += pf_B; out.PairFluxSumBded += pf_Bded;
#endif
                    if(j_is_active_for_fluxes)
                    {
                        CellP[j].PairFluxSumMom -= Fluxes.v; CellP[j].PairFluxSumEgy -= Fluxes.p;
#ifdef MAGNETIC
                        CellP[j].PairFluxSumB -= pf_B; CellP[j].PairFluxSumBded -= pf_Bded;
#endif
                        if(dt_hydrostep_i < dt_hydrostep_j) /* cross-bin: i delivers this flux to j as impulses until j's next step */
                        {
                            CellP[j].PairFluxRecvMom -= Fluxes.v; CellP[j].PairFluxRecvEgy -= Fluxes.p;
#ifdef MAGNETIC
                            CellP[j].PairFluxRecvB -= pf_B; CellP[j].PairFluxRecvBded -= pf_Bded;
#endif
                        }
                    }
                    pairflux_record_add(j, j_is_active_for_fluxes, (dt_hydrostep_i < dt_hydrostep_j), local.PairFluxTask, local.PairFluxIndex, local.PairFluxS, local.PairFluxTi, -1.*Fluxes.v, -Fluxes.p, -1.*pf_B, -1.*pf_Bded);
                }
#endif
                /* if this is particle j's active timestep, you should sent them the time-derivative information as well, for their subsequent drift operations */
                if(j_is_active_for_fluxes)
                {
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                    CellP[j].DtMass -= FluxCorrectionFactor_to_j * Fluxes.rho; /* GravWorkTerm: i repays the whole transfer it made above */
#ifdef METALS       /* if we have mass fluxes, we need to have metal fluxes if we're using them (or any other passive scalars) */
#ifdef MFV_METAL_FLUX_ALL_SPECIES_TO_RECEIVER
                    if(Fluxes.rho < 0) {for(k=0;k<NUM_METAL_SPECIES;k++) { /* every species, accumulated (STL-513: the line below writes only the slot k left by the last loop, k = 3, and overwrites) */
                        #pragma omp atomic
                        CellP[j].Dyield[k] += FluxCorrectionFactor_to_j * (P[j].Metallicity[k] - local.Metallicity[k]) * dmass_holder;}}
#else
                    if(Fluxes.rho < 0) {CellP[j].Dyield[k] = FluxCorrectionFactor_to_j * (P[j].Metallicity[k] - local.Metallicity[k]) * dmass_holder;}
#endif
#endif
#ifdef ORIGIN_LABELS_MFV_ADVECTION
                    if(Fluxes.rho < 0) {for(k=0;k<N_METAL_ORIGIN_SLOTS;k++) {
                        #pragma omp atomic
                        CellP[j].DMetalFrom[k] += FluxCorrectionFactor_to_j * (CellP[j].MetalMassFrom[k] - local.MetalMassFrom[k]) * dmass_holder;}}
#endif
#endif
                    CellP[j].HydroAccel -= FluxCorrectionFactor_to_j * Fluxes.v;
                    CellP[j].DtInternalEnergy -= FluxCorrectionFactor_to_j * Fluxes.p;
#ifdef MAGNETIC
#ifndef HYDRO_SPH
                    CellP[j].Face_Area -= Face_Area_Vec;
#endif
#ifndef FREEZE_HYDRO
                    CellP[j].DtB -= FluxCorrectionFactor_to_j * Fluxes.B;
                    CellP[j].divB -= Fluxes.B_normal_corrected;
#if defined(DIVBCLEANING_DEDNER) && defined(HYDRO_MESHLESS_FINITE_VOLUME) // mass-based phi-flux
                    CellP[j].DtPhi -= FluxCorrectionFactor_to_j * Fluxes.phi;
#endif
#ifdef HYDRO_SPH
                    CellP[j].DtInternalEnergy -= FluxCorrectionFactor_to_j * dot(magfluxv, VelPred_j) / All.cf_atime;
                    CellP[j].DtInternalEnergy += FluxCorrectionFactor_to_j * resistivity_heatflux;
#else
                    double wt_face_sum = Face_Area_Norm * (-face_area_dot_vel+face_vel_j);
                    CellP[j].DtInternalEnergy -= FluxCorrectionFactor_to_j * 0.5 * kernel.b2_j*All.cf_a2inv*All.cf_a2inv * wt_face_sum;
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
                    CellP[j].DtE_MHDLedger[4] -= FluxCorrectionFactor_to_j * 0.5 * kernel.b2_j*All.cf_a2inv*All.cf_a2inv * wt_face_sum;
#endif
#if defined(MHD_CONSERVE_ENERGY_ON_KERNEL_VOLUME_CHANGE) || defined(MHD_RESCALE_B_TO_BOOKED_MAGNETIC_ENERGY)
                    CellP[j].DtEB_facevol -= FluxCorrectionFactor_to_j * 0.5 * kernel.b2_j*All.cf_a2inv*All.cf_a2inv * wt_face_sum;
#endif
#ifdef DIVBCLEANING_DEDNER
                    for(k=0; k<3; k++)
                    {
                        CellP[j].DtB_PhiCorr[k] -= FluxCorrectionFactor_to_j * Riemann_out.phi_normal_db * Face_Area_Vec[k];
                        CellP[j].DtB[k] -= FluxCorrectionFactor_to_j * Riemann_out.phi_normal_mean * Face_Area_Vec[k];
                        CellP[j].DtInternalEnergy -= FluxCorrectionFactor_to_j * Riemann_out.phi_normal_mean * Face_Area_Vec[k] * BPred_j[k]*All.cf_a2inv;
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
                        CellP[j].DtE_MHDLedger[1] -= FluxCorrectionFactor_to_j * Riemann_out.phi_normal_mean * Face_Area_Vec[k] * BPred_j[k]*All.cf_a2inv;
#endif
                    }
#endif
#ifdef MHD_NON_IDEAL
                    CellP[j].DtInternalEnergy -= FluxCorrectionFactor_to_j * dot(BPred_j, bflux_from_nonideal_effects) * All.cf_a2inv;
#endif
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH_SYMMETRIC_DIVB
                    CellP[j].DtB_PsiCons += dB_psicons * FluxCorrectionFactor_to_j;
                    CellP[j].DivBDiff -= divb_diff_ij;
#else
                    CellP[j].DtB_PsiCons -= dB_psicons * FluxCorrectionFactor_to_j;
                    CellP[j].DivBDiff += divb_diff_ij;
#endif
#endif
#endif
#endif
#endif // magnetic //
                } // j_is_active_for_fluxes


                /* --------------------------------------------------------------------------------- */
                /* don't forget to save the signal velocity for time-stepping! */
                /* --------------------------------------------------------------------------------- */
                if(kernel.vsig > out.MaxSignalVel) {out.MaxSignalVel = kernel.vsig;}
                if(j_is_active_for_fluxes) {if(vsig_j > CellP[j].MaxSignalVel) CellP[j].MaxSignalVel = vsig_j;}
#ifdef WAKEUP
                if(!(TimeBinActive[P[j].TimeBin]))
                {
#ifdef HYDRO_TIMESTEP_FROM_PAIR_FORCE
                    int pf_wake = 0;
                    { /* this pair's push over half of j's step would change j's kinetic energy by more than a fraction of its u */
                        double a_pf = Fluxes.v.norm() / P[j].Mass, dt_half = 0.5 * dt_hydrostep_j;
                        if(0.5 * a_pf*a_pf * dt_half*dt_half > HYDRO_PAIR_FORCE_DT_ETA * CellP[j].InternalEnergyPred) {pf_wake = 1;}
                    }
                    if(kernel.vsig > WAKEUP*CellP[j].MaxSignalVel || pf_wake) {
#else
                    if(kernel.vsig > WAKEUP*CellP[j].MaxSignalVel) {
#endif
#ifdef WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP
                        short int wakeup_pending_j; /* a merge, split or feedback request (-1, -2) stays when woken cells go to the highest active bin (WakeupTargetBin 2): its own-timestep wake is capped there, so it is never the weaker one. With the waker's bin as target (0, 1) this request replaces it as before */
                        #pragma omp atomic read
                        wakeup_pending_j = P[j].wakeup;
                        if(All.WakeupTargetBin != 2 || (wakeup_pending_j != -1 && wakeup_pending_j != -2))
#endif
                        {
                        #pragma omp atomic write
                        P[j].wakeup = (short int)(local.TimeBin + 1);
                        }
                        #pragma omp atomic write
                        NeedToWakeupParticles_local = 1;
                        wakeup_list_note(j);
                    }
                }
#endif


            } // for(n = 0; n < numngb; n++) //
        } // while(startnode >= 0) //
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                startnode = DATAGET_NAME[target].NodeList[listindex];
                if(startnode >= 0) {startnode = Nodes[startnode].u.d.nextnode;}	/* open it */
            }
        } // if(mode == 1) //
    } // while(startnode >= 0) //

    /* Now collect the result at the right place */
    if(mode == 0) {out2particle_hydra(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;}
    return 0;
}
