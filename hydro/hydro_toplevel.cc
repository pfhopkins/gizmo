#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_eigen.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#ifdef SGCHEM
#include "../cooling/sgchem/sgchem_network.h"
#endif
#include "../mesh/kernel.h"

/*! \file hydro_toplevel.c
 *  \brief This contains the "primary" hydro loop, where the hydro fluxes are computed.
 */
/*
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */


/* some very useful notes on the hydro variables in comoving integrations:

 v_code = a * v_peculiar/physical (canonical momentum)
 r_code = r_physical / a (comoving coordinates)
 m_code = m_physical
 rho_code = rho_physical * a^3 (from length/mass scaling)
 InternalEnergy_code = InternalEnergy_physical
 Pressure_code = InternalEnergy_code * rho_code * (gamma-1) = Pressure_physical * a^3
 B_code = a*a * B_physical (comoving magnetic fields)
 Phi_code = B_code*v_code = a^3 * Phi_physical (damping field for Dedner divergence cleaning)
    (note: spec egy of phi field is: phi*phi/(2*mu0*rho*ch*ch); compare Bfield is B*B/(mu0*rho);
    so [phi]~[B]*[ch], where ch is the signal velocity used in the damping equation);
 -- Time derivatives (rate of change from hydro forces) here are all
        assumed to end up in *physical* units ---
 HydroAccel, dMomentum are assumed to end up in *physical* units
    (note, this is different from GADGET's convention, where
     HydroAccel is in units of (Pcode/rhocode)/rcode)
 DtInternalEnergy and dInternalEnergy are assumed to end up in *physical* units
 DtMass and dMass are assumed to end up in *physical* units

 -----------------------------------------

 // All.cf_atime = a = 1/(1+z), the cosmological scale factor //
 All.cf_atime = All.Time;
 // All.cf_a2inv is just handy //
 All.cf_a2inv = 1 / (All.Time * All.Time);
 // All.cf_a3inv * Density_code = Density_physical //
 All.cf_a3inv = 1 / (All.Time * All.Time * All.Time);
 // time units: proper time dt_phys = 1/hubble_function(a) * dz/(1+z) = dlna / hubble_function(a)
 code time unit in comoving is dlna, so dt_phys = dt_code / All.cf_hubble_a   //
 All.cf_hubble_a = hubble_function(All.Time); // hubble_function(a) = H(a) = H(z) //
 // dt_code * v_code/r_code = All.cf_hubble_a2 * dt_phys * v_phys/r_phys //
 All.cf_hubble_a2 = All.Time * All.Time * hubble_function(All.Time);

 -----------------------------------------
 A REMINDER ABOUT GIZMO/GADGET VELOCITY UNITS:: (from Volker)

 The IC file should contain the *peculiar* velocity divided by sqrt(a),
 not the *physical* velocity. Let "x" denote comoving
 coordinates and "r=a*x" physical coordinates. Then I call

 comoving velocity: dx/dt
 physical velocity: dr/dt = H(a)*r + a*dx/dt
 peculiar velocity: v = a * dx/dt

 The physical velocity is hence the peculiar velocity plus the Hubble flow.

 The internal velocity variable is not given by dx/d(ln a). Rather, it is given by
 the canonical momentum p = a^2 * dx/dt.
 The IC-file and snapshot files of gadget/GIZMO don't
 contain the variable "p" directly because of historical reasons.
 Instead, they contain the velocity variable
 u = v/sqrt(a) = sqrt(a) * dx/dt = p / a^(3/2), which is just what the
 manual says. (The conversion between u and p is done on the fly when
 reading or writing snapshot files.)

 Also note that d(ln a)/dt is equal to the
 Hubble rate, i.e.: d(ln a)/dt = H(a) = H_0 * sqrt(omega_m/a^3 + omega_v
 + (1 - omega_m - omega_v)/a^2).

 Best wishes,
 Volker

 -----------------------------------------
*/


static double fac_mu, fac_vsic_fix;
#ifdef MAGNETIC
static double fac_magnetic_pressure;
#endif


/* --------------------------------------------------------------------------------- */
/* define the kernel structure -- purely for handy purposes to clean up notation */
/* --------------------------------------------------------------------------------- */
/* structure to hold fluxes being passed from the hydro sub-routine */
struct Conserved_var_Riemann
{
    MyDouble rho;
    MyDouble p;
    Vec3<MyDouble> v;
    MyDouble u;
    MyDouble cs;
#ifdef MAGNETIC
    Vec3<MyDouble> B;
    MyDouble B_normal_corrected;
#ifdef DIVBCLEANING_DEDNER
    MyDouble phi;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
    MyDouble CosmicRayPressure[N_CR_PARTICLE_BINS];
    MyDouble CosmicRayFlux[N_CR_PARTICLE_BINS][3];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    MyDouble CosmicRayAlfvenEnergy[N_CR_PARTICLE_BINS][2];
#endif
#endif
};


struct kernel_hydra
{
    Vec3<double> dp;
    double r, vsig, sound_i, sound_j;
    Vec3<double> dv; double vdotr2;
    double wk_i, wk_j, dwk_i, dwk_j;
    double h_i, h_j, dwk_ij, rho_ij_inv;
    double spec_egy_u_i;
#ifdef HYDRO_SPH
    double p_over_rho2_i;
#endif
#ifdef MAGNETIC
    double b2_i, b2_j;
    double alfven2_i, alfven2_j;
#ifdef HYDRO_SPH
    double mf_i, mf_j;
#endif
#endif // MAGNETIC //
};
#ifndef HYDRO_SPH
#include "reimann.h"
#endif


/* ok here we define some important variables for our generic communication
    and flux-exchange structures. these can be changed, and vary across the code, but need to be set! */

#define CORE_FUNCTION_NAME hydro_force_evaluate /* name of the 'core' function doing the actual inter-neighbor operations. this MUST be defined somewhere as "int CORE_FUNCTION_NAME(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)" */
#define INPUTFUNCTION_NAME particle2in_hydra    /* name of the function which loads the element data needed (for e.g. broadcast to other processors, neighbor search) */
#define OUTPUTFUNCTION_NAME out2particle_hydra  /* name of the function which takes the data returned from other processors and combines it back to the original elements */
#define CONDITIONFUNCTION_FOR_EVALUATION if((P[i].Type==0)&&(P[i].Mass>0)) /* function for which elements will be 'active' and allowed to undergo operations. can be a function call, e.g. 'density_is_active(i)', or a direct function call like 'if(P[i].Mass>0)' */
#include "../system/code_block_xchange_initialize.h" /* pre-define all the ALL_CAPS variables we will use below, so their naming conventions are consistent and they compile together, as well as defining some of the function calls needed */




/* --------------------------------------------------------------------------------- */
/* inputs to the routine: put here what's needed to do the calculation! */
/* --------------------------------------------------------------------------------- */
struct INPUT_STRUCT_NAME
{
    /* basic hydro variables */
    Vec3<MyDouble> Pos;
    Vec3<MyFloat> Vel;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    Vec3<MyFloat> ParticleVel;
#endif
    MyFloat KernelRadius;
    MyFloat Mass;
    MyFloat Density;
    MyFloat Pressure;
    MyCommFloat ConditionNumber;
    MyCommFloat FaceClosureError;
    MyFloat InternalEnergyPred;
    MyFloat SoundSpeed;
    MyFloat dt_hydrostep_i;
    MyCommFloat DrkernNgbFactor;
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    long long PairFluxS, PairFluxTi; /* start and length of the step that ends now (integer time) */
    int PairFluxTask, PairFluxIndex; /* home rank and index: corrections and the opening weight go there */
#endif
#ifdef EOS_ANEOS
    MyFloat Temperature; /* orders the two sides of a face in the MFM entropic energy switch */
#endif
#ifdef HYDRO_SPH
    MyFloat DrkernHydroSumFactor;
    MyFloat alpha;
#endif
    
    /* matrix of the conserved variable gradients: rho, u, vx, vy, vz */
    struct
    {
        Vec3<MyCommFloat> Density;
        Vec3<MyCommFloat> Pressure;
        Mat3<MyCommFloat> Velocity;
#ifdef MAGNETIC
        Mat3<MyCommFloat> B;
#ifdef DIVBCLEANING_DEDNER
        Vec3<MyCommFloat> Phi;
#endif
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
        Vec3<MyCommFloat> Metallicity[NUM_METAL_SPECIES];
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
        Vec3<MyCommFloat> InternalEnergy;
#endif
#ifdef DOGRAD_SOUNDSPEED
        Vec3<MyCommFloat> SoundSpeed;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        Vec3<MyCommFloat> Rad_E_gamma_ET[N_RT_FREQ_BINS];
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
        MyCommFloat Rad_E_gamma_Grad[N_RT_FREQ_BINS][3];
        MyCommFloat Rad_Flux_Grad[N_RT_FREQ_BINS][3][3];
#endif
    } Gradients;
    SymmetricTensor2<MyDouble> NV_T;
    
#if defined(KERNEL_CRK_FACES)
    MyFloat Tensor_CRK_Face_Corrections[16];
#endif
#ifdef HYDRO_PRESSURE_SPH
    MyFloat EgyWtRho;
#endif
    
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    MyFloat Metallicity[NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION];
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    int TD_NumPairs;
#ifdef GALSF_RESOLVEDISM_FB
    MyFloat MetalMassFrom[N_METAL_ORIGIN_SLOTS];
#endif
#endif
    
#ifdef CHIMES_TURB_DIFF_IONS
    MyDouble ChimesNIons[CHIMES_TOTSIZE];
#endif
    
#ifdef RT_SOLVER_EXPLICIT
    MyDouble Rad_E_gamma[N_RT_FREQ_BINS];
    MyCommFloat Rad_Kappa[N_RT_FREQ_BINS];
    MyCommFloat RT_DiffusionCoeff[N_RT_FREQ_BINS];
#if (defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)) || defined(HYDRO_SPH)
    SymmetricTensor2<MyCommFloat> ET[N_RT_FREQ_BINS];
#endif
#ifdef RT_EVOLVE_FLUX
    Vec3<MyDouble> Rad_Flux[N_RT_FREQ_BINS];
#endif
#ifdef RT_INFRARED
    MyDouble Radiation_Temperature;
#endif
#if defined(RT_EVOLVE_INTENSITIES)
    MyDouble Rad_Intensity_Pred[N_RT_FREQ_BINS][N_RT_INTENSITY_BINS];
#endif
#endif
    
#ifdef TURB_DIFFUSION
    MyCommFloat TD_DiffCoeff;
#endif
    
#ifdef CONDUCTION
    MyCommFloat Kappa_Conduction;
#endif
    
#ifdef MHD_NON_IDEAL
    MyFloat Eta_MHD_OhmicResistivity_Coeff;
    MyFloat Eta_MHD_HallEffect_Coeff;
    MyFloat Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
    
#ifdef VISCOSITY
    MyCommFloat Eta_ShearViscosity;
    MyCommFloat Zeta_BulkViscosity;
#endif
    
#ifdef MAGNETIC
    Vec3<MyFloat> BPred;
#if defined(SPH_TP12_ARTIFICIAL_RESISTIVITY)
    MyFloat Balpha;
#endif
#ifdef DIVBCLEANING_DEDNER
    MyFloat PhiPred;
#endif
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
    MyDouble PsiCons;
#endif
#ifdef MHD_MODIFIED_GRADIENT
    MyFloat MG_cgcoeff;
#endif
#endif // MAGNETIC //
    
#ifdef COSMIC_RAY_FLUID
    MyDouble CosmicRayPressure[N_CR_PARTICLE_BINS];
    MyDouble CosmicRayDiffusionCoeff[N_CR_PARTICLE_BINS];
    Vec3<MyDouble> CosmicRayFlux[N_CR_PARTICLE_BINS];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    MyDouble CosmicRayAlfvenEnergy[N_CR_PARTICLE_BINS][2];
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
    MyDouble CR_number_to_energy_ratio[N_CR_PARTICLE_BINS];
#endif
#endif
    
#ifdef GALSF_SUBGRID_WINDS
    MyDouble DelayTime;
#endif
    
#if defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    int CompositionType;
#endif
#ifdef EOS_ELASTIC
    MyFloat Elastic_Stress_Tensor[3][3];
#endif
    
#ifdef WAKEUP
    int TimeBin;
#endif
    int NodeList[NODELISTLENGTH];
}
*DATAIN_NAME, *DATAGET_NAME;



/* --------------------------------------------------------------------------------- */
/* outputs: this is what the routine needs to return to the particles to set their final values */
/* --------------------------------------------------------------------------------- */
struct OUTPUT_STRUCT_NAME
{
    Vec3<MyDouble> Acc;
    //MyDouble dMomentum[3]; //manifest-indiv-timestep-debug//
    MyDouble DtInternalEnergy;
    //MyDouble dInternalEnergy; //manifest-indiv-timestep-debug//
    MyScratchFloat MaxSignalVel;
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    Vec3<MyDouble> PairFluxSumMom;
    MyDouble PairFluxSumEgy;
#ifdef MAGNETIC
    Vec3<MyDouble> PairFluxSumB, PairFluxSumBded;
#endif
#endif
#ifdef OUTPUT_SHOCK_MACH_NUMBER
    MyFloat MaxShockMachNumber;
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
    MyFloat MaxKineticEnergyNgb;
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    MyDouble DtMass;
    MyDouble dMass;
    Vec3<MyDouble> GravWorkTerm;
#endif

#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    MyFloat Dyield[NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION];
#endif
#if defined(METALS_EXACT_PAIRWISE_EXCHANGE) && defined(TEST_PRINT_DIFFUSION_H_CLOSURE)
    int TD_NumEvals;
#endif
#if defined(METALS_EXACT_PAIRWISE_EXCHANGE) && defined(GALSF_RESOLVEDISM_FB)
    MyFloat DMetalFrom[N_METAL_ORIGIN_SLOTS];
#endif

#ifdef CHIMES_TURB_DIFF_IONS
    MyDouble ChimesIonsYield[CHIMES_TOTSIZE];
#endif

#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
    MyFloat Dt_Rad_E_gamma[N_RT_FREQ_BINS];
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    Vec3<MyFloat> Dt_Rad_Flux[N_RT_FREQ_BINS];
#endif
#if defined(RT_INFRARED)
    MyFloat Dt_Rad_E_gamma_T_weighted_IR;
    MyFloat Dt_Rad_E_gamma_IR_inflow;
    MyFloat Dt_Rad_E_gamma_T_weighted_IR_inflow;
#endif
#ifdef RT_CONSERVATIVE_EXCHANGE
    MyFloat Dt_Rad_E_gamma_Exch[N_RT_FREQ_BINS];
    MyDouble dRad_E_gamma_Exch[N_RT_FREQ_BINS], dRad_E_gamma_Exch_Open[N_RT_FREQ_BINS];
#if defined(RT_INFRARED)
    MyFloat Dt_Rad_E_gamma_T_weighted_IR_Exch;
    MyDouble dRad_E_gamma_T_weighted_IR_Exch, dRad_E_gamma_T_weighted_IR_Exch_Open;
#endif
#endif
#ifdef RT_OPEN_BOX_BOUNDARY
#ifdef RT_CONSERVATIVE_EXCHANGE
    MyDouble dRad_E_gamma_Edge[2][N_RT_FREQ_BINS], dRad_E_gamma_Edge_Open[2][N_RT_FREQ_BINS];
#else
    MyFloat Dt_Rad_E_gamma_Edge[2][N_RT_FREQ_BINS];
#endif
#endif
#if defined(RT_EVOLVE_INTENSITIES)
    MyFloat Dt_Rad_Intensity[N_RT_FREQ_BINS][N_RT_INTENSITY_BINS];
#endif
#endif

#if defined(MAGNETIC)
    Vec3<MyDouble> Face_Area;
    Vec3<MyFloat> DtB;
    MyFloat divB;
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
    MyDouble DivBDiff;
    Vec3<MyDouble> DtB_PsiCons;
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
    MyDouble DtE_MHDLedger[5];
#endif
#if defined(MHD_CONSERVE_ENERGY_ON_KERNEL_VOLUME_CHANGE) || defined(MHD_RESCALE_B_TO_BOOKED_MAGNETIC_ENERGY)
    MyDouble DtEB_facevol;
#endif
#if defined(DIVBCLEANING_DEDNER)
#ifdef HYDRO_MESHLESS_FINITE_VOLUME // mass-based phi-flux
    MyFloat DtPhi;
#endif
    Vec3<MyFloat> DtB_PhiCorr;
#endif
#endif // MAGNETIC //

#ifdef COSMIC_RAY_FLUID
    MyDouble Face_DivVel_ForAdOps;
    MyDouble DtCosmicRayEnergy[N_CR_PARTICLE_BINS];
#if defined(CRFLUID_INJECTION_AT_SHOCKS)
    MyDouble DtCREgyNewInjectionFromShocks;
#endif
#if defined(CRFLUID_EVOLVE_SPECTRUM)
    MyDouble DtCosmicRay_Number_in_Bin[N_CR_PARTICLE_BINS];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    MyDouble DtCosmicRayAlfvenEnergy[N_CR_PARTICLE_BINS][2];
#endif
#endif

}
*DATARESULT_NAME, *DATAOUT_NAME;




/* --------------------------------------------------------------------------------- */
/* this subroutine actually loads the particle data into the structure to share between nodes */
/* --------------------------------------------------------------------------------- */
static inline void particle2in_hydra(struct INPUT_STRUCT_NAME *in, int i, int loop_iteration);
static inline void particle2in_hydra(struct INPUT_STRUCT_NAME *in, int i, int loop_iteration)
{
    int k;
    in->Pos = P[i].Pos;
    in->Vel = CellP[i].VelPred;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    in->ParticleVel = CellP[i].ParticleVel;
#endif
    in->KernelRadius = P[i].KernelRadius;
    in->Mass = P[i].Mass;
    in->Density = CellP[i].Density;
    in->Pressure = CellP[i].Pressure;
    in->InternalEnergyPred = CellP[i].InternalEnergyPred;
    in->SoundSpeed = CellP[i].effective_soundspeed();
    in->dt_hydrostep_i = get_particle_timestep_in_physical(i);
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    in->PairFluxS = (long long) P[i].Ti_begstep; in->PairFluxTi = (long long) P[i].integertime_step(); in->PairFluxTask = ThisTask; in->PairFluxIndex = i;
#endif
    in->ConditionNumber = CellP[i].ConditionNumber;
    in->FaceClosureError = CellP[i].FaceClosureError;
#ifdef MHD_CONSTRAINED_GRADIENT
    /* since it is not used elsewhere, we can use the sign of the condition number as a bit
     to conveniently indicate the status of the parent particle flag, for the constrained gradients */
    if(CellP[i].FlagForConstrainedGradients == 0) {in->ConditionNumber *= -1;}
#endif
    in->DrkernNgbFactor = P[i].DrkernNgbFactor;
#ifdef EOS_ANEOS
    in->Temperature = CellP[i].Temperature;
#endif
#ifdef HYDRO_SPH
    in->DrkernHydroSumFactor = CellP[i].DrkernHydroSumFactor;
#if defined(SPHAV_CD10_VISCOSITY_SWITCH)
    in->alpha = CellP[i].alpha_limiter * CellP[i].alpha;
#else
    in->alpha = CellP[i].alpha_limiter;
#endif
#endif
    
#ifdef HYDRO_PRESSURE_SPH
    in->EgyWtRho = CellP[i].EgyWtDensity;
#endif
#if defined(KERNEL_CRK_FACES)
    for(k=0;k<16;k++) {in->Tensor_CRK_Face_Corrections[k] = CellP[i].Tensor_CRK_Face_Corrections[k];}
#endif
    
    in->NV_T = CellP[i].NV_T;

    int j;
    /* matrix of the conserved variable gradients: rho, u, vx, vy, vz */
    in->Gradients.Density = CellP[i].Gradients.Density;
    in->Gradients.Pressure = CellP[i].Gradients.Pressure;
    in->Gradients.Velocity = CellP[i].Gradients.Velocity;
#ifdef MAGNETIC
    in->Gradients.B = CellP[i].Gradients.B;
#ifdef DIVBCLEANING_DEDNER
    in->Gradients.Phi = CellP[i].Gradients.Phi;
#endif
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
    for(j=0;j<NUM_METAL_SPECIES;j++) {in->Gradients.Metallicity[j] = CellP[i].Gradients.Metallicity[j];}
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
    in->Gradients.InternalEnergy = CellP[i].Gradients.InternalEnergy;
#endif
#ifdef DOGRAD_SOUNDSPEED
    in->Gradients.SoundSpeed = CellP[i].Gradients.SoundSpeed;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(j=0;j<N_RT_FREQ_BINS;j++) {in->Gradients.Rad_E_gamma_ET[j] = CellP[i].Gradients.Rad_E_gamma_ET[j];}
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
    for(j=0;j<N_RT_FREQ_BINS;j++) {
        int k_d; for(k_d=0;k_d<3;k_d++) {in->Gradients.Rad_E_gamma_Grad[j][k_d] = CellP[i].Gradients.Rad_E_gamma_Grad[j][k_d];}
        int j_d; for(j_d=0;j_d<3;j_d++) {int k_d2; for(k_d2=0;k_d2<3;k_d2++) {in->Gradients.Rad_Flux_Grad[j][j_d][k_d2] = CellP[i].Gradients.Rad_Flux_Grad[j][j_d][k_d2];}}
    }
#endif
    
#ifdef RT_SOLVER_EXPLICIT
    for(k=0;k<N_RT_FREQ_BINS;k++)
    {
        in->Rad_E_gamma[k] = CellP[i].Rad_E_gamma_Pred[k];
        in->Rad_Kappa[k] = CellP[i].Rad_Kappa[k];
        in->RT_DiffusionCoeff[k] = rt_diffusion_coefficient(i,k, CellP);
#if (defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)) || defined(HYDRO_SPH)
        in->ET[k] = CellP[i].ET[k];
#endif
#ifdef RT_EVOLVE_FLUX
        in->Rad_Flux[k] = CellP[i].Rad_Flux_Pred[k];
#endif
#if defined(RT_EVOLVE_INTENSITIES)
        {int k_dir; for(k_dir=0;k_dir<N_RT_INTENSITY_BINS;k_dir++) {in->Rad_Intensity_Pred[k][k_dir] = CellP[i].Rad_Intensity_Pred[k][k_dir];}}
#endif
    }
#ifdef RT_INFRARED
    in->Radiation_Temperature = CellP[i].Radiation_Temperature;
#endif
#endif
    
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    for(k=0;k<NUM_METAL_SPECIES;k++) {in->Metallicity[k] = P[i].Metallicity[k];}
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    in->TD_NumPairs = CellP[i].TD_NumPairs;
#ifdef GALSF_RESOLVEDISM_FB
    for(k=0;k<N_METAL_ORIGIN_SLOTS;k++) {in->MetalMassFrom[k] = CellP[i].MetalMassFrom[k];}
#endif
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    for(k=NUM_METAL_SPECIES;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {in->Metallicity[k] = return_ismdustchem_species_of_interest_for_diffusion_and_yields(i,k,0);}
#endif
#if defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL) || defined(GALSF_RESOLVEDISM_DUST)
    {int k_offset = NUM_METAL_SPECIES;
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    k_offset += NUM_ISMDUSTCHEM_ELEMENTS + NUM_ISMDUSTCHEM_SOURCES + NUM_ISMDUSTCHEM_SPECIES;
#endif
    /* GALSF_RESOLVEDISM_METALS_INDIVIDUAL: 27 elements live in Metallicity[]
     * (NUM_METAL_SPECIES=27 under FIRE-pattern layout) and are already packed
     * by the legacy Metallicity loop at the top of this block.  No additional
     * passive-scalar slots are needed for resolvedism elements. */
#if defined(GALSF_RESOLVEDISM_DUST)
    for(k=0;k<NUM_RESOLVEDISM_DUST;k++) {in->Metallicity[k_offset+k] = CellP[i].Dust[k];}
    k_offset += NUM_RESOLVEDISM_DUST;
#endif
#if defined(SGCHEM) && defined(TURB_DIFF_METALS)
    {/* Convert TracAbund (abundance ratios n_X/n_H) to mass fractions for
        diffusion solver: mass_frac_k = (n_k/n_H) * A_k * X_H.
        Network 5:  {H2(2), H+(1), CO(28)}
        Network 17: {H2(2), H+(1), CO(28), He+(4), He++(4), D+(2), HD(3)} */
     const double *trac_molwt = sgchem_trac_molwt;
     double X_H_pack = DMAX(particle_hydrogen_massfrac(i), 1e-10);
     for(k=0;k<TRAC_NUM;k++) {
         double mf = CellP[i].TracAbund[k] * trac_molwt[k] * X_H_pack;
         in->Metallicity[k_offset+k] = mf;
     }
     k_offset += TRAC_NUM;
#if (CHEMISTRYNETWORK == 17)
     /* D pool: free_D = total D - D_in_DP - D_in_HD (each D atom has mass 2) */
     double DP_locked_D = CellP[i].TracAbund[5] * 2.0 * X_H_pack;
     double HD_locked_D = CellP[i].TracAbund[6] * 2.0 * X_H_pack;
     in->Metallicity[k_offset+0] = DMAX(P[i].DeuteriumAbundance - DP_locked_D - HD_locked_D, 0);
     k_offset += NUM_D_DIFFUSE;
#endif
    }
#endif
    }
#endif
#endif

#ifdef CHIMES_TURB_DIFF_IONS
    for (k = 0; k < ChimesGlobalVars.totalNumberOfSpecies; k++) {in->ChimesNIons[k] = CellP[i].ChimesNIons[k]; }
#endif

#ifdef TURB_DIFFUSION
    in->TD_DiffCoeff = CellP[i].TD_DiffCoeff;
#endif

#ifdef CONDUCTION
    in->Kappa_Conduction = CellP[i].Kappa_Conduction;
#endif

#ifdef MHD_NON_IDEAL
    in->Eta_MHD_OhmicResistivity_Coeff = CellP[i].Eta_MHD_OhmicResistivity_Coeff;
    in->Eta_MHD_HallEffect_Coeff = CellP[i].Eta_MHD_HallEffect_Coeff;
    in->Eta_MHD_AmbiPolarDiffusion_Coeff = CellP[i].Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif


#ifdef VISCOSITY
    in->Eta_ShearViscosity = CellP[i].Eta_ShearViscosity;
    in->Zeta_BulkViscosity = CellP[i].Zeta_BulkViscosity;
#endif

#ifdef MAGNETIC
    in->BPred = CellP[i].Bfield();
#if defined(SPH_TP12_ARTIFICIAL_RESISTIVITY)
    in->Balpha = CellP[i].Balpha;
#endif
#ifdef DIVBCLEANING_DEDNER
    in->PhiPred = Get_Gas_PhiField(i);
#endif
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
    in->PsiCons = Get_Gas_Psi_Conservative(i);
#endif
#ifdef MHD_MODIFIED_GRADIENT
    in->MG_cgcoeff = CellP[i].MG_cgcoeff;
#endif
#endif // MAGNETIC //

#ifdef COSMIC_RAY_FLUID
    for(j=0;j<N_CR_PARTICLE_BINS;j++)
    {
        in->CosmicRayPressure[j] = Get_Gas_CosmicRayPressure(i, j, CellP);
        in->CosmicRayDiffusionCoeff[j] = CellP[i].CosmicRayDiffusionCoeff[j];
        in->CosmicRayFlux[j] = CellP[i].CosmicRayFluxPred[j];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        for(k=0;k<2;k++) {in->CosmicRayAlfvenEnergy[j][k] = CellP[i].CosmicRayAlfvenEnergyPred[j][k];}
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
        in->CR_number_to_energy_ratio[j] = CellP[i].CosmicRay_Number_in_Bin[j] / (CellP[i].CosmicRayEnergy[j] + MIN_REAL_NUMBER);
        in->CR_number_to_energy_ratio[j] *= CellP[i].Flux_Number_to_Energy_Correction_Factor[j];
#endif
    }
#endif

#if defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    in->CompositionType = CellP[i].CompositionType;
#endif
#ifdef EOS_ELASTIC
    {int k_v; for(k=0;k<3;k++) {for(k_v=0;k_v<3;k_v++) {in->Elastic_Stress_Tensor[k][k_v] = CellP[i].Elastic_Stress_Tensor_Pred[k][k_v];}}}
#endif

#ifdef GALSF_SUBGRID_WINDS
    in->DelayTime = CellP[i].DelayTime;
#endif

#ifdef WAKEUP
    in->TimeBin = P[i].TimeBin;
#endif

}



/* --------------------------------------------------------------------------------- */
/* this subroutine adds the output variables back to the particle values */
/* --------------------------------------------------------------------------------- */
static inline void out2particle_hydra(struct OUTPUT_STRUCT_NAME *out, int i, int mode, int loop_iteration);
static inline void out2particle_hydra(struct OUTPUT_STRUCT_NAME *out, int i, int mode, int loop_iteration)
{
    int k;
    /* these are zero-d out at beginning of hydro loop so should always be added */
    CellP[i].HydroAccel += out->Acc;
    CellP[i].DtInternalEnergy += out->DtInternalEnergy;
    //CellP[i].dInternalEnergy += out->dInternalEnergy; //manifest-indiv-timestep-debug//
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    CellP[i].PairFluxSumMom += out->PairFluxSumMom; CellP[i].PairFluxSumEgy += out->PairFluxSumEgy;
#ifdef MAGNETIC
    CellP[i].PairFluxSumB += out->PairFluxSumB; CellP[i].PairFluxSumBded += out->PairFluxSumBded;
#endif
#endif

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[i].DtMass += out->DtMass;
    #pragma omp atomic /* neighbours add to dMass concurrently (hydro_evaluate.h) */
    CellP[i].dMass += out->dMass;
    CellP[i].GravWorkTerm += out->GravWorkTerm;
#endif
    if(CellP[i].MaxSignalVel < out->MaxSignalVel) {CellP[i].MaxSignalVel = out->MaxSignalVel;}
#ifdef OUTPUT_SHOCK_MACH_NUMBER
    if(CellP[i].ShockMachNumber < out->MaxShockMachNumber) {CellP[i].ShockMachNumber = out->MaxShockMachNumber;}
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
    if(CellP[i].MaxKineticEnergyNgb < out->MaxKineticEnergyNgb) {CellP[i].MaxKineticEnergyNgb = out->MaxKineticEnergyNgb;}
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    { /* neighbours' j-side writes reach the same field concurrently */
        int any_ = 0;
        for(k=0;k<TD_NUM_EXCHANGED;k++) {if(out->Dyield[k] != 0) {any_ = 1;
            #pragma omp atomic
            CellP[i].Dyield[k] += out->Dyield[k];}}
#ifdef GALSF_RESOLVEDISM_FB
        for(k=0;k<N_METAL_ORIGIN_SLOTS;k++) {if(out->DMetalFrom[k] != 0) {any_ = 1;
            #pragma omp atomic
            CellP[i].DMetalFrom[k] += out->DMetalFrom[k];}}
#endif
        if(any_) {
            #pragma omp atomic write
            CellP[i].TD_Touched = 1;}
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
        #pragma omp atomic
        CellP[i].TD_NumEvals += out->TD_NumEvals;
#endif
    }
#else
    for(k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {CellP[i].Dyield[k] += out->Dyield[k];}
#endif
#endif

#ifdef CHIMES_TURB_DIFF_IONS
    for (k = 0; k < ChimesGlobalVars.totalNumberOfSpecies; k++)
      CellP[i].ChimesNIons[k] = DMAX(CellP[i].ChimesNIons[k] + out->ChimesIonsYield[k], 0.5 * CellP[i].ChimesNIons[k]);
#endif

#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
    for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_E_gamma[k] += out->Dt_Rad_E_gamma[k];}
#endif
#ifdef RT_OPEN_BOX_BOUNDARY
    for(k=0;k<N_RT_FREQ_BINS;k++)
    {
        int m; for(m=0;m<2;m++)
        {
#ifdef RT_CONSERVATIVE_EXCHANGE /* no other thread writes these: a partner books into them only under HYDRO_PAIR_ONCE (pure MPI) */
            CellP[i].dRad_E_gamma_Edge[m][k] += out->dRad_E_gamma_Edge[m][k];
            CellP[i].dRad_E_gamma_Edge_Open[m][k] += out->dRad_E_gamma_Edge_Open[m][k];
#else
            CellP[i].Dt_Rad_E_gamma_Edge[m][k] += out->Dt_Rad_E_gamma_Edge[m][k];
#endif
        }
    }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_Flux[k] += out->Dt_Rad_Flux[k];}
#endif
#if defined(RT_INFRARED)
    CellP[i].Dt_Rad_E_gamma_T_weighted_IR += out->Dt_Rad_E_gamma_T_weighted_IR;
    CellP[i].Dt_Rad_E_gamma_IR_inflow += out->Dt_Rad_E_gamma_IR_inflow;
    CellP[i].Dt_Rad_E_gamma_T_weighted_IR_inflow += out->Dt_Rad_E_gamma_T_weighted_IR_inflow;
#endif
#ifdef RT_CONSERVATIVE_EXCHANGE
    for(k=0;k<N_RT_FREQ_BINS;k++)
    {
        CellP[i].Dt_Rad_E_gamma_Exch[k] += out->Dt_Rad_E_gamma_Exch[k];
#ifdef _OPENMP
        #pragma omp atomic /* neighbours book exchanges concurrently (rt_diffusion_explicit.h) */
#endif
        CellP[i].dRad_E_gamma_Exch[k] += out->dRad_E_gamma_Exch[k];
#ifdef _OPENMP
        #pragma omp atomic
#endif
        CellP[i].dRad_E_gamma_Exch_Open[k] += out->dRad_E_gamma_Exch_Open[k];
    }
#if defined(RT_INFRARED)
    CellP[i].Dt_Rad_E_gamma_T_weighted_IR_Exch += out->Dt_Rad_E_gamma_T_weighted_IR_Exch;
#ifdef _OPENMP
    #pragma omp atomic
#endif
    CellP[i].dRad_E_gamma_T_weighted_IR_Exch += out->dRad_E_gamma_T_weighted_IR_Exch;
#ifdef _OPENMP
    #pragma omp atomic
#endif
    CellP[i].dRad_E_gamma_T_weighted_IR_Exch_Open += out->dRad_E_gamma_T_weighted_IR_Exch_Open;
#endif
#endif
#if defined(RT_EVOLVE_INTENSITIES)
    for(k=0;k<N_RT_FREQ_BINS;k++) {int k_dir; for(k_dir=0;k_dir<N_RT_INTENSITY_BINS;k_dir++) {CellP[i].Dt_Rad_Intensity[k][k_dir] += out->Dt_Rad_Intensity[k][k_dir];}}
#endif
#endif

#if defined(MAGNETIC)
    /* can't just do DtB += out-> DtB, because for some hydro methods, the induction equation is solved in the density loop; need to simply add it here */
    CellP[i].DtB += out->DtB; CellP[i].Face_Area += out->Face_Area;
    CellP[i].divB += out->divB;
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
    CellP[i].DivBDiff += out->DivBDiff; CellP[i].DtB_PsiCons += out->DtB_PsiCons;
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
    for(int kl=0;kl<5;kl++) {CellP[i].DtE_MHDLedger[kl] += out->DtE_MHDLedger[kl];}
#endif
#if defined(MHD_CONSERVE_ENERGY_ON_KERNEL_VOLUME_CHANGE) || defined(MHD_RESCALE_B_TO_BOOKED_MAGNETIC_ENERGY)
    CellP[i].DtEB_facevol += out->DtEB_facevol;
#endif
#if defined(DIVBCLEANING_DEDNER)
#ifdef HYDRO_MESHLESS_FINITE_VOLUME // mass-based phi-flux
    CellP[i].DtPhi += out->DtPhi;
#endif
    CellP[i].DtB_PhiCorr += out->DtB_PhiCorr;
#endif // Dedner //
#endif // MAGNETIC //

#ifdef COSMIC_RAY_FLUID
    CellP[i].Face_DivVel_ForAdOps += out->Face_DivVel_ForAdOps;
#if defined(CRFLUID_INJECTION_AT_SHOCKS)
    CellP[i].DtCREgyNewInjectionFromShocks += out->DtCREgyNewInjectionFromShocks;
#endif
    for(k=0;k<N_CR_PARTICLE_BINS;k++)
    {
        CellP[i].DtCosmicRayEnergy[k] += out->DtCosmicRayEnergy[k];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        CellP[i].DtCosmicRay_Number_in_Bin[k] += out->DtCosmicRay_Number_in_Bin[k];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        int kAlf; for(kAlf=0;kAlf<2;kAlf++) {CellP[i].DtCosmicRayAlfvenEnergy[k][kAlf] += out->DtCosmicRayAlfvenEnergy[k][kAlf];}
#endif
    }
#endif
}


/* --------------------------------------------------------------------------------- */
/* need to link to the file "hydro_evaluate" which actually contains the computation part of the loop! */
/* --------------------------------------------------------------------------------- */
#if defined(METALS_EXACT_PAIRWISE_EXCHANGE) && defined(OUTPUT_TURB_DIFF_METALS_BUDGET)
static long TD_EvalsStep = 0, TD_ScaledStep = 0; /* pair evaluations and pairs scaled by the debit bound since the last budget line */
#endif
#ifdef RT_CONSERVATIVE_EXCHANGE
/* An exchange booked for neighbour j is summed into j after the loop, sorted by (j, position of the booking cell), not as
   the threads deliver it: a floating-point sum of three or more terms depends on their order, which varies from run to run. */
#include <algorithm>
#include <vector>
struct rt_exchange_booking {int j; double key[3]; double dE[RT_EXCHANGE_NBOOK];}; /* energy per band, then the temperature-weighted IR term */
static std::vector<std::vector<rt_exchange_booking>> rt_exchange_bookings;
void rt_exchange_bookings_begin(void)
{
#ifdef _OPENMP
    rt_exchange_bookings.resize(omp_get_max_threads());
#else
    rt_exchange_bookings.resize(1);
#endif
}
void rt_exchange_book(int j, const Vec3<MyDouble>& key, const double *dE) {rt_exchange_book(j, key.data, dE);}
void rt_exchange_book(int j, const MyDouble *key, const double *dE)
{
#ifdef _OPENMP
    int t = omp_get_thread_num();
#else
    int t = 0;
#endif
    rt_exchange_booking b; b.j = j; for(int k=0;k<3;k++) {b.key[k] = key[k];} for(int k=0;k<RT_EXCHANGE_NBOOK;k++) {b.dE[k] = dE[k];}
    rt_exchange_bookings[t].push_back(b);
}
void rt_exchange_apply_bookings(void)
{
    std::vector<rt_exchange_booking> all; size_t n = 0;
    for(auto &v : rt_exchange_bookings) {n += v.size();}
    all.reserve(n); for(auto &v : rt_exchange_bookings) {all.insert(all.end(), v.begin(), v.end()); v.clear();}
    std::sort(all.begin(), all.end(), [](const rt_exchange_booking &a, const rt_exchange_booking &b) {
        if(a.j != b.j) {return a.j < b.j;}
        for(int k=0;k<3;k++) {if(a.key[k] != b.key[k]) {return a.key[k] < b.key[k];}}
        return false;});
    for(const auto &b : all)
    {
        int j = b.j; double open_j = TimeBinActive[P[j].TimeBin] ? RT_EXCHANGE_OPEN_FRAC : 0;
        for(int k=0;k<N_RT_FREQ_BINS;k++) {CellP[j].dRad_E_gamma_Exch[k] -= b.dE[k]; CellP[j].dRad_E_gamma_Exch_Open[k] -= open_j * b.dE[k];}
#if defined(RT_INFRARED)
        CellP[j].dRad_E_gamma_T_weighted_IR_Exch -= b.dE[N_RT_FREQ_BINS]; CellP[j].dRad_E_gamma_T_weighted_IR_Exch_Open -= open_j * b.dE[N_RT_FREQ_BINS];
#endif
    }
}
#endif
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
/* Metal exchange booked for neighbour j's pending buffer: summed after the loop in a fixed order, sorted by (j, position
   of the booking cell, value), not as the threads deliver it, for the same reason as the radiation exchange above. */
#include <algorithm>
#include <vector>
#define METAL_DIFFUSION_NSPEC (NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION)
struct metal_diffusion_booking {int j; double key[3]; double dZ[METAL_DIFFUSION_NSPEC];};
static std::vector<std::vector<metal_diffusion_booking>> metal_diffusion_bookings;
static inline void metal_diffusion_book(int j, const Vec3<MyDouble>& key, const double *dZ)
{
#ifdef _OPENMP
    int t = omp_get_thread_num();
#else
    int t = 0;
#endif
    metal_diffusion_booking b; b.j = j; for(int k=0;k<3;k++) {b.key[k] = key[k];} for(int k=0;k<METAL_DIFFUSION_NSPEC;k++) {b.dZ[k] = dZ[k];}
    metal_diffusion_bookings[t].push_back(b);
}
static void metal_diffusion_apply_bookings(void)
{
    std::vector<metal_diffusion_booking> all; size_t n = 0;
    for(auto &v : metal_diffusion_bookings) {n += v.size();}
    all.reserve(n); for(auto &v : metal_diffusion_bookings) {all.insert(all.end(), v.begin(), v.end()); v.clear();}
    std::sort(all.begin(), all.end(), [](const metal_diffusion_booking &a, const metal_diffusion_booking &b) {
        if(a.j != b.j) {return a.j < b.j;}
        for(int k=0;k<3;k++) {if(a.key[k] != b.key[k]) {return a.key[k] < b.key[k];}}
        for(int k=0;k<METAL_DIFFUSION_NSPEC;k++) {if(a.dZ[k] != b.dZ[k]) {return a.dZ[k] < b.dZ[k];}}
        return false;});
    for(const auto &b : all) {for(int k=0;k<METAL_DIFFUSION_NSPEC;k++) {CellP[b.j].Dyield_pending[k] -= b.dZ[k];}}
}
#endif
#include "hydro_evaluate.h"

/* --------------------------------------------------------------------------------- */
/* --------------------------------------------------------------------------------- */
/* This will perform final operations and corrections on the output from the
    hydro routines, AFTER the neighbors have all been checked and summed */
/* --------------------------------------------------------------------------------- */
/* --------------------------------------------------------------------------------- */
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
long TD_FloorCellsStep = 0; /* cells of this task where an apply floored a slot at zero since the last budget line (0 by the pair bound) */
/* every gas cell touched in this hydro pass, active or not, applies its pair exchange and clears it, so nothing stays pending (STL-277) */
static void td_apply_and_clear(void)
{
    long nfloor = 0, nover = 0, nevals = 0, nnegin = 0, nlabfloor = 0; double floor_mass = 0, slot_dev = 0, z0_dev = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:nfloor,nover,nevals,nnegin,nlabfloor,floor_mass) reduction(max:slot_dev,z0_dev)
#endif
    for(int i = 0; i < N_gas; i++) /* gas cells come first in P */
    {
        if(P[i].Type != 0 || !CellP[i].TD_Touched) {continue;}
        if(P[i].Mass > 0)
        {
            int fired = 0, negin = 0;
            for(int k = 0; k < TD_NUM_EXCHANGED; k++)
            {
                if(CellP[i].Dyield[k] == 0) {continue;}
                double x;
#if defined(GALSF_RESOLVEDISM_DUST)
                if(k >= NUM_METAL_SPECIES) {x = CellP[i].Dust[k-NUM_METAL_SPECIES] + CellP[i].Dyield[k] / P[i].Mass;} else
#endif
                {x = P[i].Metallicity[k] + CellP[i].Dyield[k] / P[i].Mass;}
                if(x < 0 && CellP[i].Dyield[k] > 0) {negin = 1;} /* slot below zero before the exchange (another module's round-off): credit booked, not floored */
                else if(x < 0) { /* a debit below zero: never by the pair bound; counted */
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
                    printf("DIFFFLOORCELL t=%.17e id=%llu k=%d x_new=%.17e dy=%.17e m=%.17e pairs=%d evals=%d\n", All.Time, (unsigned long long)P[i].ID, k, x, CellP[i].Dyield[k], P[i].Mass, CellP[i].TD_NumPairs, CellP[i].TD_NumEvals);
#endif
                    fired = 1; floor_mass -= x * P[i].Mass;
#if defined(GALSF_RESOLVEDISM_FB) && defined(METALS) && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
                    if(k < NUM_METAL_SPECIES) { /* the mass the floor creates, booked in the element ledger (STL-434) */
                        #pragma omp atomic
                        CumulElemToGas[k] -= x * P[i].Mass;
                        if(k == 0) {
                            #pragma omp critical (metal_ledger_sum)
                            CumulMetalYieldToGas -= x * P[i].Mass;
                        }
                    }
#endif
                    x = 0;}
#if defined(GALSF_RESOLVEDISM_DUST)
                if(k >= NUM_METAL_SPECIES) {CellP[i].Dust[k-NUM_METAL_SPECIES] = x;} else
#endif
                {P[i].Metallicity[k] = x;}
            }
#ifdef GALSF_RESOLVEDISM_FB
            for(int k = 0; k < N_METAL_ORIGIN_SLOTS; k++) { /* the labels' share of the total-Z exchange; a debit below zero (excluded by the pair bound) is floored, counted apart from the metal slots and booked */
                if(CellP[i].DMetalFrom[k] == 0) {continue;}
                double x = CellP[i].MetalMassFrom[k] + CellP[i].DMetalFrom[k] / P[i].Mass;
                if(x < 0 && CellP[i].DMetalFrom[k] < 0) {
                    nlabfloor++;
                    #pragma omp atomic
                    CumulOriginToGas[k] -= x * P[i].Mass;
                    x = 0;}
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
                if(k >= 8 && x > 1 && CellP[i].DMetalFrom[k] > 0) { /* recycled fraction above 1 (excluded by the pair bound but for round-off): to 1, booked; more than 1e-12 is counted by the ledger */
                    #pragma omp atomic
                    CumulOriginToGas[k] -= (x - 1) * P[i].Mass;
                    x = 1;}
#endif
                CellP[i].MetalMassFrom[k] = x;
            }
#endif
            nfloor += fired; nnegin += negin;
#if defined(TEST_PRINT_DIFFUSION_H_CLOSURE) && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
            {double s_ = 0, z_ = 0; for(int k = 1; k < NUM_METAL_SPECIES; k++) {s_ += P[i].Metallicity[k]; if(k >= 3) {z_ += P[i].Metallicity[k];}}
             slot_dev = DMAX(slot_dev, fabs(s_ - 1)); z0_dev = DMAX(z0_dev, fabs(z_ - P[i].Metallicity[0]));}
#endif
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
            if(CellP[i].TD_NumEvals > CellP[i].TD_NumPairs) {nover++;}
            nevals += CellP[i].TD_NumEvals;
#endif
        }
        for(int k = 0; k < NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION; k++) {CellP[i].Dyield[k] = 0;}
#ifdef GALSF_RESOLVEDISM_FB
        for(int k = 0; k < N_METAL_ORIGIN_SLOTS; k++) {CellP[i].DMetalFrom[k] = 0;}
#endif
        CellP[i].TD_NumPairs = 0; CellP[i].TD_Touched = 0;
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
        CellP[i].TD_NumEvals = 0;
#endif
    }
    TD_FloorCellsStep += nfloor; /* no collective here: the apply runs in every hydro pass */
#ifdef GALSF_RESOLVEDISM_FB
    if(nlabfloor > 0) {printf("METALS_EXACT_PAIRWISE_EXCHANGE: task %d floored %ld metal-origin labels at zero, Time %.10g: the pair bound should exclude this\n", ThisTask, nlabfloor, All.Time); fflush(stdout);}
#else
    (void)nlabfloor;
#endif
    if(nfloor > 0) {printf("METALS_EXACT_PAIRWISE_EXCHANGE: task %d floored a metal slot at zero in %ld cells, mass added %g (code), Time %.10g: the pair bound should exclude this\n", ThisTask, nfloor, floor_mass, All.Time); fflush(stdout);}
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
    {double ls[5] = {floor_mass, (double)nfloor, (double)nover, (double)nevals, (double)nnegin}, gs[5], lm[2] = {slot_dev, z0_dev}, gm[2];
     MPI_Allreduce(ls, gs, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); MPI_Allreduce(lm, gm, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
     if(ThisTask == 0) {printf("DIFFSLOT t=%.17e floor_abs=%.17e floor_cells=%.0f max_slot_sum_dev=%.17e max_z0_dev=%.17e pairs_over_count=%.0f evals=%.0f neg_in_cells=%.0f\n",
                               All.Time, gs[0], gs[1], gm[0], gm[1], gs[2], gs[3], gs[4]); fflush(stdout);}}
#endif
}
#endif
#if defined(TURB_DIFF_METALS) && defined(OUTPUT_TURB_DIFF_METALS_BUDGET)
/*! global metal budget after each hydro step: sum of M*Z, and diffusive exchange still pending (0 without TURB_DIFF_METALS_EXACT_CONSERVATION) */
void turb_diff_metals_budget_log(void)
{
    int i; double loc[2]={0}, tot[2];
    for(i=0;i<NumPart;i++)
    {
        if(P[i].Type!=0 || P[i].Mass<=0) {continue;}
        loc[0] += P[i].Mass*P[i].Metallicity[0];
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
        loc[1] += CellP[i].Dyield_pending[0];
#endif
    }
    MPI_Allreduce(loc, tot, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    long ce[3] = {TD_EvalsStep, TD_ScaledStep, TD_FloorCellsStep}, cg[3]; MPI_Allreduce(ce, cg, 3, MPI_LONG, MPI_SUM, MPI_COMM_WORLD); TD_EvalsStep = TD_ScaledStep = TD_FloorCellsStep = 0;
    if(ThisTask==0) {printf("TURB_DIFF_METALS_BUDGET time= %.10e MZ= %.17e pending= %.17e floor_cells= %ld evals= %ld scaled= %ld\n", All.Time, tot[0], tot[1], cg[2], cg[0], cg[1]);}
#else
    if(ThisTask==0) {printf("TURB_DIFF_METALS_BUDGET time= %.10e MZ= %.17e pending= %.17e\n", All.Time, tot[0], tot[1]);}
#endif
}
#endif

#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
static double DiffS_floor, DiffS_slot, DiffS_z0; static long DiffS_nfloor; /* test: cells where a floor fires (some slot off m X + Dyield by > 1e-12 m) and the |mass| it adds there; worst per-cell |sum X(1..27) - 1| and |X0 - sum metals| after the unpack */
static double DiffH_dy, DiffH_floor, DiffH_clos, DiffH_sumdy; /* test: H mass from the pair flux, the 0 floor, the 1 - Z - He closure; sum of the Z, He, H fluxes */
static void diffh_totals(double *t) /* test: gas H mass, pending H, active cells' Dyield H, gas Z mass, summed over all gas (long double) */
{
    long double a[4] = {0, 0, 0, 0};
    for(int i = 0; i < NumPart; i++) {if(P[i].Type != 0 || P[i].Mass <= 0) {continue;}
        a[0] += (long double)P[i].Mass * P[i].Metallicity[MET_OF(ELEM_H)]; a[3] += (long double)P[i].Mass * P[i].Metallicity[0];
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
        a[1] += CellP[i].Dyield_pending[MET_OF(ELEM_H)];
#endif
    }
    for(int i : ActiveParticleList) {if(P[i].Type == 0 && P[i].Mass > 0) {a[2] += CellP[i].Dyield[MET_OF(ELEM_H)];}}
    double l[4] = {(double)a[0], (double)a[1], (double)a[2], (double)a[3]};
    MPI_Allreduce(l, t, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}
static double DiffH_T0[4];
#endif
void hydro_final_operations_and_cleanup(void)
{
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
    DiffH_dy = DiffH_floor = DiffH_clos = DiffH_sumdy = 0;
    DiffS_floor = DiffS_slot = DiffS_z0 = 0; DiffS_nfloor = 0;
#ifndef METALS_EXACT_PAIRWISE_EXCHANGE
    diffh_totals(DiffH_T0);
#endif
#endif
    /* Diffusion unpack breakdown accumulators (line 867 clamp diagnostic). */
    double dMZ_pair_loc = 0;   /* Σ Dyield[0]: 0 if pair-flux solver conservative */
    double dMZ_clamp_loc = 0;  /* Σ M·(clamp_correction): non-zero iff DMAX(,0) fires on Met[0] */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(+:dMZ_pair_loc,dMZ_clamp_loc)
#endif
    for (int i : ActiveParticleList)
    {
        if(P[i].Type == 0 && P[i].Mass > 0)
        {
            double dt; dt = get_particle_timestep_in_physical(i);

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            /* signal velocity needs to include rate of gas flow -over- the resolution element, which can be non-zero here */
            double v2_p = CellP[i].MaxSignalVel*CellP[i].MaxSignalVel + (CellP[i].VelPred - CellP[i].ParticleVel).norm_sq();
            CellP[i].MaxSignalVel = sqrt(v2_p);
#endif

#if defined(MAGNETIC)
            /* need to subtract out the source terms proportional to the (non-zero) B-field divergence; to stabilize the scheme */
            {
                Vec3<double> Bi = CellP[i].Bfield() * All.cf_a2inv;
#ifndef HYDRO_SPH
                /* this part of the induction equation has to do with advection of div-B, it is not present in SPH */
#ifndef TEST_MHD_NO_POWELL_SOURCE_TERMS
                CellP[i].DtB -= CellP[i].divB * (CellP[i].VelPred/All.cf_atime);
#endif
#endif
#ifndef TEST_MHD_NO_POWELL_SOURCE_TERMS
                CellP[i].HydroAccel -= CellP[i].divB * Bi;
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
                CellP[i].TestPowellMomRate = CellP[i].divB * Bi * (-1.); CellP[i].TestPowellEgyRate = -CellP[i].divB * dot(CellP[i].VelPred/All.cf_atime, Bi); /* Powell work rates (test output) */
#endif
                CellP[i].DtInternalEnergy -= CellP[i].divB * dot(CellP[i].VelPred/All.cf_atime, Bi);
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
                CellP[i].DtE_MHDLedger[0] -= CellP[i].divB * dot(CellP[i].VelPred/All.cf_atime, Bi);
#endif
#endif
            }

            double magnorm_closure = Get_DtB_FaceArea_Limiter(i, P, CellP);
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
            test_count_mhd_limiters(0, magnorm_closure != 1);
#endif

#if defined(DIVBCLEANING_DEDNER) && !defined(HYDRO_SPH)
            // ok now deal with the divB correction forces and damping fields //
            double tolerance_for_correction,db_vsig_h_norm;
            tolerance_for_correction = 10.0;
            db_vsig_h_norm = 0.1; // can be as low as 0.03 //
            double DtB_PhiCorr=0,DtB_UnCorr=0,db_vsig_h=0,PhiCorr_Norm=1.0;
            for(int k=0; k<3; k++)
            {
                DtB_UnCorr += CellP[i].DtB[k] * CellP[i].DtB[k]; // physical units //
                db_vsig_h = db_vsig_h_norm * (CellP[i].BPred[k]*All.cf_atime) * (0.5*CellP[i].MaxSignalVel) / (P[i].Get_Particle_Size()*All.cf_atime);
                DtB_UnCorr += db_vsig_h * db_vsig_h;
                DtB_PhiCorr += CellP[i].DtB_PhiCorr[k] * CellP[i].DtB_PhiCorr[k];
            }

            /* take a high power of these: here we'll use 4, so it works like a threshold */
            DtB_UnCorr*=DtB_UnCorr; DtB_PhiCorr*=DtB_PhiCorr; tolerance_for_correction *= tolerance_for_correction;
            /* now re-normalize the correction term if its unacceptably large */
            if((DtB_PhiCorr > 0)&&(!isnan(DtB_PhiCorr))&&(DtB_UnCorr>0)&&(!isnan(DtB_UnCorr))&&(tolerance_for_correction>0)&&(!isnan(tolerance_for_correction)))
            {

                if(DtB_PhiCorr > tolerance_for_correction * DtB_UnCorr) {PhiCorr_Norm *= tolerance_for_correction * DtB_UnCorr / DtB_PhiCorr;}
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
                test_count_mhd_limiters(PhiCorr_Norm < 1, 0);
#endif
                CellP[i].DtB += PhiCorr_Norm * CellP[i].DtB_PhiCorr;
                CellP[i].DtInternalEnergy += PhiCorr_Norm * dot(CellP[i].DtB_PhiCorr, CellP[i].Bfield() * All.cf_a2inv);
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
                CellP[i].DtE_MHDLedger[2] += PhiCorr_Norm * dot(CellP[i].DtB_PhiCorr, CellP[i].Bfield() * All.cf_a2inv);
#endif
            }

#ifdef HYDRO_MESHLESS_FINITE_VOLUME // mass-based phi-flux
            CellP[i].DtPhi *= magnorm_closure;
#else
            CellP[i].DtPhi = 0;
#endif
            if((!isnan(CellP[i].divB))&&(P[i].KernelRadius>0)&&(CellP[i].divB!=0)&&(CellP[i].Density>0))
            {
                double tmp_ded = 0.5 * CellP[i].MaxSignalVel / (fac_mu*All.cf_atime); // has units of v_physical now
#ifdef TEST_DIVBCLEANING_ALTERNATING_CLEANING_SPEED
                if(((long)(All.Time / 0.05)) % 2) {tmp_ded *= 2;} /* test only: c_h doubles every other 0.05 (Tricco, Price & Bate 2016 sec. 3.2) */
#endif
                /* do a check to make sure divB isn't something wildly divergent (owing to particles being too close) */
                Vec3<double> Bfield_i = CellP[i].BPred * (CellP[i].Density / P[i].Mass);
                double b2_max = Bfield_i.norm_sq();
                b2_max = 100.0 * fabs( sqrt(b2_max) * All.cf_a2inv * P[i].Mass / (CellP[i].Density*All.cf_a3inv) * 1.0 / (P[i].KernelRadius*All.cf_atime) );
                if(fabs(CellP[i].divB) > b2_max) {CellP[i].divB *= b2_max / fabs(CellP[i].divB);}
                /* ok now can apply this to get the growth rate of phi */
                // CellP[i].DtPhi -= tmp_ded * tmp_ded * All.DivBcleanHyperbolicSigma * CellP[i].divB;
                CellP[i].DtPhi -= tmp_ded * tmp_ded * All.DivBcleanHyperbolicSigma * CellP[i].divB * CellP[i].Density*All.cf_a3inv; // mass-based phi-flux
            }
#endif
#endif // MAGNETIC


            /* we calculated the flux of conserved variables: these are used in the kick operation. But for
             intermediate drift operations, we need the primive variables, so reduce to those here
             (remembering that v_phys = v_code/All.cf_atime, for the sake of doing the unit conversions to physical) */
            {Vec3<double> vel_phys = CellP[i].VelPred / All.cf_atime;
#ifdef HYDRO_KICK_TOTAL_ENERGY_EXACT
            CellP[i].HydroVelRef = vel_phys;
#endif
            CellP[i].DtInternalEnergy -= dot(vel_phys, CellP[i].HydroAccel);
            /* we solved for total energy flux (and remember, HydroAccel is still momentum -- keep units straight here!) */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            CellP[i].DtInternalEnergy += 0.5 * vel_phys.norm_sq() * CellP[i].DtMass;
            CellP[i].HydroAccel -= vel_phys * CellP[i].DtMass; /* we solved for momentum flux */
#endif
            CellP[i].HydroAccel /= P[i].Mass;} /* we solved for momentum flux */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            CellP[i].DtInternalEnergy -= CellP[i].InternalEnergyPred * CellP[i].DtMass;
#endif
#ifdef MAGNETIC
#ifndef HYDRO_SPH
            CellP[i].DtInternalEnergy -= dot(CellP[i].Bfield() * All.cf_a2inv, CellP[i].DtB);
#endif
#if (defined(MHD_CONSERVE_ENERGY_ON_KERNEL_VOLUME_CHANGE) || defined(MHD_RESCALE_B_TO_BOOKED_MAGNETIC_ENERGY)) && !defined(HYDRO_SPH)
            CellP[i].DtEB_booked = dot(CellP[i].Bfield() * All.cf_a2inv, CellP[i].DtB) - CellP[i].DtEB_facevol; /* dE_B/dt the u equation assumes */
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
            CellP[i].DtE_MHDLedger[3] += (magnorm_closure-1.) * dot(CellP[i].Bfield() * All.cf_a2inv, CellP[i].DtB);
#endif
            CellP[i].DtB *= magnorm_closure;
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
            /* conjugate cleaning pair, added after the u booking and the closure limiter: exchanges E_B <-> E_psi only */
            CellP[i].DtB += CellP[i].DtB_PsiCons;
            {double V_phys = P[i].Mass / (CellP[i].Density * All.cf_a3inv);
             CellP[i].DtPsiZ = (V_phys > 0) ? -Get_Gas_CleaningSpeed(i) * CellP[i].DivBDiff / sqrt(V_phys) : 0;}
#endif
#endif
            CellP[i].DtInternalEnergy /= P[i].Mass;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            CellP[i].GravWorkTerm /= P[i].Mass;
#endif
            /* ok, now: HydroAccel = dv/dt, DtInternalEnergy = du/dt (energy per unit mass), GravWorkTerm.g = du/dt from mass moved through the potential */

            /* zero out hydrodynamic PdV work terms if the particle is at the maximum smoothing, these will be incorrect */
#ifndef HYDRO_EXACT_PAIR_FLUX_EXCHANGE /* the pair records assume the kick applies the energy rate */
            if(P[i].KernelRadius >= 0.99*All.MaxKernelRadius) {CellP[i].DtInternalEnergy = 0;}
#endif
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
            CellP[i].PairFluxMassRef = P[i].Mass; CellP[i].PairFluxBScale = 1; /* mass the rates are per unit of; DtB unscaled */
#endif
#if defined(MAGNETIC) && defined(SGCHEM) && defined(GALSF_RESOLVEDISM_FB)
            { /* ledger: d(E_th+E_kin+E_B)/dt of this step (Powell/Dedner terms, the -B^2/2 dV/dt the u-equation omits); booked in do_the_kick */
                Vec3<double> Bp = CellP[i].Bfield() * All.cf_a2inv; double V_phys = P[i].Mass / (CellP[i].Density * All.cf_a3inv);
                CellP[i].DtEnergyMHDNum = CellP[i].DtInternalEnergy * P[i].Mass + P[i].Mass * dot(CellP[i].VelPred / All.cf_atime, CellP[i].HydroAccel) + dot(Bp, CellP[i].DtB)
                                          - 0.5 * Bp.norm_sq() * V_phys * P[i].Particle_DivVel * All.cf_a2inv;
            }
#endif

            // need to explicitly include adiabatic correction from the hubble-flow (for drifting) here //
            if(All.ComovingIntegrationOn) {CellP[i].DtInternalEnergy -= 3*(CellP[i].gamma_eos_value()-1) * CellP[i].InternalEnergyPred * All.cf_hubble_a;}
            // = du/dlna -3*(gamma-1)*u ; then dlna/dt = H(z) =  All.cf_hubble_a //


#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX) && !defined(RT_RADPRESSURE_IN_HYDRO) /* // -- moved for OTVET+FLD to drift-kick operation to deal with limiters more accurately -- // */
            /* calculate the radiation pressure force */
            Vec3<double> radacc = {}; int kfreq;
            double dt_rt = dt; /* the interval over which the radiation is updated once: the sub-step when the transport is subcycled */
#ifdef TRANSPORT_SUBCYCLE
            if(All.Transport_Subcycle_dt_fraction > 0) {dt_rt *= All.Transport_Subcycle_dt_fraction;}
#endif
            for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++)
            {
                double vol_inv = CellP[i].Density*All.cf_a3inv/P[i].Mass, f_kappa_abs = rt_absorb_frac_albedo(i,kfreq, P, CellP), flux_mag=0, erad_i=0, flux_corr=0, work_band=0, rmag=0;
                Vec3<double> vel_i = {}, vdot_h = {}, flux_i = {}, radacc_thisband = {};
                erad_i = CellP[i].Rad_E_gamma_Pred[kfreq]*vol_inv; // radiation energy density, needed below
                flux_i = CellP[i].Rad_Flux_Pred[kfreq] * vol_inv; vel_i = CellP[i].VelPred * ((C_LIGHT_CODE_REDUCED/C_LIGHT_CODE)/All.cf_atime); flux_mag = flux_i.norm_sq();
#ifdef RT_COMOVING
                vel_i = {}; // the comoving-frame equations have no v.F work term: the P:grad(v) term of the radiation energy equation takes its place
#endif
                vdot_h = (RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS*C_LIGHT_CODE/C_LIGHT_CODE_REDUCED) * erad_i * (vel_i + CellP[i].ET[kfreq].matvec(vel_i)); // P_rad term + eI term //
                double flux_thin = erad_i * C_LIGHT_CODE_REDUCED; if(flux_mag>0) {flux_mag=sqrt(flux_mag);} else {flux_mag=1.e-20*flux_thin;}
                if(flux_mag > 0) {flux_corr = DMIN(1., flux_thin/flux_mag); // restrict flux here (b/c drifted can exceed physical b/c of integration errors
#if defined(RT_ENABLE_R15_GRADIENTFIX)
                    flux_corr = flux_thin/flux_mag; // set to maximum (optically thin limit)
#endif
                }
                double L_particle=P[i].Get_Particle_Size()*All.cf_atime, Sigma_particle=P[i].Mass/(M_PI*L_particle*L_particle), abs_per_kappa_dt=C_LIGHT_CODE_REDUCED*(CellP[i].Density*All.cf_a3inv)*dt_rt; // effective surface density through particle & fractional absorption over timestep
                int checker_int = 0; // slab-averaging factors and the absorbed-momentum cap only for bands which dont re-emit to the same band
                double slabfac_rp=1; if(check_if_absorbed_photons_can_be_reemitted_into_same_band(kfreq)<=checker_int) {slabfac_rp=slab_averaging_function(f_kappa_abs*CellP[i].Rad_Kappa[kfreq]*Sigma_particle) * slab_averaging_function(f_kappa_abs*CellP[i].Rad_Kappa[kfreq]*abs_per_kappa_dt);} // reduction factor for absorption over dt
                radacc_thisband = (slabfac_rp * (CellP[i].Rad_Kappa[kfreq]/C_LIGHT_CODE_REDUCED)) * (flux_corr * flux_i - vdot_h); rmag = radacc_thisband.norm_sq(); // acceleration term before accounting for the 'work' term, which is calculated separately in the absorption/emission loop
                if(check_if_absorbed_photons_can_be_reemitted_into_same_band(kfreq)<=checker_int && f_kappa_abs > MIN_REAL_NUMBER && rmag > MIN_REAL_NUMBER && dt > 0 && P[i].Mass > 0) { // bands that destroy photons upon absorption (e.g. ionization, dust absorption) should limit the imparted momentum to the total photon momentum available - the flux in the solver normally prevents this but this addresses some edge cases with e.g. pathological ICs, rapidly-varying kappa, etc.
                    rmag=sqrt(rmag); double r_from_abs=f_kappa_abs*rmag, abs_dt=rt_absorption_rate(i,kfreq, P, CellP)*dt_rt, dE_abs=erad_i*(1.-exp(-abs_dt)); if(abs_dt<0.01) {dE_abs=erad_i*abs_dt;}
                    double rmag_max_abs=dE_abs/(vol_inv*P[i].Mass*C_LIGHT_CODE_REDUCED*dt_rt); if(rmag_max_abs<r_from_abs) {double cfac=1.+(rmag_max_abs-r_from_abs)/rmag; if(cfac>0 && cfac<1) {radacc_thisband *= cfac;}}
                }
                radacc += radacc_thisband; work_band = dot(radacc_thisband, vel_i) * P[i].Mass; // PdV work done by photons [absorbed ones are fully-destroyed, so their loss of energy and momentum is already accounted for by their deletion in this limit -- note that we have to be careful about the RSOL factors here! //
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES
                f_kappa_abs = 0;
#endif
                CellP[i].Dt_Rad_E_gamma[kfreq] += (2.*f_kappa_abs-1.)*work_band; // loss/gain term for the radiation field itself
#ifdef TRANSPORT_SUBCYCLE
                CellP[i].Dt_Rad_E_gamma_Work[kfreq] += (2.*f_kappa_abs-1.)*work_band; // save work term separately for subcycle restoration
#endif
                CellP[i].DtInternalEnergy -= (C_LIGHT_CODE/C_LIGHT_CODE_REDUCED) * 2.*f_kappa_abs*work_band / P[i].Mass; // correct for rsol factor above which reduced vel_i by rsol; -only- add back this term for gas
            }
            /* now actually set the frequency-integrated cell values as needed */
#ifdef RT_RAD_PRESSURE_OUTPUT
            CellP[i].Rad_Accel = radacc; // physical units, as desired
#else
            CellP[i].HydroAccel += radacc; // physical units, as desired
#endif
#endif
#ifdef RT_RADPRESSURE_IN_HYDRO
            int kfreq; for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++) {
                double fac = (1./3.) * CellP[i].flux_limiter(kfreq) * CellP[i].Rad_E_gamma_Pred[kfreq] * P[i].Particle_DivVel*All.cf_a2inv * (1.-2.*rt_absorb_frac_albedo(i, kfreq, P, CellP));
                CellP[i].Dt_Rad_E_gamma[kfreq] -= (C_LIGHT_CODE_REDUCED/C_LIGHT_CODE) * fac; CellP[i].DtInternalEnergy += fac / P[i].Mass; /* exact energy conservation; for appropriate RSOL definitions - careful of terms here where beta arises */
            }
#endif


#if (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE) /* update the metal masses from exchange (the pairwise exchange is applied for every cell after this loop) */
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION /* add the exchange received while inactive */
            for(int k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {CellP[i].Dyield[k] += CellP[i].Dyield_pending[k]; CellP[i].Dyield_pending[k] = 0;}
#endif
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
            double th_H0 = P[i].Metallicity[MET_OF(ELEM_H)], th_Z0 = P[i].Metallicity[0], th_He0 = P[i].Metallicity[MET_OF(ELEM_He)];
            double th_dyH = CellP[i].Dyield[MET_OF(ELEM_H)], th_dyZ = CellP[i].Dyield[0], th_dyHe = CellP[i].Dyield[MET_OF(ELEM_He)];
            double th_pre[NUM_METAL_SPECIES]; for(int k = 0; k < NUM_METAL_SPECIES; k++) {th_pre[k] = P[i].Mass * P[i].Metallicity[k] + CellP[i].Dyield[k];}
#endif
            {
                double Z0_before = P[i].Metallicity[0], Dy0 = CellP[i].Dyield[0]; /* diff_unpack_breakdown: pair flux vs floor */
                dMZ_pair_loc += Dy0;
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
                for(int k=0;k<NUM_METAL_SPECIES;k++) {P[i].Metallicity[k] = DMAX(P[i].Metallicity[k] + CellP[i].Dyield[k] / P[i].Mass , 0.);} // floor at 0: a fractional floor creates metal
#else
                for(int k=0;k<NUM_METAL_SPECIES;k++) {P[i].Metallicity[k] = DMAX(P[i].Metallicity[k] + CellP[i].Dyield[k] / P[i].Mass , 0.01*P[i].Metallicity[k]);}
#endif
                dMZ_clamp_loc += P[i].Mass * (P[i].Metallicity[0] - Z0_before) - Dy0;
            }
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
            {double f_ = 0; int fired_ = 0; /* a floor fired: some slot's mass differs from m X + Dyield by more than 1e-12 m */
             for(int k = 0; k < NUM_METAL_SPECIES; k++) {double e_ = fabs(P[i].Mass * P[i].Metallicity[k] - th_pre[k]); f_ += e_; if(e_ > 1e-12 * P[i].Mass) {fired_ = 1;}}
             if(fired_) {
                 #pragma omp atomic
                 DiffS_floor += f_;
                 #pragma omp atomic
                 DiffS_nfloor += 1;}}
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
            {   /* sum Met[1..27] = 1: H = 1 - Z - Y */
                double X_H_new = 1.0 - P[i].Metallicity[0] - P[i].Metallicity[MET_OF(ELEM_He)];
                if(X_H_new < 0) X_H_new = 0;
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
                double th_Hf = P[i].Metallicity[MET_OF(ELEM_H)]; /* after the 0 floor */
#endif
                P[i].Metallicity[MET_OF(ELEM_H)] = (MyFloat)X_H_new;
#ifdef TEST_PRINT_DIFFUSION_H_CLOSURE
                {
                    double m = P[i].Mass, fl = m * th_Hf - (m * th_H0 + th_dyH), cl = m * (P[i].Metallicity[MET_OF(ELEM_H)] - th_Hf);
                    #pragma omp atomic
                    DiffH_dy += th_dyH;
                    #pragma omp atomic
                    DiffH_floor += fl;
                    #pragma omp atomic
                    DiffH_clos += cl;
                    #pragma omp atomic
                    DiffH_sumdy += th_dyZ + th_dyHe + th_dyH;
                    double s_ = 0, z_ = 0; for(int k = 1; k < NUM_METAL_SPECIES; k++) {s_ += P[i].Metallicity[k]; if(k >= 3) {z_ += P[i].Metallicity[k];}}
                    s_ = fabs(s_ - 1); z_ = fabs(z_ - P[i].Metallicity[0]);
                    #pragma omp critical (diffslot)
                    {if(s_ > DiffS_slot) {DiffS_slot = s_;} if(z_ > DiffS_z0) {DiffS_z0 = z_;}}
                    if(th_Z0 > 0.5 || P[i].Metallicity[0] > 0.5) {
                        #pragma omp critical (diffh_print)
                        printf("DIFFHCELL t=%.17e id=%llu m=%.17e Z0=%.17e He0=%.17e H0=%.17e dyZ=%.17e dyHe=%.17e dyH=%.17e floor=%.17e clos=%.17e\n",
                               All.Time, (unsigned long long)P[i].ID, m, th_Z0, th_He0, th_H0, th_dyZ, th_dyHe, th_dyH, fl, cl);
                    }
                }
#endif
            }
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL) /* update the dust masses from exchange */
            for(int k=0;k<NUM_ISMDUSTCHEM_ELEMENTS;k++) {CellP[i].ISMDustChem_Dust_Metal[k] = DMAX(CellP[i].ISMDustChem_Dust_Metal[k] + CellP[i].Dyield[NUM_METAL_SPECIES+k] / P[i].Mass , 0.01*CellP[i].ISMDustChem_Dust_Metal[k]);}
            for(int k=0;k<NUM_ISMDUSTCHEM_SOURCES;k++) {CellP[i].ISMDustChem_Dust_Source[k] = DMAX(CellP[i].ISMDustChem_Dust_Source[k] + CellP[i].Dyield[NUM_METAL_SPECIES+NUM_ISMDUSTCHEM_ELEMENTS+k] / P[i].Mass , 0.01*CellP[i].ISMDustChem_Dust_Source[k]);}
            for(int k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {CellP[i].ISMDustChem_Dust_Species[k] = DMAX(CellP[i].ISMDustChem_Dust_Species[k] + CellP[i].Dyield[NUM_METAL_SPECIES+NUM_ISMDUSTCHEM_ELEMENTS+NUM_ISMDUSTCHEM_SOURCES+k] / P[i].Mass , 0.01*CellP[i].ISMDustChem_Dust_Species[k]);}
#if defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
            // For grain size bins we track the total mass and number and not a scalar mass fraction, so convert back to total values
            for(int k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {
                int l;
                double new_bin_mass, new_bin_number, old_bin_mass;
                for(l=0;l<NUM_ISMDUSTCHEM_SIZE_BINS;l++) {
                    new_bin_number = DMAX(CellP[i].ISMDustChem_Dust_NumberInBin[k][l] + CellP[i].Dyield[NUM_METAL_SPECIES+NUM_ISMDUSTCHEM_ELEMENTS+NUM_ISMDUSTCHEM_SOURCES+NUM_ISMDUSTCHEM_SPECIES+(k*NUM_ISMDUSTCHEM_SIZE_BINS+l)], 0.01*CellP[i].ISMDustChem_Dust_NumberInBin[k][l]);
                    old_bin_mass = get_ISMDustChemEvo_bin_mass(i,k,l);
                    new_bin_mass = DMAX(old_bin_mass + CellP[i].Dyield[NUM_METAL_SPECIES+NUM_ISMDUSTCHEM_ELEMENTS+NUM_ISMDUSTCHEM_SOURCES+NUM_ISMDUSTCHEM_SPECIES+(NUM_ISMDUSTCHEM_SPECIES*NUM_ISMDUSTCHEM_SIZE_BINS)+(k*NUM_ISMDUSTCHEM_SIZE_BINS+l)] * UNIT_MASS_IN_CGS, 0.01*old_bin_mass);
                    update_ISMDustChemEvo_bin_number_and_slope(i,k,l,new_bin_number,new_bin_mass);
                }
            }
#endif
#endif
#if defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL) || defined(GALSF_RESOLVEDISM_DUST)
            {int k_offset = NUM_METAL_SPECIES;
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            k_offset += NUM_ISMDUSTCHEM_ELEMENTS + NUM_ISMDUSTCHEM_SOURCES + NUM_ISMDUSTCHEM_SPECIES;
#endif
            /* GALSF_RESOLVEDISM_METALS_INDIVIDUAL: 27 elements live in
             * Metallicity[NUM_METAL_SPECIES=27] under FIRE-pattern layout — the
             * legacy Metallicity unpack loop above (line 883) already applied
             * Dyield to all 27 slots.  H is implicit (1 − Met[0] − Met[1]) so
             * Σ EA = 1 by construction.  No extra unpack needed. */
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
            /* Diagnostic: Met[0] = total Z should equal Σ_{k≥2} Met[k].
             * Diffusion handles Met[0] and individual metals independently, so
             * they can drift apart if the underlying solver isn't bit-conserving.
             * Print any cell where the two disagree significantly. */
            {
                double Z_from_metals = 0;
                for(int kk = MET_OF(ELEM_C); kk < NUM_METAL_SPECIES; kk++) Z_from_metals += P[i].Metallicity[kk];
                double Z_drift = Z_from_metals - P[i].Metallicity[0];
                if(fabs(Z_drift) > 1e-6 && P[i].Metallicity[0] > 1e-8) {
                    printf("DIFDBG_Z cell=%llu Met[0]=%.6e Σ_metals=%.6e drift=%.6e Mass=%.4e\n",
                        (unsigned long long)P[i].ID, P[i].Metallicity[0], Z_from_metals, Z_drift, P[i].Mass);
                    fflush(stdout);
                }
            }
#endif
#if defined(GALSF_RESOLVEDISM_DUST) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
            /* dust unpack, floor at 0 (Dyield already holds the pending exchange) */
            for(int k=0;k<NUM_RESOLVEDISM_DUST;k++) {CellP[i].Dust[k] = DMAX(CellP[i].Dust[k] + CellP[i].Dyield[k_offset+k] / P[i].Mass, 0.0);}
            k_offset += NUM_RESOLVEDISM_DUST;
#endif
#if defined(SGCHEM) && defined(TURB_DIFF_METALS) && !defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
            {/* TracAbund-only path (no individual elements) — should not happen in practice */
             const double *trac_molwt = sgchem_trac_molwt;
             double X_H = DMAX(particle_hydrogen_massfrac(i), 1e-10);
             for(int k=0;k<TRAC_NUM;k++) {
                 double da = CellP[i].Dyield[k_offset+k] / (P[i].Mass * trac_molwt[k] * X_H);
                 CellP[i].TracAbund[k] = DMAX(CellP[i].TracAbund[k] + da, 0.01*CellP[i].TracAbund[k]);}}

#endif
            }
#endif
#endif

            
#if (defined(COSMIC_RAY_FLUID) && !defined(COOLING_OPERATOR_SPLIT)) || defined(COSMIC_RAY_SUBGRID_LEBRON)
            /* with the spectrum model, we account here the adiabatic heating/cooling of the 'fluid', here, which was solved in the hydro solver but doesn't resolve which portion goes to CRs and which to internal energy, with gamma=GAMMA_COSMICRAY */
#ifdef COSMIC_RAY_SUBGRID_LEBRON
            double P_cr_spec = (1./3.)*CellP[i].SubGrid_CosmicRayEnergyDensity/CellP[i].Density, P_tot_spec = P_cr_spec + (2./3.)*CellP[i].InternalEnergyPred + (1./2.)*pow(CellP[i].Alfven_speed(),2); // just include CR+thermal+magnetic here
            CellP[i].DtInternalEnergy *= (1.-P_cr_spec/P_tot_spec); /* approximate correction, valid to level here [more sophisticated correction can cause problems since the PdV energy isn't actually being taken -out- of the CR field, as it would be if followed explicitly] */
#else
            double gamma_minus_eCR_tmp=0; for(int k=0;k<N_CR_PARTICLE_BINS;k++) {gamma_minus_eCR_tmp+=(GAMMA_COSMICRAY(k)-1.)*CellP[i].CosmicRayEnergyPred[k];} // routine below only depends on the total CR energy, not bin-by-bin energies, when we do it this way here
            double dCR_div = CR_calculate_adiabatic_gasCR_exchange_term(i, dt, gamma_minus_eCR_tmp, 1, P, CellP); // this will handle the update below - separate subroutine b/c we want to allow it to appear in a couple different places
            double u0=DMAX(CellP[i].InternalEnergyPred, All.MinEgySpec) , uf=DMAX(u0 - dCR_div/P[i].Mass , All.MinEgySpec); // final updated value of internal energy per above
            CellP[i].DtInternalEnergy += (uf - u0) / (dt + MIN_REAL_NUMBER); // update gas quantities to be used in cooling function
#endif
#endif
#if defined(COSMIC_RAY_FLUID)
            /* energy transfer from CRs to gas due to the streaming instability (mediated by high-frequency Alfven waves, but they thermalize quickly
                (note this is important; otherwise build up CR 'traps' where the gas piles up and cools but is entirely supported by CRs in outer disks) */
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) // handled in separate solver if explicitly evolving the relevant wave families
            for(int k=0;k<N_CR_PARTICLE_BINS;k++) {
                double streamfac = fabs(CR_get_streaming_loss_rate_coefficient(i,k, CellP));
                CellP[i].DtInternalEnergy += CellP[i].CosmicRayEnergyPred[k] * streamfac / P[i].Mass; // make sure to divide by mass here to get the correct units since DtInternalEnergy has been converted to specific energy units (while CR energies are absolute)
#if !defined(CRFLUID_EVOLVE_SPECTRUM)
                CellP[i].DtCosmicRayEnergy[k] -= cosmicrayfluid_rsol_corrfac(k) * CellP[i].CosmicRayEnergyPred[k] * streamfac; // in the multi-bin formalism, save this operation for the CR cooling ops since can involve bin-to-bin transfer of energy
#endif
            }
#endif
#if defined(MAGNETIC) // only makes sense to include parallel correction below if all these terms enabled //
            /* 'residual' term from parallel scattering of CRs being not-necessarily-in-equilibrium with a two-moment form of the equations */
            double vA_eff=Get_Gas_ion_Alfven_speed_i(i, CellP), vol_i=CellP[i].Density*All.cf_a3inv/P[i].Mass, Bmag=0; Vec3<double> bhat = CellP[i].BPred; // define some useful variables
            Bmag = bhat.norm_sq(); // get direction vector for B-field needed below
            if(Bmag>0) {Bmag=sqrt(Bmag); bhat /= Bmag;} // make dimensionless
            if(Bmag>0) {for(int k=0;k<N_CR_PARTICLE_BINS;k++) {
                int target_for_cr_betagamma = i; // if this = -1, use the gamma factor at the bin-center for evaluating this, if this = i, use the mean gamma of the bin, weighted by the CR energy -- won't give exactly the same result here
                target_for_cr_betagamma = -1; // the correction terms depend on these being evaluated at their bin-centered locations
                double three_chi = return_cosmic_ray_anisotropic_closure_function_threechi(i,k, CellP);
                double grad_P_dot_B=0, F_dot_B=0, e0_cr=CellP[i].CosmicRayEnergyPred[k]*vol_i, p0_cr=(GAMMA_COSMICRAY(k)-1.)*e0_cr, vA_k=vA_eff*return_CRbin_nuplusminus_asymmetry(i, k, CellP), beta_fac=return_CRbin_beta_factor(target_for_cr_betagamma,k);
                Vec3<double> gradpcr = CellP[i].Gradients.CosmicRayPressure[k] * (All.cf_a3inv/All.cf_atime);
                grad_P_dot_B = dot(bhat, gradpcr); F_dot_B = dot(bhat, CellP[i].CosmicRayFluxPred[k]) * vol_i;
                if(F_dot_B < 0) {vA_k *= -1;} // needs to have appropriately-matched signage below //
                double gamma_0=return_CRbin_gamma_factor(target_for_cr_betagamma,k), gamma_fac=gamma_0/(gamma_0-1.); // lorentz factor here, needed in next line, because the loss term here scales with -total- energy, not kinetic energy
                if(beta_fac<0.1) {gamma_fac=2./(beta_fac*beta_fac) -0.5 - 0.125*beta_fac*beta_fac;} // avoid accidental nan
                Vec3<double> fcorr = bhat * (grad_P_dot_B + (gamma_fac*(F_dot_B/cosmicrayfluid_rsol_corrfac(k)) - three_chi*vA_k*(gamma_fac*e0_cr + p0_cr))*(beta_fac*beta_fac)/(3.*CellP[i].CosmicRayDiffusionCoeff[k])) / (CellP[i].Density*All.cf_a3inv); // physical units
                fcorr += (1.-three_chi) * (gradpcr - bhat*grad_P_dot_B) / (CellP[i].Density*All.cf_a3inv); // physical units
                CellP[i].HydroAccel += fcorr; // add correction term back into hydro acceleration terms -- need to check that don't end up with nasty terms for badly-initialized/limited scattering rates above
            }}
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS)
            if((CellP[i].DtCREgyNewInjectionFromShocks <= 0) || (CellP[i].DtInternalEnergy <= 0) || (P[i].Mass <= 0)) {CellP[i].DtCREgyNewInjectionFromShocks = 0;} // should never be negative, thats an error from above, or a spurious shock detection if dtinternalenergy summed is negative - don't inject here (additional useful check over kernel)
            if(CellP[i].DtCREgyNewInjectionFromShocks > 0) { // do some checks and adjust the internal energy evolution to ensure total energy conservation now
                double dtThermal = CellP[i].DtInternalEnergy * P[i].Mass; // correct back to total energy units
                CellP[i].DtCREgyNewInjectionFromShocks = DMIN(CellP[i].DtCREgyNewInjectionFromShocks, 0.5*dtThermal); // don't allow more than 1/2 of the total internal energy change to go into CRs (should usually be satisfied but since cr injection pairwise, can be violated if shock not well-resolved and flow is chaotic)
                CellP[i].DtInternalEnergy = (dtThermal - CellP[i].DtCREgyNewInjectionFromShocks) / P[i].Mass; // reset the thermal energy budget appropriately, now total energy will be conserved (just locally shifting from one reservoir to another)
            }
#endif
#endif // COSMIC_RAY_FLUID


#ifdef GALSF_SUBGRID_WINDS
            /* if we have winds, we decouple particles briefly if delaytime>0 */
            if(CellP[i].DelayTime > 0)
            {
                CellP[i].HydroAccel = {};
                CellP[i].DtInternalEnergy = 0; //CellP[i].dInternalEnergy = 0;
                double windspeed = sqrt(2 * All.WindEnergyFraction * All.FactorSN * All.EgySpecSN / (1 - All.FactorSN) / All.WindEfficiency) * All.Time;
                windspeed *= fac_mu;
                double rkern_c = pow(All.WindFreeTravelDensFac * All.PhysDensThresh / (CellP[i].Density * All.cf_a3inv), (1. / 3.));
                CellP[i].MaxSignalVel = rkern_c * DMAX((2 * windspeed), CellP[i].MaxSignalVel);
            }
#endif


#ifdef BOX_BND_PARTICLES
            /* this flag signals all particles with id=0 are frozen (boundary particles) */
            if(P[i].ID == 0)
            {
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                CellP[i].DtMass = 0;
                CellP[i].dMass = 0;
                CellP[i].GravWorkTerm = {};
#endif
                CellP[i].DtInternalEnergy = 0;//CellP[i].dInternalEnergy = 0;//manifest-indiv-timestep-debug//
                CellP[i].HydroAccel = {};
#ifdef MAGNETIC
                CellP[i].DtB = {};
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
                CellP[i].DivBDiff = 0; CellP[i].DtB_PsiCons = {}; CellP[i].DtPsiZ = 0;
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
                for(int kl=0;kl<5;kl++) {CellP[i].DtE_MHDLedger[kl] = 0;}
#endif
#if defined(MHD_CONSERVE_ENERGY_ON_KERNEL_VOLUME_CHANGE) || defined(MHD_RESCALE_B_TO_BOOKED_MAGNETIC_ENERGY)
                CellP[i].DtEB_facevol = 0;
#endif
#ifdef DIVBCLEANING_DEDNER
                CellP[i].DtB_PhiCorr = {};
                CellP[i].DtPhi = 0;
#endif
#endif
#ifdef SPH_BND_BFLD
                CellP[i].B = {};
#endif
            }
#endif

        } // closes P[i].Type==0 check and so closes loop over particles i
    } // for (loop over active particles) //

#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    td_apply_and_clear(); /* its floor count replaces the active-cell breakdown below */
#else
    /* Diff-unpack breakdown: pinpoint pair-flux vs clamp contribution to dM_Z. */
    diff_unpack_breakdown_log(dMZ_pair_loc, dMZ_clamp_loc);
#endif
#if defined(TEST_PRINT_DIFFUSION_H_CLOSURE) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    {
        double loc[4] = {DiffH_dy, DiffH_floor, DiffH_clos, DiffH_sumdy}, tot[4];
        MPI_Allreduce(loc, tot, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(ThisTask == 0 && (tot[1] != 0 || tot[2] != 0)) {printf("DIFFHSUM t=%.17e dyH=%.17e floor=%.17e clos=%.17e sumdy=%.17e\n", All.Time, tot[0], tot[1], tot[2], tot[3]); fflush(stdout);}
        double T1[4]; diffh_totals(T1);
        {double ls[3] = {DiffS_floor, (double)DiffS_nfloor, 0}, gs[3], lm[2] = {DiffS_slot, DiffS_z0}, gm[2];
         MPI_Allreduce(ls, gs, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); MPI_Allreduce(lm, gm, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
         if(ThisTask == 0) {printf("DIFFSLOT t=%.17e floor_abs=%.17e floor_cells=%.0f max_slot_sum_dev=%.17e max_z0_dev=%.17e\n", All.Time, gs[0], gs[1], gm[0], gm[1]); fflush(stdout);}}
        /* gas H + pending H + active Dyield H before vs gas H + pending H after (active Dyield applied): the H ledger change of the unpack */
        if(ThisTask == 0) {printf("DIFFHTOT t=%.17e gasH0=%.17e pend0=%.17e dy0=%.17e gasH1=%.17e pend1=%.17e dLH=%.17e dgasH=%.17e dgasZ=%.17e\n", All.Time,
                                  DiffH_T0[0], DiffH_T0[1], DiffH_T0[2], T1[0], T1[1], (T1[0] + T1[1]) - (DiffH_T0[0] + DiffH_T0[1] + DiffH_T0[2]), T1[0] - DiffH_T0[0], T1[3] - DiffH_T0[3]); fflush(stdout);}
    }
#endif

#ifdef TURB_DRIVING
#ifdef TURB_DRIVING_UPDATE_FORCE_ON_TURBUPDATE // if this is enabled, we only update as frequently as the driving phases are recomputed, as set by TurbDrive_TimeBetweenTurbUpdates. To avoid large errors, must be set by-hand to be << lambda_min / V where V is the typical turbulent velocity and lambda_min is the smallest driven wavelength.
    if(turb_force_evaluation_needed_this_timestep()){add_turb_accel();}
#else    
    add_turb_accel(); // update turbulent driving fields and TurbAccel fields at same time as update HydroAccel, here
#endif    
#endif

}




/* this function exists to loop over the hydro variables and do any needed 'pre-processing' before they enter the primary hydro force loop */
void hydro_force_initial_operations_preloop(void)
{
    // Set global factors for comoving integration of hydro //
    fac_mu = 1 / (All.cf_atime); // code_vel * fac_mu = sqrt[code_pressure/code_density] = code_soundspeed //
    fac_vsic_fix = All.cf_hubble_a ; // note also that signal_vel in forms below should be in units of code_soundspeed //
#ifdef MAGNETIC
    fac_magnetic_pressure = 1. / All.cf_atime; // code_Bfield*code_Bfield * fac_magnetic_pressure = code_pressure -- use this to get alfven velocities, etc, as well as comoving units for magnetic integration //
#endif

    /* need to zero out all numbers that can be set -EITHER- by an active particle in the domain, or by one of the neighbors we will get sent */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int i : ActiveParticleList)
        if(P[i].Type==0)
        {
            CellP[i].MaxSignalVel = MIN_REAL_NUMBER;
#ifdef OUTPUT_SHOCK_MACH_NUMBER
            CellP[i].ShockMachNumber = 0;
#endif
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
            CellP[i].MaxKineticEnergyNgb = MIN_REAL_NUMBER;
#endif
#if defined(RT_DIAG_IR_DOUBLE_COUNT) && defined(RT_INFRARED)
            rt_diag_sc(RT_DIAG_SC_DTIE_DISCARD, CellP[i].DtInternalEnergy * P[i].Mass * 0.5 * get_particle_timestep_in_physical(i)); /* dropped here, as energy over a half-step; in split-cooling cells it includes the closing-kick rate the opening kick already applied */
#endif
            CellP[i].DtInternalEnergy = 0; //CellP[i].dInternalEnergy = 0;//manifest-indiv-timestep-debug//
            CellP[i].HydroAccel = {};
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
            CellP[i].PairFluxSumMom = {}; CellP[i].PairFluxSumEgy = 0; CellP[i].PairFluxRecvMom = {}; CellP[i].PairFluxRecvEgy = 0;
#ifdef MAGNETIC
            CellP[i].PairFluxSumB = {}; CellP[i].PairFluxSumBded = {}; CellP[i].PairFluxRecvB = {}; CellP[i].PairFluxRecvBded = {};
#endif
#endif
#if defined(TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC) && defined(MAGNETIC)
            CellP[i].TestPowellMomRate = {}; CellP[i].TestPowellEgyRate = 0; /* set by the Powell terms, if on */
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            CellP[i].DtMass = 0; CellP[i].dMass = 0; CellP[i].GravWorkTerm = {};
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
            for(int k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {CellP[i].Dyield[k] = 0;}
#endif
#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
            for(int k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_E_gamma[k] = 0;}
#if defined(RT_OPEN_BOX_BOUNDARY) && !defined(RT_CONSERVATIVE_EXCHANGE) /* rates; booked energies (RT_CONSERVATIVE_EXCHANGE) wait for the kicks */
            for(int k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_E_gamma_Edge[0][k] = CellP[i].Dt_Rad_E_gamma_Edge[1][k] = 0;}
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(RT_RAD_PRESSURE_FORCES) /* declared only with radiation pressure (cell_data.h) */
            for(int k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_E_gamma_Work[k] = 0;}
#endif
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            for(int k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_Flux[k] = {};}
#endif
#if defined(RT_INFRARED)
            CellP[i].Dt_Rad_E_gamma_T_weighted_IR = 0;
            CellP[i].Dt_Rad_E_gamma_IR_inflow = 0; CellP[i].Dt_Rad_E_gamma_T_weighted_IR_inflow = 0;
#endif
#ifdef RT_CONSERVATIVE_EXCHANGE /* the rates only: the booked exchanges wait for the kicks */
            for(int k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_E_gamma_Exch[k] = 0;}
#if defined(RT_INFRARED)
            CellP[i].Dt_Rad_E_gamma_T_weighted_IR_Exch = 0;
#endif
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            for(int k=0;k<N_RT_FREQ_BINS;k++) {CellP[i].Dt_Rad_Flux[k] = {};}
#endif
#if defined(RT_EVOLVE_INTENSITIES)
            for(int k=0;k<N_RT_FREQ_BINS;k++) {int k_dir; for(k_dir=0;k_dir<N_RT_INTENSITY_BINS;k_dir++) {CellP[i].Dt_Rad_Intensity[k][k_dir] = 0;}}
#endif
#endif
#ifdef MAGNETIC
            CellP[i].divB = 0; CellP[i].Face_Area = {};
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
            CellP[i].DivBDiff = 0; CellP[i].DtB_PsiCons = {};
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
            for(int kl=0;kl<5;kl++) {CellP[i].DtE_MHDLedger[kl] = 0;}
#endif
#if defined(MHD_CONSERVE_ENERGY_ON_KERNEL_VOLUME_CHANGE) || defined(MHD_RESCALE_B_TO_BOOKED_MAGNETIC_ENERGY)
            CellP[i].DtEB_facevol = 0;
#endif
#ifdef DIVBCLEANING_DEDNER
            CellP[i].DtB_PhiCorr = {};
#endif
#ifndef HYDRO_SPH
            CellP[i].DtB = {};
#ifdef DIVBCLEANING_DEDNER
            CellP[i].DtPhi = 0;
#endif
#endif
#endif // magnetic //
#ifdef COSMIC_RAY_FLUID
            CellP[i].Face_DivVel_ForAdOps = 0;
#if defined(CRFLUID_INJECTION_AT_SHOCKS)
            CellP[i].DtCREgyNewInjectionFromShocks = 0;
#endif
            for(int k=0;k<N_CR_PARTICLE_BINS;k++)
            {
                CellP[i].DtCosmicRayEnergy[k] = 0;
#if defined(CRFLUID_EVOLVE_SPECTRUM)
                CellP[i].DtCosmicRay_Number_in_Bin[k] = 0;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                int kAlf; for(kAlf=0;kAlf<2;kAlf++) {CellP[i].DtCosmicRayAlfvenEnergy[k][kAlf] = 0;}
#endif
            }
#endif
#ifdef WAKEUP
            P[i].wakeup = 0;
#endif
        }
}





/* --------------------------------------------------------------------------------- */
/* --------------------------------------------------------------------------------- */
/*! This function is the driver routine for the calculation of hydrodynamical
 *  force, fluxes, etc. */
/* --------------------------------------------------------------------------------- */
/* --------------------------------------------------------------------------------- */
void hydro_force(void)
{
    CPU_Step[CPU_MISC] += measure_time(); double t00_truestart = my_second();
#ifdef NGB_PAIR_CACHE
    ngb_pair_cache_begin_replay(); /* replay the pair searches hydro_gradient_calc() recorded */
#endif
    double t_preloop_start = my_second();
    hydro_force_initial_operations_preloop(); /* do initial pre-processing operations as needed before main hydro force loop */
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    pairflux_begin_hydro_pass(); /* this pass's records replace the previous pass's */
#endif
    double t_preloop = timediff(t_preloop_start, my_second());
    double t_malloc_start = my_second();
    #include "../system/code_block_xchange_perform_ops_malloc.h" /* this calls the large block of code which contains the memory allocations for the MPI/OPENMP/Pthreads parallelization block which must appear below */
    double t_malloc = timediff(t_malloc_start, my_second());
    double t_xchange_start = my_second();
#ifdef RT_CONSERVATIVE_EXCHANGE
    rt_exchange_bookings_begin();
#endif
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
#ifdef _OPENMP
    metal_diffusion_bookings.resize(omp_get_max_threads());
#else
    metal_diffusion_bookings.resize(1);
#endif
#endif
    #include "../system/code_block_xchange_perform_ops.h" /* this calls the large block of code which actually contains all the loops, MPI/OPENMP/Pthreads parallelization */
#ifdef RT_CONSERVATIVE_EXCHANGE
    rt_exchange_apply_bookings();
#endif
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
    metal_diffusion_apply_bookings();
#endif
    double t_xchange_all = timediff(t_xchange_start, my_second());
    double t_demalloc_start = my_second();
    #include "../system/code_block_xchange_perform_ops_demalloc.h" /* this de-allocates the memory for the MPI/OPENMP/Pthreads parallelization block which must appear above */
    MBARY_STEP("pre_diff_unpack");
    ESTEP_BEGIN(ESTEP_DIFF_UNPACK);
    double t_demalloc = timediff(t_demalloc_start, my_second());
    double t_postloop_start = my_second();
    hydro_final_operations_and_cleanup(); /* do final operations on results */
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    pairflux_end_hydro_pass(); /* records into the memory budget until the opening kick */
#endif
#ifdef NGB_PAIR_CACHE
    ngb_pair_cache_free();
#endif
#if defined(TURB_DIFF_METALS) && defined(OUTPUT_TURB_DIFF_METALS_BUDGET)
    turb_diff_metals_budget_log();
#endif
    ESTEP_END(ESTEP_DIFF_UNPACK);
    MBARY_STEP("post_diff_unpack");
    double t_postloop = timediff(t_postloop_start, my_second());
    /* collect timing information */
    double t1; t1 = WallclockTime = my_second(); timeall = timediff(t00_truestart, t1);
    CPU_Step[CPU_HYDCOMPUTE] += timecomp; CPU_Step[CPU_HYDWAIT] += timewait; CPU_Step[CPU_HYDCOMM] += timecomm;
    double hydmisc_total = timeall - (timecomp + timewait + timecomm);
    double t_xchange_serial = t_xchange_all - (timecomp + timewait + timecomm); /* serial overhead inside xchange loop */
    CPU_Step[CPU_HYDMISC] += hydmisc_total;    
    //    if(ThisTask == 0) {
      //        printf("  hydro_force breakdown: preloop=%.4f malloc=%.4f xchange_serial=%.4f demalloc=%.4f postloop=%.4f hydmisc_total=%.4f\n",
      //               t_preloop, t_malloc, t_xchange_serial, t_demalloc, t_postloop, hydmisc_total);
    //    }
}
#include "../system/code_block_xchange_finalize.h" /* de-define the relevant variables and macros to avoid compilation errors and memory leaks */
