#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <gsl/gsl_math.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_eigen.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_rng.h"
#if defined(SINK_FOLLOW_ACCRETED_ANGMOM)
static constexpr uint64_t NEW_SINK_SPIN_RNG_SALT = gizmo_loop_rng_salt("new_sink_spin"); /* the spin direction of a sink made here */
#endif
static constexpr uint64_t SINK_SEED_MASS_RNG_SALT = gizmo_loop_rng_salt("sink_seed_mass"); /* also drawn under this name in fof.cc */
#include "../mesh/kernel.h"
#ifdef GALSF_RESOLVEDISM
#include "resolvedism_rng.h"
#include "resolvedism_sf_draw.h"
#endif
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
#include "resolvedism_popIII.h"
#include "../cooling/sgchem/sgchem_consts.h"
#endif

/* CellP[].Temp exists only under SGCHEM; SFinfo logging stores 0 without it */
#ifdef SGCHEM
#define SF_LOG_TEMP(i) (CellP[i].Temp)
#else
#define SF_LOG_TEMP(i) (0.)
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION
#define SF_LOG_IONIZED(i) ((int)CellP[i].Ionized)
#else
#define SF_LOG_IONIZED(i) (0)
#endif

/*!
 *  routines for star formation in cosmological/galaxy/single-star/black hole simulations
 */
/*!
 * This file is largely written by Phil Hopkins for GIZMO.
 *   It was based on a similar file in GADGET3 by Volker Springel,
 *   but the physical modules for star formation and feedback have been
 *   replaced, and the algorithm is almost entirely new to GIZMO. Many additional modules
 *   added since, with major contributions from Mike Grudic.
 */


#ifdef GALSF // top-level switch for compiling the routines below //

#ifdef SINGLE_STAR_SINK_DYNAMICS
/* Sinks are identified by P.ID alone (accretion, mergers, the event ledger), but a sink keeps the ID of the cell
   it formed from, and some cells share theirs: SN ejecta cells all get one ID, and split daughters keep their
   parent's. A sink formed from such a cell gets a fresh ID instead: above every ID present when the run started and
   every fresh ID handed out before (All.FreshSinkIDNext, kept in restart files and snapshot headers, so the ID of a
   sink removed before a restart is not handed out again), interleaved over ranks so no two ranks hand out the same one. */
static MyIDType fresh_sink_id_base = 0, fresh_sink_id_count = 0;

void init_fresh_sink_ids(void)
{
    unsigned long long id_max_local = 0, id_max = 0;
    for(int i = 0; i < NumPart; i++)
    {
#ifdef SINK_WIND_SPAWN
        if(P[i].ID == All.SpawnedWindCellID || P[i].ID == All.SpawnedWindCellID + 1) {continue;} /* shared by design */
#endif
        if((unsigned long long) P[i].ID > id_max_local) {id_max_local = (unsigned long long) P[i].ID;}
    }
    if((unsigned long long) All.FreshSinkIDNext > id_max_local + 1) {id_max_local = (unsigned long long) All.FreshSinkIDNext - 1;} /* only the task that read the header may hold it */
    MPI_Allreduce(&id_max_local, &id_max, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    fresh_sink_id_base = (MyIDType) id_max + 1; fresh_sink_id_count = 0; All.FreshSinkIDNext = fresh_sink_id_base;
}

static int sink_needs_fresh_id(int i)
{
    if(P[i].ID_child_number != 0) {return 1;} /* split daughter: shares its parent's ID */
#ifdef SINK_WIND_SPAWN
    if(P[i].ID == All.SpawnedWindCellID + 1) {return 1;} /* spawned cell at the nominal mass, e.g. SN ejecta */
#endif
    return 0;
}

static MyIDType new_fresh_sink_id(void)
{
    MyIDType id;
    do {id = fresh_sink_id_base + (MyIDType) ThisTask + (MyIDType) NTask * fresh_sink_id_count++;}
#ifdef SINK_WIND_SPAWN
    while(id == All.SpawnedWindCellID || id == All.SpawnedWindCellID + 1);
#else
    while(0);
#endif
    return id;
}
#endif


#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
/* star-formation channel of gas cell i, by its mass against the band thresholds [Msun] */
int sf_channel_for_cell(int i)
{
    double m_solar = P[i].Mass * UNIT_MASS_IN_SOLAR;
#ifdef GALSF_RESOLVEDISM_HYBRID_SINKS_BELOW
    if(m_solar <= (GALSF_RESOLVEDISM_HYBRID_SINKS_BELOW)) {return SF_CHANNEL_SINK;}
#endif
    if(m_solar > (GALSF_RESOLVEDISM_HYBRID_M_SSP)) {return SF_CHANNEL_SSP;}
    return SF_CHANNEL_STELLA;
}
#endif


#ifdef GALSF_RESOLVEDISM_POPIII_STARS
/* gas below the critical metallicity takes the Pop III channel */
int resolvedism_popIII_cell(int i) {return popIII_gas_is_pristine(P[i].Metallicity[0], All.PopIII_Zcrit_solar * All.SolarAbundances[0]);}

/* Pop III criterion of cell i (resolvedism_popIII.h) */
static int resolvedism_popIII_sf_allowed_cell(int i)
{
    struct popIII_sf_params p = {All.PopIII_Zcrit_solar * All.SolarAbundances[0], All.PopIII_nH_thresh, All.PopIII_xH2_min, All.PopIII_Mreservoir};
    double rho_phys = CellP[i].Density * All.cf_a3inv, cs = CellP[i].effective_soundspeed(); /* as the Stella Jeans test */
    double MJ_solar = 2.9155697 * cs*cs*cs / (pow(All.G, 1.5) * sqrt(rho_phys)) * UNIT_MASS_IN_SOLAR;
    double divv = P[i].Particle_DivVel * All.cf_a2inv + (All.ComovingIntegrationOn ? 3*All.cf_hubble_a : 0);
    int ionized = 0;
#ifdef GALSF_RESOLVEDISM_PHOTOION
    ionized = (CellP[i].Ionized > 0);
#endif
    return popIII_sf_allowed(CellP[i].nHcgs(), divv, CellP[i].TracAbund[IH2], MJ_solar, ionized, &p);
}

/* mass-weighted Pop III draw [Msun] on the per-event stream */
static double resolvedism_draw_popIII_mass(unsigned long long *rng)
{
    return popIII_draw_mass_weighted([rng]() {return resolvedism_rng_uniform(rng);}, All.PopIII_IMF_Type, All.PopIII_IMF_Mchar, All.PopIII_IMF_Mmin, All.PopIII_IMF_Mmax);
}
#endif


#if defined(GALSF_SFR_IMF_VARIATION) || defined(GALSF_SFR_IMF_SAMPLING)
/* function to determine what the IMF of a new star particle will be, based
    on the gas properties of the particle out of which it forms */
void assign_imf_properties_from_starforming_gas(int i, int i_star)
{
#ifdef GALSF_SFR_IMF_VARIATION
    double h = P[i].Get_Particle_Size() * All.cf_atime;
    double cs = CellP[i].effective_soundspeed() ; // actual sound speed in the simulation: might be unphysically high for SF conditions!
    cs = 0.2 / UNIT_VEL_IN_KMS; // set to a minimum cooling temperature, for the actual star-forming conditions. for now, just use a constant //
    double dv2_abs = 0; /* calculate local velocity dispersion (including hubble-flow correction) in physical units */
    // squared norm of the trace-free symmetric [shear] component of the velocity gradient tensor //
    dv2_abs = ((1./2.)*((CellP[i].Gradients.Velocity[1][0]+CellP[i].Gradients.Velocity[0][1])*(CellP[i].Gradients.Velocity[1][0]+CellP[i].Gradients.Velocity[0][1]) +
                        (CellP[i].Gradients.Velocity[2][0]+CellP[i].Gradients.Velocity[0][2])*(CellP[i].Gradients.Velocity[2][0]+CellP[i].Gradients.Velocity[0][2]) +
                        (CellP[i].Gradients.Velocity[2][1]+CellP[i].Gradients.Velocity[1][2])*(CellP[i].Gradients.Velocity[2][1]+CellP[i].Gradients.Velocity[1][2])) +
               (2./3.)*((CellP[i].Gradients.Velocity[0][0]*CellP[i].Gradients.Velocity[0][0] +
                         CellP[i].Gradients.Velocity[1][1]*CellP[i].Gradients.Velocity[1][1] +
                         CellP[i].Gradients.Velocity[2][2]*CellP[i].Gradients.Velocity[2][2]) -
                        (CellP[i].Gradients.Velocity[1][1]*CellP[i].Gradients.Velocity[2][2] +
                         CellP[i].Gradients.Velocity[0][0]*CellP[i].Gradients.Velocity[1][1] +
                         CellP[i].Gradients.Velocity[0][0]*CellP[i].Gradients.Velocity[2][2]))) * All.cf_a2inv*All.cf_a2inv;
    double M_sonic = cs*cs*cs*cs / (All.G * dv2_abs * h) * UNIT_MASS_IN_SOLAR; // sonic mass in solar units //
    P[i_star].IMF_Mturnover = DMAX(0.01,DMIN(M_sonic,100.));
    P[i_star].IMF_Mturnover = 2.0; // 'normal' IMF in our definitions


    /* now we need to record all the properties we care to save about the star-forming gas, for the sake of later use: */
    int j,k;
    double NH = evaluate_NH_from_GradRho(P[i].GradRho,P[i].KernelRadius,CellP[i].Density,P[i].NumNgb,1,i);
    double dv2abs_tot = 0; /* calculate complete velocity dispersion (including hubble-flow correction) in physical units */
    for(j=0;j<3;j++)
    {
        for(k=0;k<3;k++)
        {
            double vt = CellP[i].Gradients.Velocity[j][k]*All.cf_a2inv; /* physical velocity gradient */
            if(All.ComovingIntegrationOn) {if(j==k) {vt += All.cf_hubble_a;}} /* add hubble-flow correction */
            dv2abs_tot += vt*vt;
        }
    }
    Vec3<MyDouble> acc_vec = P[i].GravAccel;
#ifdef PMGRID
    acc_vec += P[i].GravPM;
#endif
    acc_vec *= All.cf_a2inv;
    double acc = acc_vec.norm_sq();
    double vel = CellP[i].VelPred.norm_sq();
    double b_mag = 0;
#ifdef MAGNETIC
    double gizmo2gauss_2 = UNIT_B_IN_GAUSS*UNIT_B_IN_GAUSS;
    b_mag = CellP[i].Bfield().norm_sq() * gizmo2gauss_2;
#endif
    double rad_flux_uv = 1;
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    rad_flux_uv = CellP[i].Rad_Flux_UV;
#endif
    double cr_energy_density = 0;
#ifdef COSMIC_RAY_FLUID
    int k_CRegy; for(k_CRegy=0;k_CRegy<N_CR_PARTICLE_BINS;k_CRegy++) {cr_energy_density += CellP[i].CosmicRayEnergyPred[k_CRegy] * CellP[i].Density * All.cf_a3inv / P[i].Mass;}
#endif
#ifdef SINGLE_STAR_SINK_DYNAMICS
    P[i_star].IMF_FormProps[0] = P[i].Min_Distance_to_Sink; // min distance to nearest sink particle
#else
    P[i_star].IMF_FormProps[0] = P[i].IMF_Mturnover; // IMF turnover mass as defined above
#endif
    P[i_star].IMF_FormProps[1] = CellP[i].Density * All.cf_a3inv; // density
    P[i_star].IMF_FormProps[2] = CellP[i].InternalEnergyPred; // thermal internal energy (use to calculate temperature)
    P[i_star].IMF_FormProps[3] = CellP[i].effective_soundspeed() ; // sound speed (not trivially related to temperature if CRs, etc included)
    P[i_star].IMF_FormProps[4] = sqrt(dv2_abs); // shear velocity gradient (norm of shear gradient tensor)
    P[i_star].IMF_FormProps[5] = h; // particle length/size (inter-particle spacing)
    P[i_star].IMF_FormProps[6] = NH; // local gas surface density (our usual estimator) in the cloud where the particle formed
    P[i_star].IMF_FormProps[7] = sqrt(dv2abs_tot) * h; // total rms/turbulent velocity dispersion
    P[i_star].IMF_FormProps[8] = sqrt(acc); // gravitational acceleration
    P[i_star].IMF_FormProps[9] = sqrt(vel); // total velocity (use with acceleration to estimate shear omega, etc)
    P[i_star].IMF_FormProps[10] = sqrt(b_mag) * All.cf_a2inv; // magnetic field strength |B|
    P[i_star].IMF_FormProps[11] = rad_flux_uv; // incident UV flux normalized to MW 'canonical' (Habing) field value
    P[i_star].IMF_FormProps[12] = cr_energy_density; // cosmic ray energy density (if CRs are enabled)

#endif

#ifdef GALSF_SFR_IMF_SAMPLING
    double mu = 0.0115 * P[i].Mass * UNIT_MASS_IN_SOLAR; // 1 O-star per 100 Msun [more exactly calculated here as number of stars per solar mass with mass > 8 Msun, from our adopted Kroupa IMF from 0.01-100 Msun]
    static constexpr uint64_t MASSIVE_STAR_COUNT_RNG_SALT = gizmo_loop_rng_salt("massive_star_count_at_formation");
    unsigned int kk = (unsigned int)gizmo_gpu_rand_poisson(particle_event_rng_key(i), gizmo_rng_event_counter(MASSIVE_STAR_COUNT_RNG_SALT, (uint64_t)All.Ti_Current, 0), mu);
    P[i_star].IMF_NumMassiveStars = (double)kk;
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
    P[i_star].IMF_NumMassiveStars = 0; // set to zero, these will increase with time now
    P[i_star].IMF_WeightedMeanStellarFormationTime = All.Time; // equal to FormationTime until O-stars are added
    P[i_star].TimeDistribOfStarFormation = (GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF) * 0.54 / sqrt(All.G * CellP[i].Density * All.cf_a3inv); // distribute over the specified number of free-fall times
#endif
#endif
}
#endif



/* Time stamps (FormationTime, ProtoStellarStageStartTime, ...) hold All.Time at the event: the physical time, or the scale
   factor in comoving runs. Take elapsed times from the functions below, not from differences of All.Time. */

/* record that particle i formed at code time t_code; a sink with protostellar evolution also enters its first stage then */
void set_particle_formation_time(long i, double t_code)
{
    P[i].FormationTime = t_code;
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
    if(P[i].Type == 5) {P[i].ProtoStellarStageStartTime = t_code;}
#endif
}

/* physical time since particle i formed, in code units */
double particle_time_since_formation_in_physical(long i) {return time_since_code_time_in_physical(P[i].FormationTime);}

#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
/* physical time since sink i entered its current protostellar stage, in code units */
double protostellar_time_in_current_stage_in_physical(long i) {return time_since_code_time_in_physical(P[i].ProtoStellarStageStartTime);}
#endif

/* stellar age in Gyr as the stellar-evolution and feedback models use it, floored at 1e-5: the time since formation
   (since the O-star-weighted mean formation time with GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF); for a sink with
   protostellar evolution, the time in its current stage, which is its main-sequence age from stage 5 on */
double evaluate_stellar_age_Gyr(long i)
{
    double t_start = P[i].FormationTime;
#if defined(GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF)
    if(P[i].Type==4) {t_start = P[i].IMF_WeightedMeanStellarFormationTime;} // use this 'effective' age for this module, to reflect the spread-out duration of SF
#endif
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
    if(P[i].Type==5) {t_start = P[i].ProtoStellarStageStartTime;}
#endif
    double age = evaluate_time_since_t_initial_in_Gyr(t_start);
    age = DMAX(age, 1.e-5); // set a floor for some routines
    return age;
}



/* simple routine to determine density thresholds and other common units for SF routines */
void set_units_sfr(void)
{
    All.OverDensThresh = All.CritOverDensity * All.OmegaBaryon * 3 * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits / (8 * M_PI * All.G);
    All.PhysDensThresh = All.CritPhysDensity / UNIT_DENSITY_IN_NHCGS;
#ifdef GALSF_EFFECTIVE_EQS
    All.EgySpecCold = All.TempClouds / ((4 / (1 + 3 * HYDROGEN_MASSFRAC)) * (GAMMA_DEFAULT-1) * U_TO_TEMP_UNITS); /* note: assuming fully-neutral atomic H+He primordial mixture */
    All.EgySpecSN = All.TempSupernova / ((4 / (8 - 5 * (1 - HYDROGEN_MASSFRAC))) * (GAMMA_DEFAULT-1) * U_TO_TEMP_UNITS); /* note: assuming fully-ionized H+He primordial mixture */
#endif
}



/* function which takes properties of a gas particle 'i' and returns probability of its turning into a sink seed particle */
double return_probability_of_this_forming_sink_from_seed_model(int i)
{
    double p=0;
#ifdef SINK_SEED_FROM_LOCALGAS
    double Z_threshold_solar = 0.01, surfacedensity_threshold_cgs = 1.0; /* metallicity below which, and density above which, seed BH formation is efficient */
    /* note surface dens in g/cm^2; threshold for bound cluster formation in our experiments is ~0.2-2 g/cm^2 (10^3 - 10^4 M_sun/pc^2) */
    if(All.ComovingIntegrationOn) {if(All.Time > 1/(1+All.SeedSinkMinRedshift)) {return 0;}} /* outside allowed redshift */
    if(CellP[i].Density*All.cf_a3inv < All.PhysDensThresh) {return 0;} /* must be above SF density threshold */
    double Z_in_solar = P[i].Metallicity[0]/All.SolarAbundances[0], surfacedensity = MIN_REAL_NUMBER;
    /* now calculate probability of forming a sink seed particle */
    p = P[i].Mass / All.SeedSinkPerUnitMass; /* probability of forming a seed per unit mass [in code units] */
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    double Rcrit = ForceSoftening_KernelRadius(i); /* search radius of interest (note for adaptive softenings this will self-consistently take the kernel search radius of interest) */
    Z_threshold_solar = 0.1; /* based on Linhao's paper, we need to allow formation at somewhat higher metallicity or we tail to get BHs in the central density concentrations when they form */
    Rcrit = DMAX( Rcrit , 0.1/(UNIT_LENGTH_IN_KPC*All.cf_atime)); /* set a baseline Rcrit_min, otherwise we get statistics that are very noisy */
#if defined(SINK_CALC_DISTANCES) && !defined(SPECIAL_POINT_MOTION)
    if(P[i].Min_Distance_to_Sink < 10.*Rcrit) {return 0;} /* don't allow formation if there is already a sink nearby, akin to SF sink rules */
#endif
    surfacedensity = P[i].MencInRcrit / (M_PI*Rcrit*Rcrit) * UNIT_SURFDEN_IN_CGS * All.cf_a2inv; /* this is the -total- mass density inside the critical kernel radius Rcrit, evaluated within the tree walk */
    double Z_u = Z_in_solar/Z_threshold_solar, S_u = surfacedensity / surfacedensity_threshold_cgs;
    if(!isfinite(Z_u) || !isfinite(S_u) || (S_u < 0.01)) {return 0;}
    if(S_u < 3.5) {p *= 1 - exp(-S_u*S_u);} // quadratic cutoff at low densities: probability drops as S^(2), saturates at 1
    p /= 1 + Z_u + 0.5*Z_u*Z_u; // quadratic expansion of exponential cutoff: probability drops as Z^(-2) rather than exp(-Z), saturates at 1
#else
    surfacedensity = evaluate_NH_from_GradRho(P[i].GradRho,P[i].KernelRadius,CellP[i].Density,P[i].NumNgb,1,i) * UNIT_SURFDEN_IN_CGS; /* this gives the Sobolev-estimated column density of -gas- alone */
    if(surfacedensity>0.1*surfacedensity_threshold_cgs) {p *= (1-exp(-surfacedensity/surfacedensity_threshold_cgs)) * exp(-Z_in_solar/Z_threshold_solar);} else {p=0;} /* apply threshold metallicity and density cutoff */
#endif
#endif
    if(p > 12.) {p=1;} else {if(p > 1.e-4) {p=1-exp(-p);}}
    return p;
}



/* Routine to actually determine the SFR assigned to an individual gas particle at each time. i is the index. mode is normal [0] or for snapshot output [1], where the latter is included to make sure certain flags dont give misleading outputs */
double get_starformation_rate(int i, int mode)
{
    double rateOfSF,tsfr,y; y=0; int flag=1, j, k; /* flag to proceed to SFR calc */
    if(P[i].Mass <= 0 || CellP[i].Density <= 0) {flag=0;} /* zero-mass elements [for deletion] not eligible for SF */
#ifdef GALSF_SUBGRID_WINDS
    if(CellP[i].DelayTime > 0) {flag=0;} /* 'decoupled' wind elements not eligible for SF */
#endif
#ifdef SINK_WIND_SPAWN
    if(P[i].ID == All.SpawnedWindCellID) {flag=0;} /* spawned hyper-resolution elements not eligible for SF */
#endif
    if(All.ComovingIntegrationOn && CellP[i].Density < All.OverDensThresh) {flag=0;} /* below overdensity threshold required for SF */
    if(CellP[i].Density*All.cf_a3inv < All.PhysDensThresh) {flag=0;} /* below physical density threshold */
#ifdef GALSF_RESOLVEDISM_PHOTOION
    if(CellP[i].Ionized > 0) {flag=0;} /* ionized cells in HII regions cannot form stars */
#endif
#if defined(GALSF_SFR_VIRIAL_CRITERION_TIMEAVERAGED) && (GALSF_SFR_VIRIAL_SCALING <= 0)
    if(flag==0 && mode==0) {CellP[i].AlphaVirial_SF_TimeSmoothed=0;} /* for time-smoothed virial param, reset to nil if fall below threshold (not when only evaluating the rate for output) */
#endif
    tsfr = sqrt(All.PhysDensThresh / (CellP[i].Density * All.cf_a3inv)) * All.MaxSfrTimescale; /* set default SFR timescale to scale appropriately with the gas dynamical time */
    rateOfSF = P[i].Mass / tsfr; /* 'normal' sfr from density law above */
    if(tsfr<=0 || rateOfSF<=0 || flag==0) {return 0;} /* nonsense here, return 0 */
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    int sf_channel = sf_channel_for_cell(i);
    if(sf_channel == SF_CHANNEL_SINK) {return 0;} /* STARFORGE tier not implemented */
#endif
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
    if(resolvedism_popIII_cell(i)) {return resolvedism_popIII_sf_allowed_cell(i) ? rateOfSF : 0;} /* pristine gas: Pop III criterion in place of the Pop II/I ones, after the vetoes above */
#endif
    
#if defined(SINGLE_STAR_SINK_DYNAMICS) && defined(SINGLE_STAR_SINK_FORMATION)
    int cell_can_be_singlestar = is_particle_single_star_eligible(i); // call function to determine if we're actually eligible to be a true single-star element
#endif

#ifdef GALSF_EFFECTIVE_EQS /* do the SFR calc for the Springel-Hernquist EOS, before any 'fancy' sf criteria, when above-threshold, or else risk incorrect entropies */
    double factorEVP = pow(CellP[i].Density * All.cf_a3inv / All.PhysDensThresh, -0.8) * All.FactorEVP; /* evaporation factor */
    double egyhot = All.EgySpecSN / (1 + factorEVP) + All.EgySpecCold; /* specific energy of hot [volume-filling] phase gas */
    double ne_in = CellP[i].Ne, ne_out = ne_in; /* free electron fraction */
    double tcool = GetCoolingTime(egyhot, CellP[i].Density * All.cf_a3inv, ne_in, &ne_out, i, P, CellP); /* cooling time of two-phase mix */
    y = tsfr / tcool * egyhot / (All.FactorSN * All.EgySpecSN - (1 - All.FactorSN) * All.EgySpecCold); /* parameter */
    double cloudmass_fraction = (1 + 1 / (2 * y) - sqrt(1 / y + 1 / (4 * y * y))); /* quasi-equilibrium mass in cold phase */
    rateOfSF = (1 - All.FactorSN) * cloudmass_fraction * P[i].Mass / tsfr; /* SFR given by cold mass (less SNe-entrainment fraction) divided by tSFR */
    update_internalenergy_for_galsf_effective_eos(i,tcool,tsfr,cloudmass_fraction,rateOfSF); /* updates entropies for the effective equation-of-state */
#endif

    int exceeds_force_softening_threshold; exceeds_force_softening_threshold = 0; /* flag that notes if the density is so high such that gravity is non-Keplerian [inside of smallest force-softening limits] */
#if (SINGLE_STAR_SINK_FORMATION & 1024)
    if(DMIN(P[i].KernelRadius, 2.*P[i].Get_Particle_Size()) <= DMAX(All.MinKernelRadius, 2.*All.ForceSoftening[0])) {exceeds_force_softening_threshold=1;}
    if(mode == 0) {if(exceeds_force_softening_threshold) {return 10. * rateOfSF;}}
#endif

    /* compute various velocity-gradient terms which are potentially used in the various criteria below */
    double dv2abs=0, dv2abs_0=0, divv=0, gradv[9]={0}, cs_eff=0, vA=0, v_fast=0; /* calculate local velocity dispersion (including hubble-flow correction) in physical units */
    cs_eff=CellP[i].thermal_soundspeed(); vA=CellP[i].Alfven_speed(); /* specifically get the -isothermal- soundspeed and Alfven speed  (since we're doing a local Jeans analysis using these terms) [dont include terms like radiation pressure or cosmic ray pressure in the relevant speeds here] */
    v_fast=sqrt(cs_eff*cs_eff + vA*vA); /* calculate fast magnetosonic speed for use below */
    for(j=0;j<3;j++) {
        for(k=0;k<3;k++) {
            double vt = CellP[i].Gradients.Velocity[j][k]*All.cf_a2inv; /* physical velocity gradient */
            if(All.ComovingIntegrationOn) {if(j==k) {vt += All.cf_hubble_a;}} /* add hubble-flow correction */
            gradv[3*j + k]=vt; dv2abs+=vt*vt; if(j==k) {divv+=vt;} // save for possible use below
        }}
    dv2abs_0=dv2abs; // save for possible use below
#if defined(SINGLE_STAR_SINK_DYNAMICS) && defined(SINGLE_STAR_SINK_FORMATION) && ((defined(COOLING) && !defined(COOL_LOWTEMP_THIN_ONLY)) || defined(RT_INFRARED) || defined(EOS_GMC_BAROTROPIC)) // if we have to deal with optically-thick thermo
    double nHcgs = HYDROGEN_MASSFRAC * (CellP[i].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS);
    if(nHcgs > 1e13) {v_fast = DMIN(v_fast, 0.2/UNIT_VEL_IN_KMS);} // limiter to permit sink formation in simulations that really resolve the opacity limit and bog down when an optically-thick core forms. Modify this if you want to follow first collapse more/less - scale as c_s ~ n^(1/5)
#endif

#if defined(GALSF_SFR_VIRIAL_SCALING) /* apply standard virial-parameter criteria here. note that our definition of virial parameter here is ratio of [Kinetic+Internal Energy]/|Gravitational Energy| -- so <1=bound, >1=unbound, 1/2=bound-and-virialized, etc. */
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    if(sf_channel == SF_CHANNEL_SSP) { /* virial criterion: FIRE channel only */
#endif
    double v_eff_touse = v_fast;
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    v_eff_touse = cs_eff;
#endif
    double k_cs = 1. * v_eff_touse / (P[i].Get_Particle_Size()*All.cf_atime), alpha_crit; alpha_crit = 1.0; /* effective wavenumber for thermal+B-field+CR+whatever internal energy support, and threshold virial parameter */
#if defined(SINGLE_STAR_SINK_DYNAMICS) & !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(cell_can_be_singlestar) {k_cs *= M_PI;} // use a stricter version here, because the relevant pre-factor depends on whether we expect Jeans collapse at the thermal limit to be resolved or un-resolved
#endif
#if (GALSF_SFR_VIRIAL_SCALING >= 0)
    if(divv < 0) {dv2abs -= divv*divv/3.;} // this is mathematically identical to taking the Frobenius norm of the divergence-free (trace-free) part of the shear tensor instead of the whole tensor. when using the stricter criterion, if the gas is in inflow (divv<0), don't want to count the inflow motion itself against the virial criterion, since this could if close to free-fall artificially bias us against recognizing real star formation
#endif
    double Mach_eff_2=0, cs2_contrib=2.*k_cs*k_cs; Mach_eff_2=dv2abs/cs2_contrib; dv2abs+=2.*k_cs*k_cs; // account for thermal+magnetic pressure with standard Jeans criterion (k^2*cs^2 vs 4pi*G*rho) //
    double alpha_vir = dv2abs / (8.*M_PI * All.G * CellP[i].Density * All.cf_a3inv); // coefficient comes from different density profiles, assuming a constant velocity gradient tensor: 22.6=constant-density cube, 8pi[approximate]=constant-density sphere, e.g. rho~exp(-r^n) n={4,8,16,32,64}->{17.1,22.1,24.1,24.9,25.1,25.15} [approaches uniform-density sphere as n->infinity]
#if defined(GALSF_SFR_VIRIAL_CRITERION_TIMEAVERAGED) /* compute and prepare to use our time-rolling average virial criterion */
    double dtime = get_particle_timestep_in_physical(i); /* the physical time-step */
    double alpha_0=1./(1.+alpha_vir), dtau=DMIN(1.,DMAX(0.,exp(-(DMIN(DMAX(8.*dtime/tsfr,0.),20.))))); /* dimensionless units for below */
    double alpha_smoothed = DMIN(DMAX(CellP[i].AlphaVirial_SF_TimeSmoothed * dtau + alpha_0 * (1.-dtau) , 1.e-10), 1.); /* rolling time-averaged virial parameter */
    if(mode == 0) {CellP[i].AlphaVirial_SF_TimeSmoothed = alpha_smoothed;} /* the stored average advances once per timestep, not when only evaluating the rate for output */
    alpha_vir = 1./alpha_smoothed - 1.; /* use the rolling average below */
#endif
    if(exceeds_force_softening_threshold) {alpha_vir /= 10.;} /* account for gravitational softening effects here, making this threshold less steep */
#if (GALSF_SFR_VIRIAL_SCALING == -1)
    if((alpha_vir>alpha_crit) && (CellP[i].Density*All.cf_a3inv<100.*All.PhysDensThresh)) {rateOfSF *= 0.0015;} /* PFH: note the 100x threshold limit here is an arbitrary choice currently set -by hand- to prevent runaway densities from this prescription! */
#endif
#if (GALSF_SFR_VIRIAL_SCALING == 0)
    if(alpha_vir>alpha_crit) {rateOfSF=0;} /* simple 'hard' threshold here */
#endif
#if (GALSF_SFR_VIRIAL_SCALING == 1)
    rateOfSF *= exp(-1.4 * DMIN(DMIN(DMAX(sqrt(DMAX(MIN_REAL_NUMBER,alpha_vir)), 1.e-4), 1.e10),22.)); /* continuous cutoff of rateOfSF with increasing virial parameter as ~exp[-1.4*sqrt(alpha_vir)], following fitting function from Padoan 2012 [limit the values of sqrt(alpha_vir) here since we'll take an exponential so don't want a nan] */
#endif
#if (GALSF_SFR_VIRIAL_SCALING == 2)
    Mach_eff_2 = DMIN(DMAX(1.e-5, Mach_eff_2/3.), 1.e4); if(!isfinite(Mach_eff_2)) {Mach_eff_2=1.e4;}
    double S_ln=log(1.+Mach_eff_2/4.), S_crit=log(alpha_vir*(1.+2.*Mach_eff_2*Mach_eff_2/(1.+Mach_eff_2*Mach_eff_2))); // Mach_eff_2 is determined by the ratio of the kinetic to the thermal terms in the virial parameter, corrected to the 1D dispersion here
    rateOfSF *= 0.5 * exp(3.*S_ln/8.) * (1. + erf((S_ln-S_crit)/sqrt(2.*S_ln))); // multi-free-fall model, as in e.g. Federrath+Klessen 2012/2013 ApJ 761,156; 763,51 (similar to that implemented in e.g. Kretschmer+Teyssier 2020), based on the analytic models in Hopkins MNRAS 2013, 430 1653, with correct virial parameter [K+T used a definition which gives the wrong value for thermally-supported clouds]
#endif
#if (GALSF_SFR_VIRIAL_SCALING == 3)
    if(alpha_vir>alpha_crit) {rateOfSF *= 0.01;} /* Krumholz-McKee type model where assumed to be always 1% even above threshold */
#endif
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    }
#endif
#endif // virial sf criteria/scaling block

#if (SINGLE_STAR_SINK_FORMATION & 256) /* scale SFR to fraction of 'molecular' gas in cell */
    double ne=1, nh0=0, nHe0, nHepp, nhp, nHeII, temperature, mu_meanwt=1, rho=CellP[i].Density*All.cf_a3inv, u0=CellP[i].InternalEnergyPred; // pull various known thermal properties, prepare to extract others //
    temperature = ThermalProperties(u0, rho, i, &mu_meanwt, &ne, &nh0, &nhp, &nHe0, &nHeII, &nHepp, P, CellP); // get thermodynamic properties, like neutral fraction, temperature, etc, that we will use below //
    rateOfSF *= Get_Gas_Molecular_Mass_Fraction(i, temperature, nh0, ne, 0., P, CellP);
#endif

#if (SINGLE_STAR_SINK_FORMATION & 2) /* restrict to convergent flows */
#if defined(GALSF_RESOLVEDISM) && !defined(GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL)
    if(P[i].Particle_DivVel * All.cf_a2inv + (All.ComovingIntegrationOn ? 3*All.cf_hubble_a : 0) >= 0) {rateOfSF=0;} /* resolved ISM: simple div(v) < 0 check using existing Particle_DivVel */
#elif defined(SINGLE_STAR_SINK_DYNAMICS)
    if(divv >= 0) {rateOfSF=0;} /* diverging flow, no SF [simplest version of this] */
#else
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    if(sf_channel == SF_CHANNEL_STELLA) {if((GALSF_RESOLVEDISM_HYBRID_STELLA_SFR_CRITERION & 2) && (P[i].Particle_DivVel * All.cf_a2inv + (All.ComovingIntegrationOn ? 3*All.cf_hubble_a : 0) >= 0)) {rateOfSF=0;}} else /* Stella version on Stella cells */
#endif
    if(divv < 0) { // here need to more carefully account for the fact that we are not trying to capture laminar collapse, but whether a patch should or should not -fragment-
        /* double t_compression = -1./divv; if(t_compression < tsfr) {rateOfSF *= tsfr/t_compression;} // if you are collapsing or being externally compressed faster than the local dynamical time, allow SF to characteristically follow -that- timescale, to prevent runaway densities from appearing spuriously (will have no effect in single star runs since sf is deterministic and this normalization is set to infinity at the end) */
    } else {
        double dv_turb_est = sqrt(DMAX(dv2abs_0 - divv*divv/3., MIN_REAL_NUMBER)); // magnitude of Frobenius norm of the trace-free shear tensor. if we had perfectly isotropic turbulence, the rms value of this would be ~sqrt(8)*q, where q = <|dvi/dxj|^2>^(1/2). meanwhile the rms value of the divergence would be ~sqrt[3]*x, or ~sqrt[3/8]~0.6 times this value. so this gives us a reasonable guess of when divv is smaller than we would expect of rms fluctuations in an isotropic turbulent random field.
        if(P[i].Particle_DivVel>0 && 1./divv<tsfr && divv > 0.3*dv_turb_est) {rateOfSF=0;} // take a threshold which is ~(1/2) of the rms, corresponding to divergence being ~1% (0.2) or 3% (0.3) of the contribution to the Frobenius norm above: very low threshold to consider this, could easily raise it. also check against noise by confirming that the P[i].Particle_DivVel variable has the same sign. And require that the characteristic timescale for the velocity divergence to influence the density field is actually shorter than the gravitational collapse timescale.
    }
#endif
#endif

#if (SINGLE_STAR_SINK_FORMATION & 128) /* check that the velocity gradient is negative-definite, ie. converging along all principal axes, which is much stricter than div v < 0 */
    for(j=0;j<3;j++){ // symmetrize the velocity gradient
      for(k=0;k<j;k++){double temp = gradv[3*j + k]; gradv[3*j + k] = 0.5*(gradv[3*j + k] + gradv[3*k + j]); gradv[3*k + j] = 0.5*(temp + gradv[3*k + j]);}}
    gsl_matrix_view M = gsl_matrix_view_array(gradv, 3, 3); gsl_vector *eval1 = gsl_vector_alloc(3);
    gsl_eigen_symm_workspace *v = gsl_eigen_symm_alloc(3); gsl_eigen_symm(&M.matrix, eval1,  v);
    if(exceeds_force_softening_threshold==0) {for(k=0;k<3;k++) if(gsl_vector_get(eval1,k) >= 0) {rateOfSF=0;}} /* cannot apply this criterion when we exceed the limits where gravity is treated as fully-Newtonian, it will severely suppress 'true' collapse */
    gsl_eigen_symm_free(v); gsl_vector_free(eval1);
#endif

#if (SINGLE_STAR_SINK_FORMATION & 64) || defined(GALSF_RESOLVEDISM_SF_CRITERION) /* Stella: GALSF_RESOLVEDISM_SF_CRITERION; check if Jeans mass is low enough for conceivable formation of 'stars' */
#if defined(GALSF_RESOLVEDISM)
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    if(sf_channel == SF_CHANNEL_STELLA && (GALSF_RESOLVEDISM_HYBRID_STELLA_SFR_CRITERION & 64))
#endif
    { /* resolved ISM Jeans mass: M_J = pi^(5/2)/6 * cs^3 / (G^(3/2) * sqrt(rho)) */
        double rho_phys = CellP[i].Density * All.cf_a3inv;
        double cs = CellP[i].effective_soundspeed(); /* already physical */
        double MJ = 2.9155697 * cs*cs*cs / (pow(All.G, 1.5) * sqrt(rho_phys)); /* Jeans mass in code units */
        if(MJ >= All.FacSfThreshMJ * All.DesNumNgb * P[i].Mass) {rateOfSF=0;}
    }
#endif
#if !defined(GALSF_RESOLVEDISM) || defined(GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL)
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    if(sf_channel == SF_CHANNEL_SSP) { /* FIRE version on SSP cells */
#endif
    double cs_touse=cs_eff, MJ_crit=DMAX(DMIN(1.e6, 1.*P[i].Mass*UNIT_MASS_IN_SOLAR), 100.); /* for galaxy-scale SF, default to large ~1000 Msun threshold */
    if(exceeds_force_softening_threshold) {MJ_crit = DMAX(1.e6 , 100.*P[i].Mass*UNIT_MASS_IN_SOLAR);}
#if defined(SINGLE_STAR_SINK_DYNAMICS) && defined(SINGLE_STAR_SINK_FORMATION)
    if(cell_can_be_singlestar) {cs_touse=v_fast; MJ_crit=DMIN(1.e4, DMAX(1.e-3 , 100.*P[i].Mass*UNIT_MASS_IN_SOLAR));} /* for single-star formation use un-resolved Jeans mass criterion, with B+thermal pressure */
#endif
    double MJ_solar = 2.*pow(cs_touse*UNIT_VEL_IN_KMS/0.2,3)/sqrt(CellP[i].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS / (HYDROGEN_MASSFRAC*1.0e3));
    if(MJ_solar > MJ_crit) {rateOfSF=0;} /* if too massive Jeans mass, go no further */
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    }
#endif
#endif
#endif

#ifdef SINGLE_STAR_AND_SSP_HYBRID_MODEL
    if(cell_can_be_singlestar==0) {return rateOfSF;} // special call for our hybrid model - it's important that "sink-only" SF criteria fall below this line, otherwise wont be able to form stars in the more diffuse medium as you should
#endif
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    if(sf_channel != SF_CHANNEL_SINK) {return rateOfSF;} /* sink-only criteria below */
#endif
    
#ifdef GALSF_SFR_TIDAL_HILL_CRITERION /* check that the tidal tensor is negative-definite, ie. converging along all principal axes, indicating that we're dominating our environment gravitationally and are living in our own Hill sphere */
    if(exceeds_force_softening_threshold==0 && rateOfSF>0) {
        if(P[i].tidal_tensorps[0][0]+P[i].tidal_tensorps[1][1]+P[i].tidal_tensorps[2][2] >= 0) {rateOfSF=0;} else { /* first check the trace: if this is positive, overall divergence, one eigenvalue must be positive, so don't need to check individual eigenvalues */
            /* ok, the trace is negative, and SFR non-zero so its possible this could get through, and gravity sufficiently reliable to check individual eigenvalues */
            double h_i=ForceSoftening_KernelRadius(i), fac_self=-All.G*P[i].Mass*kernel_gravity(0.,1.,1.,1)/(h_i*h_i*h_i); /* add the self-contribution (tree loop currently excludes the self-self force, since not needed normally for gravity). tidal_tensorps already carries G */
            double tt[9]; for(j=0;j<3;j++) {for(k=0;k<3;k++) {tt[3*j+k] = P[i].tidal_tensorps[j][k]; if(j==k) {tt[3*j+k] += fac_self;}}} /* copy the tidal tensor to a convenient vector, adding the self-contribution since that is -definitely- potentially important for this self-gravity criterion. note the self-contribution is strictly diagonal for a spherically-symmetric softening */
            gsl_matrix_view m = gsl_matrix_view_array(tt, 3, 3); gsl_vector *eval = gsl_vector_alloc(3); /* set up our workspace */
            gsl_eigen_symm_workspace *w = gsl_eigen_symm_alloc(3); gsl_eigen_symm(&m.matrix, eval,  w); /* allocate and solve for the eigenvalues */
            for(k=0; k<3; k++) {if(gsl_vector_get(eval,k) >= 0) {rateOfSF=0;}} /* this returns the three eigenvalues, check each of them, if any is >= 0, we set the SFR=0 */
            gsl_eigen_symm_free(w); gsl_vector_free(eval); /* free the structures */
        }
    }
#endif

#if (SINGLE_STAR_SINK_FORMATION & 4) /* restrict to local density/potential maxima */
    if(CellP[i].Density_Relative_Maximum_in_Kernel > 0) {rateOfSF=0;}
#endif

#if (SINGLE_STAR_SINK_FORMATION & 8) /* restrict to cell which neither 'sees' or 'is seen by' a sink too close */
    if(P[i].Sink_Ngb_Flag) {rateOfSF=0;} /* cell cannot be 'seen' by -any- sink as a potential interacting neighbor */
    if(P[i].Min_Distance_to_Sink < DMAX(P[i].KernelRadius, SinkParticle_GravityKernelRadius)) {rateOfSF=0;} /* cell does not overlap with a sink, nor lie within its softening: the Sink_Ngb_Flag test, but from the gravity walk over every sink, so it holds while that sink is inactive */
#ifdef SINK_OPACITY_LIMIT_THERMODYNAMICS // the run follows gas to the opacity limit; same condition as the capture test in sink.cc
    if(P[i].Min_Distance_to_Sink * All.cf_atime * UNIT_LENGTH_IN_AU < 0.1) {rateOfSF=0;} /* distance to nearest sink is much greater than the size of a Larson core (at least a few AU), else the core should be accreted by the pre-existing protostar star */
#endif
#endif

#if (SINGLE_STAR_SINK_FORMATION & 16) /* restrict to cells which have a local SF time or free-fall time shorter than their free-fall time onto the nearest sink */
    if(DMIN(P[i].Min_Sink_Approach_Time, P[i].Min_Sink_Freefall_time) < tsfr) {rateOfSF=0;}
#endif



#if defined(SINGLE_STAR_SINK_DYNAMICS) && defined(SINGLE_STAR_SINK_FORMATION)
    rateOfSF *= 1.0e20; /* make sink formation guaranteed to happen, where it can, by setting rate super-high if non-zero */
#endif
    return rateOfSF; /* finally, we have a SFR! */
}



#ifdef GALSF_EFFECTIVE_EQS
/* compute the 'effective eos' cooling/heating, including thermal feedback sources, here */
void update_internalenergy_for_galsf_effective_eos(int i, double tcool, double tsfr, double cloudmass_fraction, double rateOfSF)
{
    double dtime = get_particle_timestep_in_physical(i); /*  the actual time-step */
    double x = cloudmass_fraction, factorEVP = pow(CellP[i].Density * All.cf_a3inv / All.PhysDensThresh, -0.8) * All.FactorEVP, trelax = tsfr * (1 - x) / x / (All.FactorSN * (1 + factorEVP));
    double egyhot = All.EgySpecSN / (1 + factorEVP) + All.EgySpecCold, egyeff = egyhot * (1 - x) + All.EgySpecCold * x, egycurrent = CellP[i].InternalEnergy, ne, ne_out;
    ne=1.0; ne_out=ne;

#if defined(SINK_THERMALFEEDBACK)
    if((CellP[i].Injected_Sink_Energy > 0) && (P[i].Mass>0))
    {
        egycurrent += CellP[i].Injected_Sink_Energy / P[i].Mass;
        if(egycurrent > egyeff)
        {
            tcool = GetCoolingTime(egycurrent, CellP[i].Density * All.cf_a3inv, ne, &ne_out, i, P, CellP);
            if(tcool < trelax && tcool > 0) trelax = tcool;
        }
        CellP[i].Injected_Sink_Energy = 0;
    }
#endif

    /* now update the thermal variables */
    CellP[i].InternalEnergy = (egyeff + (egycurrent - egyeff) * exp(-dtime / trelax));
    CellP[i].InternalEnergyPred = CellP[i].InternalEnergy;
    set_eos_pressure(i, P, CellP);
    //CellP[i].dInternalEnergy = 0;
    CellP[i].DtInternalEnergy = 0; /* HERE, it's ok, b/c effective EOS is designed to model new pressure even under compressions,
                                 (since we're zero'ing the second-half-step from the hydro step) */
}
#endif // GALSF_EFFECTIVE_EQS //




/* parent routine for star formation. for 'effective equation of state' models for star-forming gas, this also updates their effective EOS parameters */
void star_formation_parent_routine(void)
{
    int i, bin, flag, stars_spawned, tot_spawned, stars_converted, tot_converted, number_of_stars_generated;
    unsigned int bits; double dtime, mass_of_star, p, prob, rate_in_msunperyear, sfrrate, totsfrrate, sum_sm, total_sm, sm=0, rate, sum_mass_stars, total_sum_mass_stars;
#if defined(SINK_SEED_FROM_LOCALGAS) || defined(SINGLE_STAR_SINK_DYNAMICS)
    int num_sink_formed=0, tot_sink_formed=0;
#endif
    for(bin = 0; bin < TIMEBINS; bin++) {if(TimeBinActive[bin]) {TimeBinSfr[bin] = 0;}}
    stars_spawned = stars_converted = 0; sum_sm = sum_mass_stars = 0;
    int stars_awaiting_imf_draw = 0; (void)stars_awaiting_imf_draw; /* spawned, kept or removed again by assign_stellar_masses() */
#ifdef GHOSDT_G0_CR
    std::vector<int> ghosdt_converted; /* gas-block slots converted this call */
#endif
    for(bits = 0; GALSF_GENERATIONS > (1 << bits); bits++);

#ifdef GALSF_RESOLVEDISM
    int sf_buf_size = 64, n_sf_local = 0;
    double *sf_x = NULL, *sf_y = NULL, *sf_z = NULL, *sf_u = NULL, *sf_rho = NULL, *sf_mstar = NULL, *sf_Z = NULL, *sf_T = NULL;
    long long *sf_id = NULL;
    sf_x = (double *)mymalloc_movable(&sf_x, "sf_x", sf_buf_size * sizeof(double));
    sf_y = (double *)mymalloc_movable(&sf_y, "sf_y", sf_buf_size * sizeof(double));
    sf_z = (double *)mymalloc_movable(&sf_z, "sf_z", sf_buf_size * sizeof(double));
    sf_u = (double *)mymalloc_movable(&sf_u, "sf_u", sf_buf_size * sizeof(double));
    sf_rho = (double *)mymalloc_movable(&sf_rho, "sf_rho", sf_buf_size * sizeof(double));
    sf_mstar = (double *)mymalloc_movable(&sf_mstar, "sf_mstar", sf_buf_size * sizeof(double));
    sf_Z = (double *)mymalloc_movable(&sf_Z, "sf_Z", sf_buf_size * sizeof(double));
    sf_T = (double *)mymalloc_movable(&sf_T, "sf_T", sf_buf_size * sizeof(double));
    sf_id = (long long *)mymalloc_movable(&sf_id, "sf_id", sf_buf_size * sizeof(long long));
#endif
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
    std::vector<double> sf_event_mass; /* stellar masses [Msun] formed by one SF event */
#endif

    for (int i : ActiveParticleList)
    {
        if((P[i].Type == 0)&&(P[i].Mass>0))
        {
            CellP[i].Sfr = 0; flag = 1; /* will be reset below if flag==0, but default to flag = 1 (non-eligible) */
            dtime = get_particle_timestep_in_physical(i); /*  the actual time-step */
            
            /* check whether an initial (not fully-complete!) conditions for star formation are fulfilled for a given particle */
            if(CellP[i].Density * All.cf_a3inv >= All.PhysDensThresh) {flag = 0;} // if sufficiently dense, go forward into SF routine //
            if(All.ComovingIntegrationOn) {if(CellP[i].Density < All.OverDensThresh) {flag = 1;}} // (additional density check for cosmological runs) //
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
            /* Isolated SN/wind test: only the designated site particles (IDs 1..TestNumStars,
               untouched by prior SF) are eligible for SF; each gate closes after its first SF
               event via ID_generation — exactly TestNumStars stars per run (default 1; >1 =
               clustered-event tests, e.g. simultaneous overlapping SNe for the per-event
               FB-serialization regression). Mass set via the IMF override below. */
            if(All.TestStarMass > 0) {
                int n_sites = (All.TestNumStars > 0) ? All.TestNumStars : 1;
                if(P[i].ID >= 1 && P[i].ID <= (MyIDType)n_sites && P[i].ID_generation == 0) {flag = 0;}
                else {flag = 1;}
            }
#endif

#ifdef GALSF_SUBGRID_WINDS
            if(CellP[i].DelayTime > 0) {flag=1; CellP[i].DelayTime -= dtime;} /* no star formation for particles in the wind; update our wind delay-time calculations */
            if((CellP[i].DelayTime < 0) || (CellP[i].Density*All.cf_a3inv < All.WindFreeTravelDensFac*All.PhysDensThresh)) {CellP[i].DelayTime=0;}
#endif
#ifdef GALSF_FB_TURNOFF_COOLING
            if(CellP[i].DelayTimeCoolingSNe > 0) {flag=1; CellP[i].DelayTimeCoolingSNe -= dtime;} /* no star formation for particles in the wind; update our wind delay-time calculations */
#endif
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
            if(CellP[i].IMFSpawnBlock) {flag=1;} /* recently spawned a star — wait for density recomputation */
            if(CellP[i].SFCooldown > 0 && IMF_AccretionModeParam != 1) { /* t_ff cooldown after a spawn */
                int above_cut = 0; /* the density cut is a hard cut: a cell above nHcutoffSF forms its star whether or not it cools down */
#ifdef GALSF_RESOLVEDISM_SF_INSTANT_CUTOFF
                above_cut = (CellP[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS * HYDROGEN_MASSFRAC / PROTONMASS_CGS > All.nHcutoffSF);
#ifdef GALSF_RESOLVEDISM_PHOTOION
                if(CellP[i].Ionized > 0) {above_cut = 0;} /* the cut does not force ionised cells */
#endif
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
                if(resolvedism_popIII_cell(i)) {above_cut = 0;}
#endif
#endif
                if(!above_cut) {flag=1;}
                CellP[i].SFCooldown -= dtime; if(CellP[i].SFCooldown < 0) {CellP[i].SFCooldown = 0;}
            }
#endif

            if((flag == 0)&&(dtime>0))        /* active star formation (upon start-up, we need to protect against dt==0) */
            {
                /* Alright, now we consider the actual gas-to-star particle conversion and associated steps */
                sm = get_starformation_rate(i, 0) * dtime; // expected stellar mass formed this timestep (this also updates entropies for the effective equation-of-state model) //
                p = sm / P[i].Mass;
                double pfac = 1.-exp(-p);
                if(p<0.1) {pfac=p*(1.-0.5*p*(1.-p/3.));} // avoids this accidentally setting to 0 if p is small, from floating-point errors
                sum_sm += P[i].Mass * pfac;
                
                /* the upper bits of the gas particle ID store how many stars this gas particle gas already generated */
                if(bits == 0) {number_of_stars_generated = 0;} else {number_of_stars_generated = (P[i].ID >> (sizeof(MyIDType) * 8 - bits));}
                
                mass_of_star = P[i].Mass / (GALSF_GENERATIONS - number_of_stars_generated);
                if(number_of_stars_generated >= GALSF_GENERATIONS-1) mass_of_star=P[i].Mass;
                
                CellP[i].Sfr = sm / dtime * UNIT_MASS_IN_SOLAR / UNIT_TIME_IN_YR;
                if(dtime>0) {TimeBinSfr[P[i].TimeBin] += CellP[i].Sfr;}
                
                prob = P[i].Mass / mass_of_star * pfac;

#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
                int sf_one_star = 0; /* forced or test star: exactly one, mass M_drawn_imf */
                /* LYRA-style: draw stellar mass FIRST, then compute probability.
                 * P = (M_cell / M_star) * pfac  (Gutcke+ 2021, eq. 3).
                 * Massive stars have low P; low-mass stars have high P.
                 * SFR is conserved on average: <M_star * P> = M_cell * pfac. */
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                int sf_channel = sf_channel_for_cell(i);
                double M_drawn_imf = 0, m_drawn_code = 0;
                unsigned long long imf_rng = resolvedism_rng_seed(i, RESOLVEDISM_RNG_DRAW_IMF_MASS); /* rank-independent per-event stream */
                if(sf_channel == SF_CHANNEL_STELLA) { /* SSP cells keep the FIRE probability */
                    M_drawn_imf = draw_one_mass_from_kroupa_IMF(&imf_rng);
                    m_drawn_code = M_drawn_imf / UNIT_MASS_IN_SOLAR;
                    prob = (P[i].Mass / m_drawn_code) * pfac;
                }
#else
                unsigned long long imf_rng = resolvedism_rng_seed(i, RESOLVEDISM_RNG_DRAW_IMF_MASS); /* rank-independent per-event stream */
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
                int popIII_draw = resolvedism_popIII_cell(i);
                double M_drawn_imf = popIII_draw ? resolvedism_draw_popIII_mass(&imf_rng) : draw_one_mass_from_kroupa_IMF(&imf_rng);
#else
                double M_drawn_imf = draw_one_mass_from_kroupa_IMF(&imf_rng);
#endif
                double m_drawn_code = M_drawn_imf / UNIT_MASS_IN_SOLAR;
                prob = (P[i].Mass / m_drawn_code) * pfac;
#endif
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                /* Override IMF draw with the user-specified test star mass for the site particles (one-shot each) */
                {
                    int n_sites = (All.TestNumStars > 0) ? All.TestNumStars : 1;
                    if(All.TestStarMass > 0 && P[i].ID >= 1 && P[i].ID <= (MyIDType)n_sites && P[i].ID_generation == 0) {
                        M_drawn_imf = All.TestStarMass;  /* per-site masses: staggered lifetimes -> subsequent-injection tests */
                        if(P[i].ID == 2 && All.TestStarMass2 > 0) {M_drawn_imf = All.TestStarMass2;}
                        if(P[i].ID == 3 && All.TestStarMass3 > 0) {M_drawn_imf = All.TestStarMass3;}
                        m_drawn_code = M_drawn_imf / UNIT_MASS_IN_SOLAR;
                        prob = 2.0; sf_one_star = 1; /* always succeeds the random check below */
                    }
                }
#endif
#endif

#ifdef GALSF_RESOLVEDISM_SF_INSTANT_CUTOFF
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                if(sf_channel == SF_CHANNEL_STELLA)
#endif
                {double nH = CellP[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS * HYDROGEN_MASSFRAC / PROTONMASS_CGS;
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
                if(popIII_draw) {nH = 0;} /* Pop III cells form only through their own criterion */
#endif
                int cutoff_veto = (P[i].Mass <= 0); /* the vetoes of get_starformation_rate that the forced path would bypass */
#ifdef GALSF_RESOLVEDISM_PHOTOION
                if(CellP[i].Ionized > 0) {cutoff_veto = 1;}
#endif
#ifdef SINK_WIND_SPAWN
                if(P[i].ID == All.SpawnedWindCellID) {cutoff_veto = 1;}
#endif
                if(nH > All.nHcutoffSF && prob < 2.0 && !cutoff_veto) { /* instant SF above density cutoff */
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
                    /* forced formation skips the 1/M acceptance: redraw by number (accept mass-weighted draw with M_min/M) */
                    double m_lo = DMAX(All.IMFSampleMinMass, 0.08);
                    do {M_drawn_imf = draw_one_mass_from_kroupa_IMF(&imf_rng);} while(resolvedism_rng_uniform(&imf_rng) > m_lo / M_drawn_imf);
                    m_drawn_code = M_drawn_imf / UNIT_MASS_IN_SOLAR; sf_one_star = 1;
#endif
                    prob = 2.0;}}
#endif

#if defined(METALS) && defined(GALSF_EFFECTIVE_EQS) // does instantaneous enrichment //
                static constexpr uint64_t SF_ENRICHMENT_RNG_SALT = gizmo_loop_rng_salt("star_formation_enrichment");
                double w = particle_random_number(i, SF_ENRICHMENT_RNG_SALT, (uint64_t)All.Ti_Current, 0);
                P[i].Metallicity[0] += w * All.SolarAbundances[0] * pfac;
                if(NUM_METAL_SPECIES>=10) {int k; for(k=1;k<NUM_METAL_SPECIES;k++) {P[i].Metallicity[k] += w * All.SolarAbundances[k] * pfac;}}
#endif
                
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
                unsigned long long sf_rng = resolvedism_rng_seed(i, RESOLVEDISM_RNG_DRAW_SF_ACCEPT);
                int n_sf_event = 0;
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                if(sf_channel != SF_CHANNEL_STELLA) {sf_event_mass.assign(1, M_drawn_imf); n_sf_event = (resolvedism_rng_uniform(&sf_rng) < prob);} else
#endif
                if(sf_one_star) {sf_event_mass.assign(1, M_drawn_imf); n_sf_event = 1;}
                else if(IMF_AccretionModeParam == 1) {sf_event_mass.assign(1, M_drawn_imf); n_sf_event = (resolvedism_rng_uniform(&sf_rng) < prob);} /* mode 1: at most one star per cell and step */
                else {
                    double sf_M_lo = DMAX(All.IMFSampleMinMass, 0.08);
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
                    if(popIII_draw) {sf_M_lo = All.PopIII_IMF_Mmin;}
                    auto sf_draw = [&]() {return popIII_draw ? resolvedism_draw_popIII_mass(&imf_rng) : draw_one_mass_from_kroupa_IMF(&imf_rng);};
#else
                    auto sf_draw = [&]() {return draw_one_mass_from_kroupa_IMF(&imf_rng);};
#endif
                    n_sf_event = resolvedism_sf_event(P[i].Mass * pfac * UNIT_MASS_IN_SOLAR, sf_M_lo, M_drawn_imf, sf_draw, [&]() {return resolvedism_rng_uniform(&sf_rng);}, sf_event_mass);
                }
                for(int k_sf = 0; k_sf < n_sf_event && P[i].Type == 0; k_sf++)    /* ok, make a star */
#else
                static constexpr uint64_t STAR_FORMATION_RNG_SALT = gizmo_loop_rng_salt("star_formation");
                if(particle_random_number(i, STAR_FORMATION_RNG_SALT, (uint64_t)All.Ti_Current, 0) < prob)    /* ok, make a star */
#endif
                {
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
                    M_drawn_imf = sf_event_mass[k_sf]; m_drawn_code = M_drawn_imf / UNIT_MASS_IN_SOLAR;
#endif
#ifdef SINK_SEED_FROM_LOCALGAS
                    /* before making a star, assess whether or not we can instead make a sink seed particle */
                    p = return_probability_of_this_forming_sink_from_seed_model(i);
                    static constexpr uint64_t SINK_SEED_CHOICE_RNG_SALT = gizmo_loop_rng_salt("sink_seed_instead_of_star");
                    if(particle_random_number(i, SINK_SEED_CHOICE_RNG_SALT, (uint64_t)All.Ti_Current, 0) < p)
                    {
                        /* make a sink particle */
                        P[i].Mass = CellP[i].Mass; /* sync mass before type conversion */
                        P[i].Type = 5;
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                        P[i].StarModel = STAR_MODEL_STARFORGE_SINK;
#endif
                        TimeBinCountGas[P[i].TimeBin]--;
                        num_sink_formed++;
                        Stars_converted++;
                        stars_converted++;
#ifdef GHOSDT_G0_CR
                        ghosdt_converted.push_back(i);
#endif
                        set_particle_formation_time(i, All.Time);
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                        /* TestStarInitAgeYr>0 (B10 AGB test, 2026-07-28): back-date the birth
                         * time so the star BEGINS at the given age -- evolution (winds, AGB
                         * superwind, death) then proceeds NATURALLY from that phase. Campaign
                         * rule honored: no force-firing of AGB events; we only move the clock. */
                        if(All.TestStarInitAgeYr > 0) {P[i].FormationTime = All.Time - All.TestStarInitAgeYr / (UNIT_TIME_IN_GYR * 1.0e9);}
#endif

                        
                        P[i].Sink_Mass = All.SeedSinkMass;
                        if(All.SeedSinkMassSigma > 0)
                        {
                            P[i].Sink_Mass = pow( 10., log10(All.SeedSinkMass) + gizmo_gpu_rand_gaussian(particle_event_rng_key(i), gizmo_rng_event_counter(SINK_SEED_MASS_RNG_SALT, (uint64_t)All.Ti_Current, 0)) * All.SeedSinkMassSigma );
                        }
                        P[i].Sink_Formation_Mass = P[i].Mass; // save the mass we had at the time of sink formation, because we will use this later to understand how the sink has grown

                        if(p>1) P[i].Sink_Mass *= p; /* assume multiple seeds in particle merge */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                        P[i].Mass = CellP[i].MassTrue + CellP[i].dMass;
#endif
#ifdef SINK_INCREASE_DYNAMIC_MASS
                        P[i].Mass *= SINK_INCREASE_DYNAMIC_MASS; CellP[i].Mass = P[i].Mass;
#endif
#ifdef SINK_ALPHADISK_ACCRETION
                        P[i].Sink_Mass_Reservoir = All.SeedReservoirMass;
#endif
#if defined(SINK_SWALLOWGAS) && !defined(SINK_GRAVCAPTURE_GAS)
                        P[i].Sink_AccretionDeficit = 0;
#endif
#if defined(SINK_FOLLOW_ACCRETED_ANGMOM)
                        double sink_mu=2.0*particle_random_number(i, NEW_SINK_SPIN_RNG_SALT, (uint64_t)All.Ti_Current, 0)-1.0, sink_phi=2*M_PI*particle_random_number(i, NEW_SINK_SPIN_RNG_SALT, (uint64_t)All.Ti_Current, 1), sink_sin=sqrt(1-sink_mu*sink_mu);
                        double spin_prefac = All.G * P[i].Sink_Mass / C_LIGHT_CODE; // assume initially maximally-spinning BH with random orientation
                        P[i].Sink_Specific_AngMom[0]=spin_prefac * sink_sin*cos(sink_phi); P[i].Sink_Specific_AngMom[1]=spin_prefac * sink_sin*sin(sink_phi); P[i].Sink_Specific_AngMom[2]=spin_prefac * sink_mu;
#endif
#ifdef SINK_WIND_SPAWN
                        P[i].unspawned_wind_mass = 0;
#ifdef SINGLE_STAR_FB_JETS
                        P[i].unspawned_jet_mass = 0;
#endif
#endif
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION) && defined(SINGLE_STAR_FB_WINDS) /* both guard the wind_mode fields */
                        P[i].wind_mode = 0; P[i].wind_mode_change_time = All.Time; /* persistent state the spawning hysteresis reads: a recycled slot must not inherit the previous star's channel */
#endif
#ifdef SINK_COUNTPROGS
                        P[i].Sink_CountProgs = 1;
#endif
#ifdef SINK_GRAVCAPTURE_FIXEDSINKRADIUS
                        P[i].SinkRadius = ForceSoftening_KernelRadius(i);
#endif
                        P[i].Sink_Mdot = 0;
                        P[i].DensityAroundParticle = CellP[i].Density;
                    } else {
#endif /* closes ifdef(SINK_SEED_FROM_LOCALGAS) */

#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                        if(sf_channel == SF_CHANNEL_STELLA)
#endif
                        /* === LYRA-style: always spawn, accretion walk fills mass === */
                        /* M_drawn_imf was drawn before the probability check above */
                        {
                            if(NumPart + stars_spawned >= All.MaxPart) {
                                PRINT_WARNING("On Task=%d with NumPart=%d we try to spawn %d particles. No space left (All.MaxPart=%d)",ThisTask, NumPart, stars_spawned, All.MaxPart);
                                fflush(stdout); endrun(8888);
                            }
                            int ns = NumPart + stars_spawned;
                            P[ns] = P[i]; /* copy all properties from parent gas cell */
#ifdef KETJU_TYPE4_STARS
                            P[ns].KetjuTreeMass = 0; /* no gravity call as a star yet */
#endif
                            /* give the star a unique ID: use child-number system like mesh split */
                            P[ns].ID_child_number = P[i].ID_child_number + (MyIDType)(1 << ((int)P[i].ID_generation));
                            P[i].ID_generation = P[i].ID_generation + 1;
                            if(P[i].ID_generation > 30) {P[i].ID_generation = 0;}
                            P[ns].ID_generation = P[i].ID_generation; /* parent's incremented generation, keeps keys unique (STL-148) */
                            P[ns].Type = 4;
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                            P[ns].StarModel = STAR_MODEL_STELLA;
                            P[ns].StellaFBEvent_ThisTimeStep = 0;
#endif
                            P[ns].Mass = 0; /* all its mass comes from the donors in the accretion walk */
                            set_particle_formation_time(ns, All.Time);
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                        /* TestStarInitAgeYr>0 (B10 AGB test, 2026-07-28): back-date the birth
                         * time so the star BEGINS at the given age -- evolution (winds, AGB
                         * superwind, death) then proceeds NATURALLY from that phase. Campaign
                         * rule honored: no force-firing of AGB events; we only move the clock. */
                        if(All.TestStarInitAgeYr > 0) {P[ns].FormationTime = All.Time - All.TestStarInitAgeYr / (UNIT_TIME_IN_GYR * 1.0e9);}
#endif

#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                            P[ns].DensityAroundParticle = CellP[i].Density;
#endif
                            P[ns].FormationDensity = CellP[i].Density * All.cf_a3inv; /* physical density at formation */
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
                            P[ns].BirthMetallicity = P[ns].Metallicity[0];
#endif
                            P[ns].sampled = 0; /* needs accretion walk in assign_stellar_masses() */
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
                            P[ns].PopIIIStar = popIII_draw;
                            if(popIII_draw) {printf("POPIII SF: Task=%d ID=%llu M_drawn=%.2f nH=%.3e xH2=%.3e Z=%.3e ionized=%d T=%.1f\n", ThisTask, (unsigned long long)P[ns].ID, M_drawn_imf,
                                CellP[i].nHcgs(), CellP[i].TracAbund[IH2], P[i].Metallicity[0], SF_LOG_IONIZED(i), SF_LOG_TEMP(i));}
#endif
                            P[ns].MstarSampleIMF[0] = M_drawn_imf; /* target mass in solar masses */
                            {int jj; for(jj=1; jj<N_STELLAR_MASS; jj++) P[ns].MstarSampleIMF[jj]=0;}
                            /* Link into active/timebin lists */
                            ActiveParticleList.push_back(ns); NumForceUpdate++;
                            TimeBinCount[P[ns].TimeBin]++;
                            PrevInTimeBin[ns] = i; NextInTimeBin[ns] = NextInTimeBin[i];
                            if(NextInTimeBin[i] >= 0) {PrevInTimeBin[NextInTimeBin[i]] = ns;}
                            NextInTimeBin[i] = ns;
                            if(LastInTimeBin[P[i].TimeBin] == i) {LastInTimeBin[P[i].TimeBin] = ns;}
                            /* DON'T subtract mass from parent — accretion walk handles all cells equally */
                            sum_mass_stars += m_drawn_code;
#ifdef GALSF_RESOLVEDISM
                            if(n_sf_local >= sf_buf_size) { sf_buf_size *= 2;
                                sf_x=(double*)myrealloc_movable(sf_x,sf_buf_size*sizeof(double)); sf_y=(double*)myrealloc_movable(sf_y,sf_buf_size*sizeof(double));
                                sf_z=(double*)myrealloc_movable(sf_z,sf_buf_size*sizeof(double)); sf_u=(double*)myrealloc_movable(sf_u,sf_buf_size*sizeof(double));
                                sf_rho=(double*)myrealloc_movable(sf_rho,sf_buf_size*sizeof(double)); sf_mstar=(double*)myrealloc_movable(sf_mstar,sf_buf_size*sizeof(double));
                                sf_Z=(double*)myrealloc_movable(sf_Z,sf_buf_size*sizeof(double)); sf_T=(double*)myrealloc_movable(sf_T,sf_buf_size*sizeof(double));
                                sf_id=(long long*)myrealloc_movable(sf_id,sf_buf_size*sizeof(long long)); }
                            sf_x[n_sf_local]=P[ns].Pos[0]; sf_y[n_sf_local]=P[ns].Pos[1]; sf_z[n_sf_local]=P[ns].Pos[2];
                            sf_u[n_sf_local]=CellP[i].InternalEnergyPred; sf_rho[n_sf_local]=CellP[i].Density;
                            sf_mstar[n_sf_local]=M_drawn_imf; sf_Z[n_sf_local]=P[ns].Metallicity[0];
                            sf_T[n_sf_local]=SF_LOG_TEMP(i); sf_id[n_sf_local]=(long long)P[ns].ID; n_sf_local++;
#endif
                            /* defer tree insertion until after accretion walk sets real mass */
                            P[ns].MstarSampleIMF[1] = (double)i; /* store parent index for deferred tree insertion */
                            P[ns].MstarSampleIMF[3] = SF_LOG_TEMP(i); /* formation temperature [K] for SFinfo log */
                            CellP[i].IMFSpawnBlock = 1; /* block SF on this cell until density is recomputed */
                            if(All.SFCooldownFreeFallFraction > 0 && IMF_AccretionModeParam != 1) {CellP[i].SFCooldown = All.SFCooldownFreeFallFraction * sqrt(3.*M_PI / (32.*All.G * CellP[i].Density * All.cf_a3inv));} /* physical t_ff */
                            stars_spawned++; stars_awaiting_imf_draw++;
                        }
#endif
#if !defined(GALSF_RESOLVEDISM_SAMPLE_IMF) || defined(GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL)
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                        else { /* SSP channel: generic FIRE spawn */
#endif
                        
                    int i_star = i;
                    if(number_of_stars_generated == (GALSF_GENERATIONS - 1))
                    {
                        /* here we turn the gas particle itself into a star, so only change attributes, not the number of total particles */
                        ESTEP_BOOK(EBK_SF_TH_LOCKED, -P[i].Mass * CellP[i].InternalEnergy); ESTEP_BOOK(EBK_SF_MAG_LOCKED, -estep_cell_mag_energy(i));
                        Stars_converted++;
                        stars_converted++;
#ifdef GHOSDT_G0_CR
                        ghosdt_converted.push_back(i);
#endif
                        TimeBinCountGas[P[i].TimeBin]--;
                        TimeBinSfr[P[i].TimeBin] -= CellP[i].Sfr;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                        P[i_star].Mass = CellP[i].MassTrue + CellP[i].dMass; CellP[i_star].Mass = P[i_star].Mass;
#endif
                    } else {
                        /* here we spawn a new star particle, so have to do some extra work to note that the total number of particles in the code is modified, and create the new particle */
                        i_star = NumPart + stars_spawned;
                        if(i_star >= All.MaxPart)
                        {
                            PRINT_WARNING("On Task=%d with NumPart=%d we try to spawn %d particles. Sorry, no space left...(All.MaxPart=%d)",ThisTask, NumPart, stars_spawned, All.MaxPart);
                            fflush(stdout);
                            endrun(8888);
                        }
                        P[i_star] = P[i]; // copy the entire structure to the new particle, needed to initialize
#ifdef KETJU_TYPE4_STARS
                        P[i_star].KetjuTreeMass = 0; /* no gravity call as a star yet */
#endif
                        ActiveParticleList.push_back(i_star);
                        NumForceUpdate++;
                        TimeBinCount[P[i_star].TimeBin]++;
                        PrevInTimeBin[i_star] = i;
                        NextInTimeBin[i_star] = NextInTimeBin[i];
                        if(NextInTimeBin[i] >= 0) {PrevInTimeBin[NextInTimeBin[i]] = i_star;}
                        NextInTimeBin[i] = i_star;
                        if(LastInTimeBin[P[i].TimeBin] == i) {LastInTimeBin[P[i].TimeBin] = i_star;}
                        P[i_star].ID_child_number = P[i].ID_child_number + (MyIDType)(1 << ((int)P[i].ID_generation)); // particle 'i' retains its child number; this ensures uniqueness
                        P[i].ID_generation = P[i].ID_generation + 1;
                        if(P[i].ID_generation > 30) {P[i].ID_generation=0;} // roll over at 32 generations (unlikely to ever reach this)
                        P[i_star].ID_generation = P[i].ID_generation; // ok, all set!
                        P[i_star].Mass = mass_of_star; CellP[i_star].Mass = P[i_star].Mass;
                        ESTEP_BOOK(EBK_SF_TH_LOCKED, -P[i_star].Mass * CellP[i].InternalEnergy); /* star leaves with the parent's velocity */
                        P[i].Mass -= P[i_star].Mass; CellP[i].Mass = P[i].Mass;
                        if(P[i].Mass<0) {P[i].Mass=0;} CellP[i].Mass = P[i].Mass;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                        CellP[i].MassTrue -= P[i_star].Mass;
                        if(CellP[i].MassTrue<0) {CellP[i].MassTrue=0;}
#endif
                        force_add_element_to_tree(i, i_star);
                        stars_spawned++;
                    }

                        /* ok, we're going to make a star!  -- assign all the properties we need now */
                        sum_mass_stars += P[i_star].Mass;
                        set_particle_formation_time(i_star, All.Time);
#if defined(GALSF_SFR_IMF_VARIATION) || defined(GALSF_SFR_IMF_SAMPLING)
                        /* if we're allowing for a variable IMF, this is where we will calculate the IMF properties produced from the gas forming stars */
                        assign_imf_properties_from_starforming_gas(i, i_star);
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                        P[i_star].DensityAroundParticle = CellP[i].Density;
#endif
#if defined(GALSF_FB_FIRE_RT_LOCALRP)
                        P[i_star].NewStar_Momentum_For_JetFeedback = P[i_star].Mass * 40./UNIT_VEL_IN_KMS;
#endif
#if defined(SINK_FOLLOW_ACCRETED_ANGMOM)
                        double sink_mu=2.0*particle_random_number(i_star, NEW_SINK_SPIN_RNG_SALT, (uint64_t)All.Ti_Current, 0)-1.0, sink_phi=2*M_PI*particle_random_number(i_star, NEW_SINK_SPIN_RNG_SALT, (uint64_t)All.Ti_Current, 1), sink_sin=sqrt(1-sink_mu*sink_mu);
                        P[i_star].Sink_Specific_AngMom[0]=sink_sin*cos(sink_phi); P[i_star].Sink_Specific_AngMom[1]=sink_sin*sin(sink_phi); P[i_star].Sink_Specific_AngMom[2]=sink_mu;
#endif
#ifdef SINK_WIND_SPAWN
                        P[i_star].unspawned_wind_mass = 0;
#ifdef SINGLE_STAR_FB_JETS
                        P[i_star].unspawned_jet_mass = 0;
#endif
#endif
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION) && defined(SINGLE_STAR_FB_WINDS) /* both guard the wind_mode fields */
                        P[i_star].wind_mode = 0; P[i_star].wind_mode_change_time = All.Time; /* persistent state the spawning hysteresis reads: a recycled slot must not inherit the previous star's channel */
#endif
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
                        P[i_star].StarParticleEffectiveSize = DMIN(ForceSoftening_KernelRadius(i) , All.ForceSoftening[4]); // assign an initial effective size here, which corresponds to the minimum of the gas force softening or the stellar constant assignment //
#endif

#ifdef SINGLE_STAR_SINK_DYNAMICS
                        if(is_particle_single_star_eligible(i))
                        {
                            P[i_star].Mass = CellP[i_star].Mass; /* sync mass before type conversion */
                            P[i_star].Type = 5;
                            if(sink_needs_fresh_id(i_star)) {P[i_star].ID = new_fresh_sink_id();}
                            num_sink_formed++;
                            P[i_star].Sink_Mass = DMAX(All.SeedSinkMass, DMIN(0.5*P[i_star].Mass , 0.01/UNIT_MASS_IN_SOLAR)); // if desired to make this appreciable fraction of particle mass, please do so in params file
                            P[i_star].Sink_Formation_Mass = P[i_star].Mass; // save the mass we had at the time of sink formation, because we will use this later to understand how the sink has grown
#ifdef GRAIN_FLUID
                            P[i_star].Sink_Dust_Mass = 0;
#endif
#ifdef SINK_RETURN_BFLUX
                            P[i_star].B = {};
#endif
                            TreeMomentsStaleFlag = 1; /* particle changed type/mass: tree pointers maintained by MAINTAIN_TREE_IN_REARRANGE, just refresh moments */
#ifdef SINK_GRAVCAPTURE_FIXEDSINKRADIUS
                            P[i_star].SinkRadius = ForceSoftening_KernelRadius(i);
                            double cs = 0.2 / UNIT_VEL_IN_KMS;
#if (defined(COOLING) && !defined(COOL_LOWTEMP_THIN_ONLY) && !defined(RT_INFRARED)) || defined(EOS_GMC_BAROTROPIC)
                            double nHcgs = HYDROGEN_MASSFRAC * (CellP[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS);
                            if(nHcgs > 1e10) cs *= pow(nHcgs/1e10, 1./5); // if we're getting opacity-limited then we can set a smaller sink radius, since cs ~ n^1/5
#endif
                            P[i_star].SinkRadius = DMAX(0.79 * P[i_star].Mass * All.G / (cs * cs), ForceSoftening_KernelRadius(i)); // volume-equivalent particle radius R= (3V/(4PI))^(1/3) at the density where cell length = Jeans length/2
#endif
#ifdef SINK_ALPHADISK_ACCRETION
                            P[i_star].Sink_Mass_Reservoir = DMAX(DMAX(0, P[i_star].Mass-P[i_star].Sink_Mass), All.SeedReservoirMass);
#endif
#if defined(SINK_FOLLOW_ACCRETED_ANGMOM)
                            double sink_mu=2.0*particle_random_number(i_star, NEW_SINK_SPIN_RNG_SALT, (uint64_t)All.Ti_Current, 0)-1.0, sink_phi=2*M_PI*particle_random_number(i_star, NEW_SINK_SPIN_RNG_SALT, (uint64_t)All.Ti_Current, 1), sink_sin=sqrt(1-sink_mu*sink_mu);
                            double spin_prefac = All.G * P[i_star].Sink_Mass / C_LIGHT_CODE; // assume initially maximally-spinning BH with random orientation
                            P[i_star].Sink_Specific_AngMom[0]=spin_prefac*sink_sin*cos(sink_phi); P[i_star].Sink_Specific_AngMom[1]= spin_prefac * sink_sin*sin(sink_phi); P[i_star].Sink_Specific_AngMom[2]=spin_prefac * sink_mu;
#endif
#ifdef SINK_COUNTPROGS
                            P[i_star].Sink_CountProgs = 1;
#endif
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
                            P[i_star].dt_since_last_gas_search = 0;
                            P[i_star].do_gas_search_this_timestep = 1;
                            P[i_star].Sink_TimeBinGasNeighbor = P[i].TimeBin;
#endif
                            P[i_star].Sink_Mdot = 0;
                            P[i_star].DensityAroundParticle = CellP[i].Density;
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
                            set_particle_formation_time(i_star, All.Time); // now a sink: also starts protostellar stage 0
                            P[i_star].ProtoStellarStage = 0;
                            P[i_star].Mass_D = P[i_star].Mass; // initially all the gas has Deuterium
                            P[i_star].ZAMS_Mass = 0; // init as zero, does not mean anything while we are in the protostellar stage
                            P[i_star].StarLuminosity_Solar = 0; // start with zero luminosity
                            if (P[i_star].Mass*UNIT_MASS_IN_SOLAR < 0.012) {P[i_star].ProtoStellarRadius_inSolar =  5.24 * pow(P[i_star].Mass*UNIT_MASS_IN_SOLAR, 1./3);} // constant density
                            else {P[i_star].ProtoStellarRadius_inSolar = 10. * (P[i_star].Mass*UNIT_MASS_IN_SOLAR);} // M propto R above this mass
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                            P[i_star].MaxFeedbackVel = single_star_feedback_velocity_fortimestep(i_star); // the progenitor cell still holds the start-up placeholder, which would make the new sink's first timestep needlessly short
#endif
#endif
#ifdef OUTPUT_SINK_FORMATION_PROPS //save the at-formation properties of sink particles
                            double NH = evaluate_NH_from_GradRho(P[i].GradRho,P[i].KernelRadius,CellP[i].Density,P[i].NumNgb,1,i);
                            double dv2_abs = 0; /* calculate local velocity dispersion (including hubble-flow correction) in physical units */
                            Vec3<MyDouble> tempB={};
#ifdef MAGNETIC
                            tempB = CellP[i].Bfield(); // use particle magnetic field
#endif
                            dv2_abs = ((1./2.)*((CellP[i].Gradients.Velocity[1][0]+CellP[i].Gradients.Velocity[0][1])*(CellP[i].Gradients.Velocity[1][0]+CellP[i].Gradients.Velocity[0][1]) // squared norm of the trace-free symmetric [shear] component of the velocity gradient tensor //
                                                + (CellP[i].Gradients.Velocity[2][0]+CellP[i].Gradients.Velocity[0][2])*(CellP[i].Gradients.Velocity[2][0]+CellP[i].Gradients.Velocity[0][2]) + (CellP[i].Gradients.Velocity[2][1]+CellP[i].Gradients.Velocity[1][2])*(CellP[i].Gradients.Velocity[2][1]+CellP[i].Gradients.Velocity[1][2])) +
                                       (2./3.)*((CellP[i].Gradients.Velocity[0][0]*CellP[i].Gradients.Velocity[0][0] + CellP[i].Gradients.Velocity[1][1]*CellP[i].Gradients.Velocity[1][1] + CellP[i].Gradients.Velocity[2][2]*CellP[i].Gradients.Velocity[2][2]) - (CellP[i].Gradients.Velocity[1][1]*CellP[i].Gradients.Velocity[2][2] + CellP[i].Gradients.Velocity[0][0]*CellP[i].Gradients.Velocity[1][1] + CellP[i].Gradients.Velocity[0][0]*CellP[i].Gradients.Velocity[2][2]))) * All.cf_a2inv*All.cf_a2inv;
                            struct sink_ledger_formation r; r.time = All.Time;
                            r.sink_id = P[i_star].ID; r.sink_child = P[i_star].ID_child_number; r.cell_mass = P[i_star].Mass; r.sink_mass = P[i_star].Sink_Mass; r.sink_mass_reservoir = 0;
#ifdef SINK_ALPHADISK_ACCRETION
                            r.sink_mass_reservoir = P[i_star].Sink_Mass_Reservoir;
#endif
                            r.x = P[i].Pos[0]; r.y = P[i].Pos[1]; r.z = P[i].Pos[2]; r.vx = P[i].Vel[0]; r.vy = P[i].Vel[1]; r.vz = P[i].Vel[2];
                            r.Bx = tempB[0]; r.By = tempB[1]; r.Bz = tempB[2]; r.u = CellP[i].InternalEnergyPred; r.rho = CellP[i].Density * All.cf_a3inv; r.cs_eff = CellP[i].effective_soundspeed();
                            r.cell_size = P[i].Get_Particle_Size() * All.cf_atime; r.NH = NH; r.dv2_turb = dv2_abs; r.min_dist_to_sink = P[i].Min_Distance_to_Sink;
                            sink_ledger_append(SINK_LEDGER_FORMATION, &r, sizeof(r));
#endif
                        }
#endif // SINGLE_STAR_SINK_DYNAMICS
                        P[i_star].Mass = CellP[i_star].Mass; /* sync mass before type conversion */
                        if(P[i_star].Type != 5) {P[i_star].Type = 4;} // if we didn't set to type 5 above, default to type 4
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                        if(P[i_star].Type == 4) {P[i_star].StarModel = STAR_MODEL_FIRE_SSP; P[i_star].StellaFBEvent_ThisTimeStep = 0; P[i_star].sampled = 0; for(int km = 0; km < N_STELLAR_MASS; km++) {P[i_star].MstarSampleIMF[km] = 0;}} /* no Stella state on SSPs */
#endif
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                        if(All.TestStarInitAgeYr > 0) {P[i_star].FormationTime = All.Time - All.TestStarInitAgeYr / (UNIT_TIME_IN_GYR * 1.0e9);} /* back-date birth (B10 AGB test) */
#endif
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
                        P[i_star].FormationDensity = CellP[i].Density * All.cf_a3inv; /* physical density at formation */
#endif
#ifdef GALSF_RESOLVEDISM_SN_SPAWN
                        P[i_star].SN_SpawnPending = 0;
#endif
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
                            if(P[i_star].Type == 4) { /* stochastic IMF: probabilistically assign a single massive-star mass */
                                double mass_solar = P[i_star].Mass * UNIT_MASS_IN_SOLAR;
                                double prob_massive = mass_solar / All.MassPerStarIMF;
                                P[i_star].Mstar = 0;
                                unsigned long long stoch_rng = resolvedism_rng_seed(i_star, RESOLVEDISM_RNG_DRAW_STOCH_IMF);
                                if(resolvedism_rng_uniform(&stoch_rng) < prob_massive) {
                                    double xmin = All.MinMassIMF, xmax = All.MaxMassIMF;
                                    double y = resolvedism_rng_uniform(&stoch_rng);
                                    double nor = pow(xmax, -1.3) - pow(xmin, -1.3);
                                    P[i_star].Mstar = pow(pow(xmin, -1.3) + nor * y, -1.0/1.3);
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
                                    P[i_star].UV_luminosity = pow(10., get_logL_pe(P[i_star].Mstar));
                                    P[i_star].PE_luminosity = P[i_star].UV_luminosity;
                                    P[i_star].LW_luminosity = P[i_star].UV_luminosity;
#ifdef GALSF_RESOLVEDISM_PHOTOION
                                    P[i_star].Lyman_photons_per_sec = pow(10., get_logS_ly(P[i_star].Mstar));
#endif
#endif
                                }
                            }
#endif
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
                        if(P[i_star].Type == 4) {P[i_star].BirthMetallicity = P[i_star].Metallicity[0];}
#endif
#ifdef GALSF_RESOLVEDISM
                            if(n_sf_local >= sf_buf_size) {
                                sf_buf_size *= 2;
                                sf_x = (double *)myrealloc_movable(sf_x, sf_buf_size * sizeof(double));
                                sf_y = (double *)myrealloc_movable(sf_y, sf_buf_size * sizeof(double));
                                sf_z = (double *)myrealloc_movable(sf_z, sf_buf_size * sizeof(double));
                                sf_u = (double *)myrealloc_movable(sf_u, sf_buf_size * sizeof(double));
                                sf_rho = (double *)myrealloc_movable(sf_rho, sf_buf_size * sizeof(double));
                                sf_mstar = (double *)myrealloc_movable(sf_mstar, sf_buf_size * sizeof(double));
                                sf_Z = (double *)myrealloc_movable(sf_Z, sf_buf_size * sizeof(double));
                                sf_T = (double *)myrealloc_movable(sf_T, sf_buf_size * sizeof(double));
                                sf_id = (long long *)myrealloc_movable(sf_id, sf_buf_size * sizeof(long long));
                            }
                            sf_x[n_sf_local] = P[i_star].Pos[0];
                            sf_y[n_sf_local] = P[i_star].Pos[1];
                            sf_z[n_sf_local] = P[i_star].Pos[2];
                            sf_u[n_sf_local] = CellP[i].InternalEnergyPred;
                            sf_rho[n_sf_local] = CellP[i].Density;
                            sf_mstar[n_sf_local] = P[i_star].Mass;
                            sf_Z[n_sf_local] = P[i_star].Metallicity[0];
                            sf_T[n_sf_local] = SF_LOG_TEMP(i); /* SGCHEM exact temperature from non-equilibrium abundances */
                            sf_id[n_sf_local] = (long long)P[i_star].ID;
                            n_sf_local++;
#endif
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                        } /* closes SSP channel */
#endif
#endif /* !GALSF_RESOLVEDISM_SAMPLE_IMF || GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL */

#ifdef SINK_SEED_FROM_LOCALGAS
                    } /* closes else for decision to make a sink particle */
#endif
                }
                
#if defined(METALS) && defined(GALSF_EFFECTIVE_EQS) // does instantaneous enrichment //
                if(P[i].Type == 0)    /* to protect using a particle that has been turned into a star */
                {
                    P[i].Metallicity[0] += (1 - w) * All.SolarAbundances[0] * pfac;
                    if(NUM_METAL_SPECIES>=10) {int k; for(k=1;k<NUM_METAL_SPECIES;k++) {P[i].Metallicity[k] += (1-w) * All.SolarAbundances[k] * pfac;}}
                }
#endif
            } // closes check of flag==0 for star-formation operation
            
#if defined(GALSF_SUBGRID_WINDS)
            if( (flag==0 || All.ComovingIntegrationOn==0) && (P[i].Mass>0) && (P[i].Type==0) && (dtime>0) && (All.Time>0) )
            {
                double pvtau_return[4];
                assign_wind_kick_from_sf_routine(i,sm,dtime,pvtau_return);
            }
#endif
            
        } /* End of If Type = 0 */
    } /* end of main loop over active particles, huzzah! */
    
    
    
    
#ifdef GHOSDT_G0_CR
    /* GHOSDT (Hu+21): FactorG0 = [M(type-4 stars younger than 30 Myr) / 30 Myr] / [Mgas0 / 4 Gyr] */
    static double m_young_last = 0, m_young_tot = 0; static int m_young_have = 0;
    double m_young = 0; int ghosdt_changed = 0;
    {
#define GHOSDT_ADD_YOUNG(j) {if(P[j].Type == 4 && evaluate_time_since_t_initial_in_Gyr(P[j].FormationTime) < 0.03) {m_young += P[j].Mass;}}
        if(Stars_converted == stars_converted) { /* non-gas in the gas block = this call's conversions: same index order as a full scan */
            std::sort(ghosdt_converted.begin(), ghosdt_converted.end());
            for(int j : ghosdt_converted) GHOSDT_ADD_YOUNG(j)
            for(i = N_gas; i < NumPart; i++) GHOSDT_ADD_YOUNG(i)
        } else {for(i = 0; i < NumPart; i++) GHOSDT_ADD_YOUNG(i)}
#undef GHOSDT_ADD_YOUNG
        ghosdt_changed = (!m_young_have || memcmp(&m_young, &m_young_last, sizeof(double)) != 0);
    }
#endif
    int ghosdt_changed_tot = 0; (void)ghosdt_changed_tot;
    { /* the per-step counts in one collective: integer sums, so the totals are unchanged */
        int sf_counts[5] = {stars_spawned, stars_converted, 0, 0, stars_awaiting_imf_draw}, sf_counts_tot[5] = {0, 0, 0, 0, 0}; /* [3]: GHOSDT sums changed */
#ifdef GHOSDT_G0_CR
        sf_counts[3] = ghosdt_changed;
#endif
#if defined(SINK_SEED_FROM_LOCALGAS) || defined(SINGLE_STAR_SINK_DYNAMICS)
        sf_counts[2] = num_sink_formed;
#endif
        MPI_Allreduce(sf_counts, sf_counts_tot, 5, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        tot_spawned = sf_counts_tot[0]; tot_converted = sf_counts_tot[1]; ghosdt_changed_tot = sf_counts_tot[3];
#if defined(SINK_SEED_FROM_LOCALGAS) || defined(SINGLE_STAR_SINK_DYNAMICS)
        tot_sink_formed = sf_counts_tot[2];
#endif
#ifdef SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR
        if(sf_counts_tot[0] > sf_counts_tot[4] || sf_counts_tot[1] > 0 || sf_counts_tot[2] > 0) {All.StarFormationHasSetIn = 1;} /* stars spawned with no IMF draw to come, gas converted, sinks formed: from the totals, so on every task alike; a star with a draw counts in assign_stellar_masses(), if it survives */
#endif
    }
#if defined(SINK_SEED_FROM_LOCALGAS) || defined(SINGLE_STAR_SINK_DYNAMICS)
    if( (ThisTask==0) && (tot_sink_formed > 0) )
    {
        printf("Sink formation: %d gas particles converted into sinks\n",tot_sink_formed);
    } // if(tot_sink_formed > 0)
    All.TotSinks += tot_sink_formed;   /* on every rank, so every rank's copy of the total agrees */
#ifdef SINGLE_STAR_SINK_DYNAMICS
    if(tot_sink_formed > 0) /* rank-uniform: keep the floor for fresh IDs above every one handed out so far */
    {
        unsigned long long next_local = (unsigned long long) (fresh_sink_id_base + (MyIDType) ThisTask + (MyIDType) NTask * fresh_sink_id_count), next;
        MPI_Allreduce(&next_local, &next, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        if((MyIDType) next > All.FreshSinkIDNext) {All.FreshSinkIDNext = (MyIDType) next;}
    }
#endif
    if(tot_sink_formed > 0) {TreeMomentsStaleFlag = 1;} /* type change moves this cell between the type-conditioned node moments (gasmass -> sink_mass etc.); rank-uniform via the reduce above */
#endif
    
#ifdef GHOSDT_G0_CR
    if(ghosdt_changed_tot) {MPI_Allreduce(&m_young, &m_young_tot, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); m_young_last = m_young; m_young_have = 1;} /* unchanged local sums give the same total */
    All.FactorG0 = (m_young_tot / 0.03) / (All.Mgas0 / 4.0);
    if(ThisTask == 0) {printf("GHOSDT: Time=%.17g Mgas0=%.17g M_young=%.17g FactorG0=%.17g\n", All.Time, All.Mgas0, m_young_tot, All.FactorG0);}
#endif

#ifdef GALSF_RESOLVEDISM_CR_SIGMA_SFR
    /* cosmic-ray rings: rebuild the annular Sigma_SFR here, in the same place and at the
     * same cadence as GHOSDT updates FactorG0 -- once per step, after the loop over active
     * particles, on every rank. It contains a collective Allreduce, so it must NOT be called
     * from the per-cell chemistry path. The function self-limits to one rebuild per 1 Myr. */
    cr_update_sigma_sfr();
#endif
    if(tot_spawned > 0 || tot_converted > 0)
    {
        static long long cumul_spawned = 0; cumul_spawned += tot_spawned;
        if(ThisTask==0) printf("RESOLVEDISM SFR: spawned %d stars this step (%lld cumulative)\n", tot_spawned, cumul_spawned);
        All.TotNumPart += tot_spawned;
        All.TotN_gas -= tot_converted;
        NumPart += stars_spawned;
        /* New stars must enter the type-conditioned node moments (stellar_lum for the RT/LEBRON
           tree, gasmass for opening decisions) before the next force evaluation -- previously a
           plain-GALSF star stayed invisible to the luminosity tree until the next full rebuild.
           Rank-uniform via the reduces above. Covers the in-place conversions (incl. the MFV mass
           adjustment) and the GENERATIONS>1 spawn inserts alike. */
        TreeMomentsStaleFlag = 1;
#if defined(TREE_INTEGRITY_AUDITS) && defined(MAINTAIN_TREE_IN_REARRANGE)
        force_tree_full_audit(0, "star_formation");
#endif
        /* Note: N_gas is only reduced once rearrange_particle_sequence is called */
        /* Note: New tree construction can be avoided because of  `force_add_element_to_tree()' */
    } //(tot_spawned > 0 || tot_converted > 0)

#ifdef GALSF_RESOLVEDISM
    /* SFinfo.txt is now written from resolvedism_imf_sampling.cc after accretion walk */
    myfree_movable(sf_id);
    myfree_movable(sf_T);
    myfree_movable(sf_Z);
    myfree_movable(sf_mstar);
    myfree_movable(sf_rho);
    myfree_movable(sf_u);
    myfree_movable(sf_z);
    myfree_movable(sf_y);
    myfree_movable(sf_x);
#endif

    for(bin = 0, sfrrate = 0; bin < TIMEBINS; bin++) {if(TimeBinCount[bin]) {sfrrate += TimeBinSfr[bin];}}
#ifdef GALSF_RESOLVEDISM
    static double sfr_row_sm = 0, sfr_row_mass = 0, sfr_row_t0 = -1; /* Stella: a row books every step since the previous row */
    if(sfr_row_t0 < 0) {sfr_row_t0 = All.Time;}
    sfr_row_sm += sum_sm; sfr_row_mass += sum_mass_stars;
#endif
    
#ifndef OUTPUT_ADDITIONAL_RUNINFO
    if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin)
#endif
    {
#ifdef GALSF_RESOLVEDISM
        sum_sm = sfr_row_sm; sum_mass_stars = sfr_row_mass; sfr_row_sm = sfr_row_mass = 0;
        double dt_row = All.Time - sfr_row_t0; sfr_row_t0 = All.Time;
#endif
        MPI_Allreduce(&sfrrate, &totsfrrate, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Reduce(&sum_sm, &total_sm, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&sum_mass_stars, &total_sum_mass_stars, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if(ThisTask == 0)
        {
#ifdef GALSF_RESOLVEDISM
            rate = (dt_row > 0) ? total_sum_mass_stars / (dt_row / (All.cf_atime*All.cf_hubble_a)) : 0; /* mass formed since the previous row over that time */
#else
            if(All.TimeStep > 0) {rate = total_sm / (All.TimeStep / (All.cf_atime*All.cf_hubble_a));} else {rate = 0;}
#endif
            /* convert to solar masses per yr */
            rate_in_msunperyear = rate * UNIT_MASS_IN_SOLAR / UNIT_TIME_IN_YR;
            fprintf(FdSfr, "%.16g %g %g %g %g\n", All.Time, total_sm, totsfrrate, rate_in_msunperyear, total_sum_mass_stars);
            fflush(FdSfr); // can flush it, because only occuring on domain-level steps anyways
        } // thistask==0
    }
    CPU_Step[CPU_COOLINGSFR] += measure_time();
} /* end of main sfr_cooling routine */





#if defined(GALSF_SUBGRID_WINDS)
void assign_wind_kick_from_sf_routine(int i, double sm, double dtime, double pvtau_return[4])
{
    int j; double v,p,prob, norm; Vec3<double> dir = {};

#if (GALSF_SUBGRID_WIND_SCALING == 0)
    /* this is the simple, old standard wind model, with constant velocity & loading with SFR */
    p = All.WindEfficiency * sm / P[i].Mass;
    v = sqrt(2 * All.WindEnergyFraction*All.FactorSN*All.EgySpecSN / (1 - All.FactorSN) / All.WindEfficiency);
    prob = 1 - exp(-p);
#endif

#if (GALSF_SUBGRID_WIND_SCALING == 1)
    /* wind model where launching scales with halo/galaxy bulk properties (as in Romeel's simulations) */
    if(CellP[i].HostHaloMass > 0 && sm > 0)
    {
        double HaloConcentrationNorm = 9.;  /* concentration c0 of a halo of unit mass */
        double HaloConcentrationSlope = -0.15;  /* slope n of mass concentration relation, namely c = c0 * M_200,crit^n */

        double r200c, v_esc, c_halo, wind_energy, wind_momentum, wind_mass;
        double rhocrit = 3 * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits / (8 * M_PI * All.G);
        rhocrit *= All.OmegaRadiation*All.cf_a2inv*All.cf_a2inv + All.OmegaMatter*All.cf_a3inv + (1-All.OmegaMatter-All.OmegaLambda-All.OmegaRadiation)*All.cf_a2inv + All.OmegaLambda; /* physical critical density at redshift z */

        r200c = pow(CellP[i].HostHaloMass / (4 * M_PI / 3.0 * 200 * rhocrit), 1.0 / 3.0);	/* physical r_200,crit value, assuming FoF mass = M_200,crit */
        v_esc = sqrt(All.G * CellP[i].HostHaloMass / r200c);	/* physical circular velocity at r_200,crit */
        c_halo = HaloConcentrationNorm * pow(CellP[i].HostHaloMass, HaloConcentrationSlope);
        v_esc *= sqrt(2 * c_halo / (log(1 + c_halo) - c_halo / (1 + c_halo)));	/* physical escape velocity of halo */
        v = All.VariableWindVelFactor * v_esc;	/* physical wind velocity */

        wind_momentum = sm * All.VariableWindSpecMomentum;
        wind_energy = sm * All.WindEnergyFraction * All.FactorSN * All.EgySpecSN / (1 - All.FactorSN);

        wind_mass = (wind_energy + sqrt(wind_energy * wind_energy + v * v * wind_momentum * wind_momentum)) / (v * v);
        /* wind mass for this particle, assuming the wind is first given the energy wind_energy and then the momentum wind_momentum */
        p = wind_mass / P[i].Mass;
    }
    else
    {
        v = 0;
        p = 0;
    }
    prob = 1 - exp(-p);
#endif

#if (GALSF_SUBGRID_WIND_SCALING == 2)
    /* wind model where launching scales with halo/galaxy bulk properties (as in Vogelsberger's simulations) */
    if(CellP[i].DM_VelDisp > 0 && sm > 0)
    {
        double wind_energy, wind_momentum, wind_mass;
        v = All.VariableWindVelFactor * CellP[i].DM_VelDisp;  /* physical wind velocity */
        //      if(v < 50.0) v = 50.0;
        wind_momentum = sm * All.VariableWindSpecMomentum;
        wind_energy = sm * All.WindEnergyFraction * All.FactorSN * All.EgySpecSN / (1 - All.FactorSN);
        wind_mass = (wind_energy + sqrt(wind_energy * wind_energy + v * v * wind_momentum * wind_momentum)) / (v * v);
        /* wind mass for this particle, assuming the wind is first given the energy wind_energy and then the momentum wind_momentum */
        p = wind_mass / P[i].Mass;
    }
    else
    {
        v = 0;
        p = 0;
    }
    prob = 1 - exp(-p);
#endif

    static constexpr uint64_t WIND_RNG_SALT = gizmo_loop_rng_salt("subgrid_wind_launch");
    if(particle_random_number(i, WIND_RNG_SALT, (uint64_t)All.Ti_Current, 0) < prob)	/* ok, make the particle go into the wind */
    {
#if !defined(GALSF_WINDS_ORIENTATION)
#define GALSF_WINDS_ORIENTATION 0   // determine the wind acceleration orientation //
#endif

#if (GALSF_WINDS_ORIENTATION==0) // random wind direction
        double theta = acos(2 * particle_random_number(i, WIND_RNG_SALT, (uint64_t)All.Ti_Current, 1) - 1);
        double phi = 2 * M_PI * particle_random_number(i, WIND_RNG_SALT, (uint64_t)All.Ti_Current, 2);
        dir[0] = sin(theta) * cos(phi); dir[1] = sin(theta) * sin(phi); dir[2] = cos(theta);
        if(particle_random_number(i, WIND_RNG_SALT, (uint64_t)All.Ti_Current, 3) < 0.5) {dir = -dir;}
#endif
#if (GALSF_WINDS_ORIENTATION==1) // polar wind (defined by accel.cross.vel)
        dir = cross(P[i].GravAccel, P[i].Vel);
        if(particle_random_number(i, WIND_RNG_SALT, (uint64_t)All.Ti_Current, 3) < 0.5) {dir = -dir;}
#endif
#if (GALSF_WINDS_ORIENTATION==2) // along density gradient //
        dir = -P[i].GradRho;
#endif

        // now actually do the kick for the wind //
        norm = dir.norm_sq();
        if(norm>0) {norm=sqrt(norm);} else {dir = {0,0,1}; norm=1;}
        dir /= norm;
        {auto dv_kick = v * All.cf_atime * dir; P[i].Vel += dv_kick; P[i].dp += dv_kick * P[i].Mass; force_raise_motion_bound(i);}
        for(j = 0; j < 3; j++)
        {
            CellP[i].VelPred[j] += v * All.cf_atime * dir[j];
        }
        CellP[i].DelayTime = All.WindFreeTravelMaxTimeFactor / All.cf_hubble_a;
    } /* if(wind launched) */
}
#endif // defined(GALSF_SUBGRID_WINDS)




#if defined(GALSF_EFFECTIVE_EQS)
/* Routine to initialize quantities needed for the Spingel & Hernquist effective equation of state */
void init_clouds(void)
{
  double A0, dens, tcool, ne, ne_out, coolrate, egyhot, x, u4, meanweight, gamma_minus1_eff;
  double tsfr, y, peff, fac, neff, egyeff, factorEVP, thresholdStarburst;
#ifdef COOL_METAL_LINES_BY_SPECIES
  int k; double Z[NUM_METAL_SPECIES]; for(k=0;k<NUM_METAL_SPECIES;k++) Z[k]=0;
#endif

  if(All.PhysDensThresh == 0)
    {
      A0 = All.FactorEVP;
      egyhot = All.EgySpecSN / A0;
      meanweight = 4 / (8 - 5 * (1 - HYDROGEN_MASSFRAC));	/* note: assuming FULL ionization */
      u4 = 1.0e4 / (meanweight * (GAMMA_DEFAULT-1) * U_TO_TEMP_UNITS);
      dens = 1.0e6 * 3 * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits / (8 * M_PI * All.G);

      if(All.ComovingIntegrationOn)
	{
	  All.Time = 1.0;	/* to be guaranteed to get z=0 rate */
	  set_cosmo_factors_for_current_time();
	  IonizeParams();
	}

      ne = 1.0;
      SetZeroIonization();
      tcool = GetCoolingTime(egyhot, dens, ne, &ne_out, -1, P, CellP);
      coolrate = egyhot / tcool / dens;
      x = (egyhot - u4) / (egyhot - All.EgySpecCold);

      All.PhysDensThresh = x / pow(1 - x, 2) * (All.FactorSN * All.EgySpecSN - (1 -
						      All.FactorSN) * All.EgySpecCold) / (All.MaxSfrTimescale * coolrate);

      if(ThisTask == 0)
	{
      printf("\n Springel-Hernquist EOS model: A0= %g  \n", A0);
	  printf(" ..computed: PhysDensThresh= %g  (int units)         %g cm^-3\n", All.PhysDensThresh, All.PhysDensThresh * UNIT_DENSITY_IN_NHCGS);
	  printf(" ..expected fraction of cold gas at threshold = %g\n", x);
	  printf(" ..tcool=%g dens=%g egyhot=%g\n", tcool, dens, egyhot);
	}

      dens = All.PhysDensThresh * 10;
      do
	{
	  tsfr = sqrt(All.PhysDensThresh / (dens)) * All.MaxSfrTimescale;
	  factorEVP = pow(dens / All.PhysDensThresh, -0.8) * All.FactorEVP;
	  egyhot = All.EgySpecSN / (1 + factorEVP) + All.EgySpecCold;

	  ne = 0.5;
      tcool = GetCoolingTime(egyhot, dens, ne, &ne_out, -1, P, CellP);

	  y = tsfr / tcool * egyhot / (All.FactorSN * All.EgySpecSN - (1 - All.FactorSN) * All.EgySpecCold);
	  x = 1 + 1 / (2 * y) - sqrt(1 / y + 1 / (4 * y * y));
	  egyeff = egyhot * (1 - x) + All.EgySpecCold * x;
      gamma_minus1_eff = (GAMMA_DEFAULT-1);
	  peff = gamma_minus1_eff * dens * egyeff;
	  fac = 1 / (log(dens * 1.025) - log(dens));
	  dens *= 1.025;
	  neff = -log(peff) * fac;
	  tsfr = sqrt(All.PhysDensThresh / (dens)) * All.MaxSfrTimescale;
	  factorEVP = pow(dens / All.PhysDensThresh, -0.8) * All.FactorEVP;
	  egyhot = All.EgySpecSN / (1 + factorEVP) + All.EgySpecCold;

	  ne = 0.5;
      tcool = GetCoolingTime(egyhot, dens, ne, &ne_out, -1, P, CellP);

	  y = tsfr / tcool * egyhot / (All.FactorSN * All.EgySpecSN - (1 - All.FactorSN) * All.EgySpecCold);
	  x = 1 + 1 / (2 * y) - sqrt(1 / y + 1 / (4 * y * y));
	  egyeff = egyhot * (1 - x) + All.EgySpecCold * x;
	  peff = gamma_minus1_eff * dens * egyeff;
	  neff += log(peff) * fac;
	}
      while(neff > 4.0 / 3);

      thresholdStarburst = dens;

      if(ThisTask == 0)
	{
	  printf("Run-away sets in for dens=%g\n", thresholdStarburst);
	  printf("Dynamic range for quiescent star formation= %g\n", thresholdStarburst / All.PhysDensThresh);
	  fflush(stdout);
	}

      if(All.ComovingIntegrationOn)
	{
	  All.Time = All.TimeBegin;
	  set_cosmo_factors_for_current_time();
	  IonizeParams();
	}

#if defined(GALSF_SUBGRID_WINDS)
        if(All.WindEfficiency > 0) {if(ThisTask == 0) {printf("Windspeed: %g\n", sqrt(2 * All.WindEnergyFraction * All.FactorSN * All.EgySpecSN / (1 - All.FactorSN) / All.WindEfficiency));}}
#endif
    }
}
#endif // GALSF_EFFECTIVE_EQS //



#endif // GALSF

#ifdef GHOSDT_G0_CR
/* Hu+21 Sec. 2.2: Sigma_SFR / Sigma_SFR,0, with Sigma_SFR = FactorG0 (Mgas0 / 4 Gyr) over the x-y box area (non-comoving tallbox) */
double ghosdt_hu21_sigma_sfr_ratio(void)
{
    double sigma_sfr = All.FactorG0 * All.Mgas0 * UNIT_MASS_IN_SOLAR / 4.0e9 / ((boxSize_X * UNIT_LENGTH_IN_KPC) * (boxSize_Y * UNIT_LENGTH_IN_KPC)); /* Msun yr^-1 kpc^-2 */
    return sigma_sfr / HU21_SIGMA_SFR0;
}
#endif

#ifdef GALSF_RESOLVEDISM_CR_SIGMA_SFR
/* ---- Sigma_SFR in rings for the cosmic-ray ionisation rate ----
 * Measured on the fly in annuli around the centre of the galaxy: width 500 pc, evaluated
 * at 100 pc radial intervals, innermost at 250 pc, from the mass of stars formed within
 * the previous 40 Myr, updated every 1 Myr.
 * The annuli are therefore SLIDING and OVERLAPPING: 500 pc wide on a 100 pc grid, so each
 * one spans five of the 100 pc bins we histogram into. See allvars.h for the constants and
 * for the choices made where the prescription leaves them open. ISOLATED DISCS ONLY. */
static double cr_ring_sigma_sfr[CR_SIGMA_SFR_ANN_NMAX];
static double cr_ring_centre[3] = {0,0,0};
static double cr_ring_last_update_myr = -1.0e30;
static int    cr_ring_nann = 0;

void cr_update_sigma_sfr(void)
{
    int i, j, k;
    if(All.ComovingIntegrationOn)
        endrun(918273); /* no cosmological version of the rings exists */

    double t_myr = All.Time * UNIT_TIME_IN_MYR;
    if(cr_ring_last_update_myr > -1.0e29 &&
       (t_myr - cr_ring_last_update_myr) < CR_SIGMA_SFR_UPDATE_MYR) return;
    cr_ring_last_update_myr = t_myr;

    const int nw = (int)(CR_SIGMA_SFR_ANN_WIDTH_KPC / CR_SIGMA_SFR_ANN_STEP_KPC + 0.5); /* 5 bins */
    cr_ring_nann = CR_SIGMA_SFR_ANN_NMAX; /* fixed: BoxSize is 0 for an isolated galaxy and would leave a single ring */

    /* centre: mass-weighted centroid of the stellar component, so a drifting disc follows */
    double com[4] = {0,0,0,0};
    for(i = 0; i < NumPart; i++) {
        if(P[i].Type != 4) continue;
        com[0] += P[i].Mass * P[i].Pos[0]; com[1] += P[i].Mass * P[i].Pos[1];
        com[2] += P[i].Mass * P[i].Pos[2]; com[3] += P[i].Mass;
    }
    MPI_Allreduce(MPI_IN_PLACE, com, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(com[3] > 0) { for(k = 0; k < 3; k++) cr_ring_centre[k] = com[k] / com[3]; }
    else { cr_ring_centre[0] = 0.5*boxSize_X; cr_ring_centre[1] = 0.5*boxSize_Y; cr_ring_centre[2] = 0.5*boxSize_Z; }

    /* young stellar mass on the 100 pc radial grid; cylindrical R, no z cut (inferred) */
    const int nfine = cr_ring_nann + nw;
    std::vector<double> fine((size_t)nfine, 0.0);
    for(i = 0; i < NumPart; i++) {
        if(P[i].Type != 4) continue;
        double age_myr = evaluate_stellar_age_Gyr(i) * 1000.0;
        if(age_myr < 0 || age_myr > CR_SIGMA_SFR_AGE_MYR) continue; /* hard cut, plain sum of birth masses */
        double dx = P[i].Pos[0] - cr_ring_centre[0], dy = P[i].Pos[1] - cr_ring_centre[1];
        double R = sqrt(dx*dx + dy*dy) * UNIT_LENGTH_IN_KPC;
        j = (int)(R / CR_SIGMA_SFR_ANN_STEP_KPC);
        if(j < 0) j = 0;
        if(j >= nfine) continue;
        double m_birth = P[i].Mass * UNIT_MASS_IN_SOLAR; /* birth mass [Msun]: the slot after IMF accretion, else the IMF draw, else the present mass */
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
        if(P[i].MstarSampleIMF[0] > 0) {m_birth = P[i].MstarSampleIMF[0];}
#if (N_STELLAR_MASS >= 5)
        if(P[i].MstarSampleIMF[4] > 0) {m_birth = P[i].MstarSampleIMF[4] * UNIT_MASS_IN_SOLAR;}
#endif
#endif
        fine[(size_t)j] += m_birth;
    }
    MPI_Allreduce(MPI_IN_PLACE, fine.data(), nfine, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    for(k = 0; k < cr_ring_nann; k++) {
        double m = 0;
        for(j = k; j < k + nw && j < nfine; j++) m += fine[(size_t)j];
        double r_in = k * CR_SIGMA_SFR_ANN_STEP_KPC, r_out = r_in + CR_SIGMA_SFR_ANN_WIDTH_KPC;
        double area = M_PI * (r_out*r_out - r_in*r_in); /* kpc^2 */
        cr_ring_sigma_sfr[k] = (area > 0) ? m / (CR_SIGMA_SFR_AGE_MYR * 1.0e6) / area : 0;
    }
}

/* xi_H before attenuation. Linear in Sigma_SFR (a choice, see allvars.h). No floor and no ceiling. */
double cr_xi_H_sigma_sfr(int target)
{
    if(cr_ring_nann < 1) return 0;
    double dx = P[target].Pos[0] - cr_ring_centre[0], dy = P[target].Pos[1] - cr_ring_centre[1];
    double R = sqrt(dx*dx + dy*dy) * UNIT_LENGTH_IN_KPC;
    int k = (int)((R - CR_SIGMA_SFR_ANN_RMIN_KPC) / CR_SIGMA_SFR_ANN_STEP_KPC + 0.5); /* nearest radius */
    if(k < 0) k = 0;                                /* inside 250 pc: held at the innermost */
    if(k >= cr_ring_nann) k = cr_ring_nann - 1;   /* beyond the outermost: held, never zero */
    return CR_SIGMA_SFR_XI_H0 * cr_ring_sigma_sfr[k] / CR_SIGMA_SFR_NORM;
}
#endif
