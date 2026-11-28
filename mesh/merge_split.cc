#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>
#include <sys/resource.h>
#include <unistd.h>
#include <signal.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_eigen.h>
#include <set>
#include <array>

#include "../declarations/allvars.h"
static Vec3<double> merged_position(int i, int j);
#include "../core/proto.h"
#ifdef SGCHEM
#include "../cooling/sgchem/sgchem_network.h"
#endif
#include "../declarations/gpu_rng.h"
#include "../mesh/kernel.h"


/*! This file contains the operations needed for merging/splitting gas particles/cells on-the-fly in the simulations.
    If more complicated routines, etc. are to be added to determine when (and how) splitting/merging occurs, they should also be
    added here. The split routine should also be the template for spawning new gas particles (collisionless particles are spawned
    much more easily; for those, see the star formation routines). */
/*
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */


#ifdef SINK_WIND_SPAWN
#define MASS_THRESHOLD_FOR_WINDPROMO(i) (DMAX(5.*target_mass_for_wind_spawning(i),0.25*All.MaxMassForParticleSplit))
#endif /* define a mass threshold for this model above which a 'hyper-element' has accreted enough to be treated as 'normal' */

#ifdef MERGE_SPLIT_LIMIT_KINETIC_DISSIPATION
#ifndef MERGE_SPLIT_MAX_KINETIC_DISSIPATION_FRACTION
#define MERGE_SPLIT_MAX_KINETIC_DISSIPATION_FRACTION (0.5) /* veto once KE_com exceeds E_light */
#endif
/*! Fraction of the energy involved in a candidate merger which is kinetic, KE_com/(KE_com+E_light).
    Merging conserves momentum but not energy: it thermalizes KE_com = (1/2)*mu*|dv|^2 (mu = reduced
    mass), which cooling then radiates away. Where that dominates, the merger is an unresolved shock
    and is vetoed so the solver follows the shock instead. Normalized to the thermal+magnetic energy of
    the LIGHTER cell (the one destroyed); normalizing to the pair total would let the heavier target
    dominate and weaken the test by ~1/q. Equivalent to a magnetosonic Mach test on the lighter cell. */
static inline double merge_kinetic_dissipation_fraction(int i, int j)
{
    double mi = P[i].Mass, mj = P[j].Mass; if((mi <= 0) || (mj <= 0)) {return 0;}
    Vec3<MyDouble> dvel = P[i].Vel; dvel -= P[j].Vel;
    double ke_com = 0.5 * (mi*mj/(mi+mj)) * dvel.norm_sq() * All.cf_a2inv; /* physical; what the merge dissipates */
    if(!(ke_com > 0)) {return 0;}
    int l = (mi <= mj) ? i : j; double m_l = (mi <= mj) ? mi : mj; /* lighter cell = the one destroyed */
    double vA_l = CellP[l].Alfven_speed(); /* E_B = (1/2)*v_A^2*m since v_A^2 = B^2/rho; =0 without MAGNETIC */
    double e_light = m_l * (CellP[l].InternalEnergyPred + 0.5*vA_l*vA_l);
    if(!(e_light > 0)) {return 1;} /* nothing to compare against: purely kinetic */
    return ke_com / (ke_com + e_light);
}
#endif


#if defined(SINK_SPAWN_MERGE_WHEN_AMBIENT) && defined(SINK_WIND_SPAWN)
#ifndef SINK_SPAWN_MERGE_MAX_THERMAL_CONTRAST
#define SINK_SPAWN_MERGE_MAX_THERMAL_CONTRAST (1.0)
#endif
#endif





/*! Here we can insert any desired criteria for particle mergers: by default, this will occur
    when particles fall below some minimum mass threshold */
int does_particle_need_to_be_merged(int i)
{
    if(P[i].Mass <= 0) {return 0;}
#ifdef PREVENT_PARTICLE_MERGE
    /* disable merging but still allow splitting (cf. PREVENT_PARTICLE_MERGE_SPLIT, which disables
       both): the diffusion-free, finest-resolution reference case. */
    return 0;
#endif
#ifdef PREVENT_PARTICLE_MERGE_SPLIT
    return 0;
#else
    if(P[i].Type==0) {if(CellP[i].recent_refinement_flag==1) return 0;}
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(check_if_sufficient_mergesplit_time_has_passed(i) == 0) return 0;
#endif
#ifdef GRAIN_RDI_TESTPROBLEM
    return 0;
#endif
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    if(P[i].Type==4) {return evaluate_starstar_merger_for_starcluster_eligibility(i);}
#endif
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
    if(P[i].Type==4 && P[i].sampled) {return 0;} /* IMF-sampled stars are individual physical stars, not undersized resolution elements — never merge */
#endif
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(P[i].Type>0) {return 0;} // don't allow merging of collisionless particles [only splitting, in these runs]
    if(is_particle_a_special_zoom_target(i)) {return 0;}
#endif
#ifdef SINK_WIND_SPAWN
    if(P[i].ID==All.SpawnedWindCellID && P[i].Type==0)
    {
        if(P[i].Mass >= MASS_THRESHOLD_FOR_WINDPROMO(i)*target_mass_renormalization_factor_for_mergesplit(i,0)) {return 1;}
    }
#endif
#ifdef PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT
    if(P[i].Type==0)
    {
        double lambda_J = CellP[i].fast_MHD_wavespeed() * sqrt(M_PI / (All.G * CellP[i].Density * All.cf_a3inv));
        if((lambda_J > 4. * PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT * P[i].Get_Particle_Size()*All.cf_atime) && (P[i].Mass < All.MaxMassForParticleSplit)) {return 1;} // de-refine
    }
#endif
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT)
    if(P[i].Type>0) {return 0;} // don't allow merging of collisionless particles [only splitting, in these runs]
    if(P[i].Type==0) {
        double rmin_pc = 700.;
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
        rmin_pc = 10.;
#endif
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES)
        rmin_pc = 0;
#endif
        if(P[i].Type==0) {if(P[i].Get_Particle_Size()*All.cf_atime*UNIT_LENGTH_IN_PC < rmin_pc) {return 0;}} // if too high-res spatially, this equiv to size for m=7000 msun for nH=1e-3, dont let de-refine
    }
#endif
    if((P[i].Type>0) && (P[i].Mass > 0.5*All.MinMassForParticleMerger*target_mass_renormalization_factor_for_mergesplit(i,0))) {return 0;}
    if(P[i].Mass <= (All.MinMassForParticleMerger*target_mass_renormalization_factor_for_mergesplit(i,0))) {return 1;}
    return 0;
#endif
}


/*! Here we can insert any desired criteria for particle splitting: by default, this will occur
    when particles become too massive, but it could also be done when KernelRadius gets very large, densities are high, etc */
int does_particle_need_to_be_split(int i)
{
    if(P[i].Type != 0) {return 0;} // default behavior: only gas particles split //
#ifdef PREVENT_PARTICLE_MERGE_SPLIT
    return 0;
#else
    if(P[i].Type==0) {if(CellP[i].recent_refinement_flag==1) return 0;}
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(check_if_sufficient_mergesplit_time_has_passed(i) == 0) return 0;
#endif
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    if(P[i].Type==4) {return 0;}
#endif
    if(P[i].Mass >= (All.MaxMassForParticleSplit*target_mass_renormalization_factor_for_mergesplit(i,1))) {return 1;}
#ifdef PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT
    if(P[i].Type == 0)
    {
        double lambda_J = CellP[i].fast_MHD_wavespeed() * sqrt(M_PI / (All.G * CellP[i].Density * All.cf_a3inv));
        if((lambda_J < PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT * P[i].Get_Particle_Size()*All.cf_atime) && (P[i].Mass > 2*All.MinMassForParticleMerger)) {return 1;} // refine
    }
#endif
    return 0;
#endif
}

/*! A multiplicative factor that determines the target mass of a particle for the (de)refinement routines; split_key tells you if this is for a split (1) or merge (0) */
double target_mass_renormalization_factor_for_mergesplit(int i, int split_key)
{
    double ref_factor=1.0;
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
    ref_factor = 1; // need to determine appropriate desired refinement criterion, if resolution is not strictly pre-defined //
#endif
    
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    if(P[i].Type==0)
    {
        double dt_to_ramp_refinement = 0.00001;
        dt_to_ramp_refinement = 1.e-6; // testing [for specific time chosen, hard-coded but change as needed]
        double minimum_refinement_mass_in_solar = 0.003; // aims at 0.01 effective
        
        double mcrit_0=1.*(4000.), T_eff = 1.23 * (5./3.-1.) * U_TO_TEMP_UNITS * CellP[i].InternalEnergyPred, nH_cgs = CellP[i].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS, MJ = 9.e6 * pow( 1 + T_eff/1.e4, 1.5) / sqrt(1.e-12 + nH_cgs);
        if(All.ComovingIntegrationOn) {MJ *= pow(1. + (100.*COSMIC_BARYON_DENSITY_CGS) / (CellP[i].Density*All.cf_a3inv*UNIT_DENSITY_IN_CGS), 3);}
        double m_ref_mJ = 0.001 * MJ;
        int j; double r2=0,r2min=MAX_REAL_NUMBER;
        for(j=0;j<SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM;j++)
        {
            r2 = (P[i].Pos - All.SpecialParticle_Position_ForRefinement[j]).norm_sq() * All.cf_atime * All.cf_atime;
            if(r2<r2min) {r2min=r2;}
        }
        r2 = r2min; // want minimum distance to nearest refinement center
        
        double rbh = sqrt(r2) * UNIT_LENGTH_IN_PC/1000.;
        if(rbh > 1.e-10 && isfinite(rbh) && rbh < 1.e10)
        {
            double mc=1.e10, m_r1=DMIN(mcrit_0, 7.e3), m_r2=10.*m_r1, m_r3=10.*m_r2, r1=1., r2=10., r3=20.;
            if(rbh<r1) {mc=m_r1;} else {if(rbh<r2) {mc=m_r1*exp(log(m_r2/m_r1)*log(rbh/r1)/log(r2/r1));} else
            {if(rbh<r3) {mc=m_r2*exp(log(m_r3/m_r2)*log(rbh/r2)/log(r3/r2));} else {mc=m_r3*pow(rbh/r3,3);}}}
            m_ref_mJ = DMIN(m_ref_mJ , mc);
        }
        double r_pc = rbh*1000.,r0, f0=1, target_slope=1.2;
        double slope=0; slope = target_slope * (1. - exp(-(All.Time - All.TimeBegin) / dt_to_ramp_refinement)); // gradually ramp up refinement from snapshot

        double t_00 = All.TimeBegin;
#if(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES>=1)
        t_00 = 0.1843705; // testing [for specific time chosen, hard-coded but change as needed]
#endif
#if(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES>=3)
        t_00 = -0.2; // want this to be negative so skip the ramp step for these runs
#endif
        double dtau = (All.Time - t_00) / dt_to_ramp_refinement, dtdelay=0.1, tfinal=1.;
        if(dtau < dtdelay) {slope=0;} else {slope=target_slope * (1. - exp(- ((dtau-dtdelay) / (tfinal - dtdelay)) ));} // alt model

        if(dtau < dtdelay) {slope=0;} else {if(dtau>tfinal) {slope=target_slope;} else {slope = target_slope * (dtau-dtdelay) / (tfinal - dtdelay);}}
        r0=1000.; if(r_pc<r0) {f0 *= pow(r_pc/r0,slope);}
        if(dtau < 2.*dtdelay) {slope*=0;} else if(dtau < 3.*dtdelay) {slope*=(dtau-2.*dtdelay)/dtdelay;}
        r0=100.; if(r_pc<r0) {f0 *= pow(r_pc/r0,slope);}
        if(dtau < 4.*dtdelay) {slope*=0;} else if(dtau < 5.*dtdelay) {slope*=(dtau-4.*dtdelay)/dtdelay;}
        r0=10.; if(r_pc<r0) {f0 *= pow(r_pc/r0,slope);}
        if(dtau < 6.*dtdelay) {slope*=0;} else if(dtau < 7.*dtdelay) {slope*=(dtau-6.*dtdelay)/dtdelay;}
        r0=1.; if(r_pc<r0) {f0 *= pow(r_pc/r0,slope);}
        
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES>=2) /* simpler refinement for even smaller-scale simulations */
        mcrit_0 = m_ref_mJ = 0.003; minimum_refinement_mass_in_solar = 4.e-8; f0 = 1; // 'baseline' resolution & maximum resolution target
        r0 = 0.01; if(r_pc < r0) {f0 *= pow(r_pc/r0 , 2);} // simple additional refinement criterion vs radius interior to inner radius
        f0 = DMAX(pow(r_pc / r0, 4) , 1.e-4); // optional alt - using for now, can revert to above.
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES>=3)
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES>=4)
        mcrit_0 = m_ref_mJ = 0.009; f0 = 1; r0 = 0.3; if(r_pc > r0) {f0 *= pow(r_pc/r0 , 1.5);}
#endif
        f0 = 1;
        r0 = 0.3; if(r_pc > r0) {f0 = pow(r_pc/r0 , 1.5);}
        double r0p=r0; r0 = 200.; if(r_pc > r0) {f0 = pow(r0/r0p , 1.5) * pow(r_pc/r0 , 0.75);}
        r0 = 0.1; if(r_pc < r0) {f0 *= pow(r_pc/r0 , 1);}
        r0 = 0.01; if(r_pc < r0) {f0 *= pow(r_pc/r0 , 2);}
        r0 = 0.0033; if(r_pc < r0) {f0 *= pow(r_pc/r0 , 2);}
        f0 = DMAX(f0, 1.e-4);
        double f0minfac = 30.;
        r0 = 0.001; if(r_pc < r0) {f0minfac *= pow(r_pc/r0 , 2);}
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES < 4)
        f0minfac = DMAX(f0minfac , 0.005); // may need to be further lowered later
        minimum_refinement_mass_in_solar = 1.e-9;
        f0 = DMIN(DMAX(1.,f0), f0minfac*f0);
#else
        f0minfac = DMAX(f0minfac , 0.015); // may need to be further lowered later
        f0 = DMIN(DMAX(DMAX(1.,f0),1./m_ref_mJ), f0minfac*f0);
#endif
#endif
#endif

        double M_target = f0 * DMAX( mcrit_0, m_ref_mJ ) / UNIT_MASS_IN_SOLAR;
        double M_min_absolute = minimum_refinement_mass_in_solar / UNIT_MASS_IN_SOLAR; // arbitrarily set minimum mass for refinement at any level
        double normal_median_mass = All.MaxMassForParticleSplit / 3.;
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4)
        ref_factor = DMAX(M_min_absolute / normal_median_mass, DMIN( M_target / normal_median_mass , 0.1/(normal_median_mass*UNIT_MASS_IN_SOLAR)));
#else
        ref_factor = DMAX(M_min_absolute / normal_median_mass, DMIN( M_target / normal_median_mass , 1));
#endif
        return ref_factor;
    }
#endif
    
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT)
    if(P[i].Type==0)
    {
        double mcrit_0=1.*(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT), T_eff = 1.23 * (5./3.-1.) * U_TO_TEMP_UNITS * CellP[i].InternalEnergyPred, nH_cgs = CellP[i].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS;
        double T_min_jeans = 1.e4; // dont use values below this for thermal jeans mass in refinement criterion
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
        T_min_jeans = 0.; // allow as cold as needed
#endif
        double MJ = 9.e6 * pow( (T_eff + T_min_jeans)/1.e4, 1.5) / sqrt(1.e-12 + nH_cgs); // Jeans mass (in solar), but modified with lower limit for temperature so we refine all cool gas equally, lower limit for numerical convenience for density
        if(All.ComovingIntegrationOn) {MJ *= pow(1. + (100.*COSMIC_BARYON_DENSITY_CGS) / (CellP[i].Density*All.cf_a3inv*UNIT_DENSITY_IN_CGS), 3);} // ensure that only cells much denser than cosmic mean are eligible for refinement. use 100x so even cells outside Rvir are potentially eligible
        // to check against hot gas in high-density ISM getting worse than a certain resolution level, we want to check that we don't down-grade the spatial resolution too much
        double m_ref_mJ = 0.001 * MJ;
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
        m_ref_mJ = 0.01 * MJ; // since using real thermal jeans, fully-cold, don't need to be as aggressive here
#endif
#if defined(SINK_CALC_DISTANCES)
        double rbh = P[i].Min_Distance_to_Sink * All.cf_atime; // distance to nearest BH
        if(rbh > 1.e-10 && isfinite(rbh) && rbh < 1.e10)
        {
            double r1=1., r2=10., r3=20.; // boundaries for different distance-based refinement thresholds, in physical kpc
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
            r1=0.1; r2=1.; r3=10.; // need to be customized for the problem, here refining more so smaller zone size
#endif
            double mc=1.e10, m_r1=DMIN(mcrit_0, 7.e3), m_r2=10.*m_r1, m_r3=10.*m_r2; r1/=UNIT_LENGTH_IN_KPC; r2/=UNIT_LENGTH_IN_KPC; r3/=UNIT_LENGTH_IN_KPC;
            if(rbh<r1) {mc=m_r1;} else {if(rbh<r2) {mc=m_r1*exp(log(m_r2/m_r1)*log(rbh/r1)/log(r2/r1));} else
                {if(rbh<r3) {mc=m_r2*exp(log(m_r3/m_r2)*log(rbh/r2)/log(r3/r2));} else {mc=m_r3*pow(rbh/r3,3);}}}
            
            m_ref_mJ = DMIN(m_ref_mJ , mc);
        }
#endif
        double M_target = DMAX( mcrit_0, m_ref_mJ ) / UNIT_MASS_IN_SOLAR; // enforce minimum refinement to 7000 Msun, and convert to code units, compare to 0.001xJeans mass, which is designed to target desired levels
        double normal_median_mass = All.MaxMassForParticleSplit / 3.; // code median mass from ICs
        ref_factor = DMAX(1.e-30, DMIN( M_target / normal_median_mass , 1)); // this shouldn't get larger than unity since that would exceed the normal maximum mass
        return ref_factor; // return it
    }
#endif
    
/*!
 #if defined(SINK_CALC_DISTANCES) && !defined(GRAVITY_ANALYTIC_ANCHOR_TO_PARTICLE) && !defined(SINGLE_STAR_SINK_DYNAMICS)
    ref_factor = DMIN(1.,sqrt(P[i].Min_Distance_to_Sink + 0.0001)); // this is an example of the kind of routine you could use to scale resolution with BH distance //
#endif
 */

#if 0 //defined(SINK_CALC_DISTANCES) && defined(GALSF_MERGER_STARCLUSTER_PARTICLES) && !defined(SINGLE_STAR_SINK_DYNAMICS)
    double r_pc = P[i].Min_Distance_to_Sink * All.cf_atime * UNIT_LENGTH_IN_PC;
    if(r_pc>0 && isfinite(r_pc) && r_pc<MAX_REAL_NUMBER) {
        double dx0_pc = 0.01*r_pc, dxmin_pc = 1., dxmax_pc = 1000. / All.cf_atime; // set min/max/median value desired
        double dx = DMIN(DMAX(dx0_pc,dxmin_pc),dxmax_pc) / (All.cf_atime * UNIT_LENGTH_IN_PC); // set target dx in code units
        double m_target = CellP[i].Density * dx*dx*dx; // equivalent cell mass
        ref_factor = DMIN( m_target/(All.MaxMassForParticleSplit/3.) , 1.); // return this target mass or unity
        return ref_factor;
    }
#endif

    return ref_factor;
}


#ifdef MERGE_SPLIT_NEIGHBOR_SEARCH_ACROSS_RANKS
#include "merge_split_across_ranks.h"
#endif

/*! This is the parent routine to actually determine if mergers/splits need to be performed, and if so, to do them
  modified by Takashi Okamoto (t.t.okamoto@gmail.com) on 20/6/2019
 */
/*!   -- this subroutine is not openmp parallelized at present, so there's not any issue about conflicts over shared memory. if you make it openmp, make sure you protect the writes to shared memory here! -- */
void merge_and_split_particles(void)
{
    struct flags_merg_split {
        int flag; // 0 for nothing, -1 for clipping, 1 for merging, 2 for splitting, and 3 marked as merged
        int target_index;
        double r_nearest; // splits: distance to the nearest neighbour when the split was flagged
    } *Ptmp;

    int target_for_merger,dummy=0,numngb_inbox,startnode,i,j,n; double threshold_val;
    int n_particles_merged,n_particles_split,n_particles_gas_split,MPI_n_particles_merged,MPI_n_particles_split,MPI_n_particles_gas_split;
    Ngblist.resize(NumPart);
    Gas_split=0; n_particles_merged=0; n_particles_split=0; n_particles_gas_split=0; MPI_n_particles_merged=0; MPI_n_particles_split=0; MPI_n_particles_gas_split=0;
    Ptmp = (struct flags_merg_split *) mymalloc("Ptmp", NumPart * sizeof(struct flags_merg_split));

    // TO: need initialization
    for (i = 0; i < NumPart; i++) {
      Ptmp[i].flag = 0;
      Ptmp[i].target_index = -1;
      Ptmp[i].r_nearest = 0;
    }

#ifdef MERGE_SPLIT_NEIGHBOR_SEARCH_ACROSS_RANKS
    { /* partner and nearest neighbour over all ranks, order-free choice; the merges are done here, the splits below */
        (void) target_for_merger; (void) dummy; (void) numngb_inbox; (void) startnode; (void) j; (void) n; (void) threshold_val;
        std::vector<double> r_nearest_split;
        n_particles_merged = msx::merge_and_find_splits(r_nearest_split);
        for(i = 0; i < NumPart; i++) {if(r_nearest_split[i] > 0 && P[i].Mass > 0) {Ptmp[i].flag = 2; Ptmp[i].r_nearest = r_nearest_split[i];}}
    }
#else
    /* merged positions claimed so far in this pass (primary-box image): two merges of equal masses on a regular lattice can share a
       centre of mass and would leave two cells at one point; the later one, in loop order, waits for the next pass. Only this rank's
       merges are seen. A merge that would land exactly on a cell already there waits too. (gpu_kokkos_unified 95a7aaa7c) */
    std::set<std::array<double,3>> merged_positions_this_pass;
    for (i = 0; i < NumPart; i++)
    {
        int Pi_BITFLAG = (1 << (int)P[i].Type); // bitflag for particles of type matching "i", used for restricting neighbor search
        if (P[i].Mass <= 0) continue;
#if defined(GALSF)
        if(((P[i].Type==0)||(P[i].Type==4))&&(TimeBinActive[P[i].TimeBin])) /* if SF active, allow star particles to merge if they get too small */
#else
        if((P[i].Type==0)&&(TimeBinActive[P[i].TimeBin])) /* default mode, only gas particles merged */
#endif
        {
            /* we have a gas [or eligible star] particle, ask if it needs to be merged */
            if(does_particle_need_to_be_merged(i))
            {
                /* if merging: do a neighbor loop ON THE SAME DOMAIN to determine the target */
                startnode=All.MaxPart;
                numngb_inbox = ngb_treefind_variable_targeted(P[i].Pos,P[i].KernelRadius,-1,&startnode,0,&dummy,&dummy,Pi_BITFLAG); // search for particles of matching type
                if(numngb_inbox>0)
                {
                    target_for_merger = -1;
                    threshold_val = MAX_REAL_NUMBER;
                    /* The one-way search returns the full contents of every node overlapping the search
                       sphere, not the particles inside it (no sphere test for SEARCHBOTHWAYS==0). The
                       merge target and the ambient average must be taken inside the kernel the search
                       was built with, so each candidate is tested here. (cf. kokkos 50f785c1) */
                    double h2_src = P[i].KernelRadius * P[i].KernelRadius;
#if defined(SINK_SPAWN_MERGE_WHEN_AMBIENT) && defined(SINK_WIND_SPAWN)
                    /* Characterize the ambient medium around a spawned cell, so retirement is judged
                       against the bulk flow rather than whichever single neighbor is picked as target.
                       Spawned cells excluded: a jet cell among jet cells is still resolving the outflow. */
                    int is_spawned_i = (P[i].ID==All.SpawnedWindCellID && P[i].Type==0);
                    Vec3<double> v_ambient = {0,0,0}; double m_ambient = 0, cs_ambient = 0, lnU_ambient = 0;

                    if(is_spawned_i)
                    {
                        int n_amb; for(n_amb=0; n_amb<numngb_inbox; n_amb++)
                        {
                            int j_amb = Ngblist[n_amb]; if((j_amb<0) || (j_amb==i)) {continue;}
                            {Vec3<double> dp_amb = P[i].Pos - P[j_amb].Pos; nearest_xyz(dp_amb,-1); if(dp_amb.norm_sq() >= h2_src) {continue;}}
                            if((P[j_amb].Type!=0) || (P[j_amb].Mass<=0)) {continue;}
                            if(P[j_amb].ID==All.SpawnedWindCellID) {continue;} /* ambient = non-spawned gas only */
                            double w = P[j_amb].Mass; int k; for(k=0;k<3;k++) {v_ambient[k] += w * P[j_amb].Vel[k];}
                            cs_ambient += w * CellP[j_amb].effective_soundspeed(); m_ambient += w;
                            double uj = CellP[j_amb].InternalEnergyPred;
                            if(uj > 0) {lnU_ambient += w * log(uj);}
                        }
                        if(m_ambient > 0)
                        {
                            v_ambient /= m_ambient; cs_ambient /= m_ambient; lnU_ambient /= m_ambient;
                            /* Sound speed alone, deliberately: kinematic measures of the ambient velocity
                               spread (kernel dispersion, |grad v|*cell size) are inflated near the outflow
                               by the outflow itself, so thresholding on them is circular and admits fast
                               jet material (18% and 44% of spawned cells mergeable vs 1.4%, when tested).
                               Errs toward retiring late in sheared gas: the safe direction. */
                        }
                    }
#endif
                    for(n=0; n<numngb_inbox; n++) /* loop over neighbors */
                    {
                        j = Ngblist[n]; if(j < 0) {continue;}
                        {Vec3<double> dp_c = P[i].Pos - P[j].Pos; nearest_xyz(dp_c,-1); if(dp_c.norm_sq() >= h2_src) {continue;}}
                        double m_eff = P[j].Mass; int do_allow_merger = 0; // boolean flag to check
                        if((P[j].Mass >= P[i].Mass) && (P[i].Mass+P[j].Mass < All.MaxMassForParticleSplit)) {do_allow_merger = 1;}
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
                        if(P[i].Type==4 && P[j].Type==4) {m_eff=evaluate_starstar_merger_for_starcluster_particle_pair(i,j); if(m_eff<=0) {do_allow_merger=0;} else {do_allow_merger=1;}}
#endif
#ifdef SINK_WIND_SPAWN
                        if(P[i].ID==All.SpawnedWindCellID && P[i].Type==0)
                        {
                            if(P[i].Mass>=MASS_THRESHOLD_FOR_WINDPROMO(i))
                            {
                                if((P[j].ID != All.SpawnedWindCellID) || (P[j].Mass >= MASS_THRESHOLD_FOR_WINDPROMO(j))) {do_allow_merger *= 1;} else {do_allow_merger = 0;}
                            } else if(do_allow_merger) {
                                Vec3<MyDouble> dvel_tmp = P[i].Vel - P[j].Vel; double v2_tmp = dvel_tmp.norm_sq(); double vr_tmp = dot(dvel_tmp, P[i].Pos - P[j].Pos);
                                if(vr_tmp > 0) {do_allow_merger = 0;}
                                if(v2_tmp > 0) {v2_tmp=sqrt(v2_tmp*All.cf_a2inv);} else {v2_tmp=0;}
                                if(v2_tmp >  DMIN(CellP[i].effective_soundspeed(),CellP[j].effective_soundspeed())) {do_allow_merger = 0;}
#if !defined(SINK_RIAF_SUBEDDINGTON_MODEL) && !defined(SINGLE_STAR_SINK_DYNAMICS) /* if spawning a lot of these, don't want to restrict this so much */
                                if(P[j].ID == All.SpawnedWindCellID) {do_allow_merger = 0;} // wind particles can't intermerge
#if !defined(SINGLE_STAR_FB_JETS) && !defined(SINGLE_STAR_FB_WINDS)
                                if((v2_tmp > 0.25*All.Sink_outflow_velocity) && (v2_tmp > 0.9*CellP[j].effective_soundspeed())) {do_allow_merger=0;}
#endif
#endif
                            }
#if defined(SINK_SPAWN_MERGE_WHEN_AMBIENT) && defined(SINK_WIND_SPAWN)
                            /* Retire into ambient gas only: restores the no-intermerging restriction
                               added in 9ce8be04 (2020-03-25) and disabled for STARFORGE by 22c755df. */
                            if(P[j].ID == All.SpawnedWindCellID) {do_allow_merger = 0;}
                            /* ...and only once subsonic wrt the mean ambient velocity. No ambient gas
                               in the kernel => still pure outflow. */
                            if(do_allow_merger)
                            {
                                if(!(m_ambient > 0)) {do_allow_merger = 0;}
                                else {
                                    Vec3<double> dv_amb = {P[i].Vel[0]-v_ambient[0], P[i].Vel[1]-v_ambient[1], P[i].Vel[2]-v_ambient[2]};
                                    if(dv_amb.norm()*sqrt(All.cf_a2inv) > cs_ambient) {do_allow_merger = 0;}
                                    /* ...and only once thermally equilibrated with it too. Subsonic is not
                                       enough: a contact discontinuity is by definition in pressure equilibrium
                                       with no velocity jump, so outflow material sitting at the contact passes
                                       every kinematic test while remaining a distinct phase.
                                       Compares specific internal energy, NOT an entropic function. A=P/rho^gamma
                                       is only a state function for a single-gamma ideal gas; with gamma varying
                                       by composition and temperature (EOS_GAMMA_VARIABLE, COOL_MOLECFRAC_NONEQM)
                                       equal P/rho^gamma does not mean equal entropy, so that test is not merely
                                       imprecise there but ill-founded. u needs no EOS assumption, and it is the
                                       quantity the merge actually averages: merging cells of equal u leaves u
                                       unchanged and destroys no thermal structure, while merging across a u jump
                                       averages the jump away. Deliberately a state of this cell against its own
                                       kernel rather than a property of a candidate pair: a pairwise test is
                                       evaded by picking another target or retrying next step, a cell state is
                                       not. A cell that genuinely mixes into the ISM relaxes toward the local
                                       value and becomes retirable, which is what bounds the spawned population. */
                                    if(do_allow_merger)
                                    {
                                        double ui_ = CellP[i].InternalEnergyPred;
                                        if(ui_ > 0)
                                        {
                                            double dlnU = fabs(log(ui_) - lnU_ambient);
                                            if(dlnU > SINK_SPAWN_MERGE_MAX_THERMAL_CONTRAST) {do_allow_merger = 0;}
                                        }
                                    }
                                }
                            }
#endif
                        }
#ifdef SINK_RIAF_SUBEDDINGTON_MODEL
                        /* recall 'i' was already flagged to merge; for this module can get in a timestep trap when BH surrounded only by spawns, keep waking each other up and driving down; put a timestep 'escape' clause explicitly in here -- can tune timestep for different problems of course */
                        if(P[i].Type==0 && P[j].Type==0) {
                            if((P[j].Mass >= P[i].Mass) && (P[i].Mass+P[j].Mass < All.MaxMassForParticleSplit)) {
                                double dti = get_particle_timestep_in_physical(i), dtj=get_particle_timestep_in_physical(j);
                                double dt0 = 1.e-7;
                                if(dti<dt0 || dtj<dt0) {do_allow_merger = 1;}
                            }}
#endif
                        if(P[j].ID==All.SpawnedWindCellID && P[j].Type==0) {m_eff *= 1.0e10;} /* boost this enough to ensure the spawned element will never chosen if 'real' candidate exists */
#endif
#if defined(SINK_SPAWN_NO_MERGE) && defined(SINK_WIND_SPAWN)
                        /* never merge a spawned cell, either direction: holds the population fixed so
                           merged and unmerged outflows can be compared directly. */
                        if((P[i].ID==All.SpawnedWindCellID && P[i].Type==0) ||
                           (P[j].ID==All.SpawnedWindCellID && P[j].Type==0)) {do_allow_merger=0;}
#endif
#ifdef MERGE_SPLIT_LIMIT_KINETIC_DISSIPATION
                        /* Never merge through a shock. After every module clause above (incl. the
                           SINK_RIAF timestep escape, which forces =1) so it cannot be overridden. */
                        if(do_allow_merger && (P[i].Type==0) && (P[j].Type==0) && (P[j].Mass>0) && (j>=0) && (j!=i))
                        {
                            if(merge_kinetic_dissipation_fraction(i,j) > MERGE_SPLIT_MAX_KINETIC_DISSIPATION_FRACTION) {do_allow_merger = 0;}
                        }
#endif
                        /* make sure we're not taking the same particle (and that its available to be merged into)! and that its the least-massive available candidate for merging onto */
                        if((j<0)||(j==i)||(P[j].Type!=P[i].Type)||(P[j].Mass<=0)||(Ptmp[j].flag!=0)||(m_eff>=threshold_val)) {do_allow_merger=0;}
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                        if(do_allow_merger && P[j].Type==0 && sf_channel_for_cell(j)!=SF_CHANNEL_SSP && (P[i].Mass+P[j].Mass)*UNIT_MASS_IN_SOLAR > (GALSF_RESOLVEDISM_HYBRID_M_SSP)) {do_allow_merger=0;} /* a merge never lifts Stella-band gas above M_SSP */
#endif
                        if(do_allow_merger) {threshold_val=m_eff; target_for_merger=j;} /* tell the code this can be merged! */
                    }
                    if (target_for_merger >= 0) { /* a merge must not land on a point another cell occupies, nor on one claimed in this pass */
                        Vec3<double> pos_merged = merged_position(i, target_for_merger);
                        for(n=0; n<numngb_inbox; n++)
                        {
                            int k = Ngblist[n];
                            if((k < 0) || (k == i) || (k == target_for_merger) || !(P[k].Mass > 0)) {continue;}
                            Vec3<double> dk = P[k].Pos - pos_merged; nearest_xyz(dk,-1);
                            if(dk.norm_sq() == 0) {target_for_merger = -1; break;}
                        }
                        std::array<double,3> key = {pos_merged[0], pos_merged[1], pos_merged[2]};
#ifdef BOX_PERIODIC
                        const double box3[3] = {boxSize_X, boxSize_Y, boxSize_Z};
                        for(int d = 0; d < 3; d++) {key[d] -= floor(key[d] / box3[d]) * box3[d];} /* primary-box image */
#endif
                        if(target_for_merger >= 0 && !merged_positions_this_pass.insert(key).second) {target_for_merger = -1;}
                    }
                    if (target_for_merger >= 0) { /* mark as merging pairs */
                        Ptmp[i].flag = 1; Ptmp[target_for_merger].flag = 3; Ptmp[i].target_index = target_for_merger;
                    }
                }

            }
            /* now ask if the particle needs to be split */
            else if(does_particle_need_to_be_split(i) && (Ptmp[i].flag == 0)) {
                /* a cell without a valid density has no volume to divide: it is not split on this step */
                if((P[i].Type == 0) && !((CellP[i].Density > 0) && isfinite(CellP[i].Density))) {continue;}
                /* The daughters are placed within a fraction of the distance to the nearest neighbour, so that
                   distance is taken over every neighbour on this task (no ghosts: neighbours on other tasks are not
                   seen), including ones that are themselves about to split or merge. It is recorded now, before any
                   cell is moved by the merges and splits applied below. With no neighbour at all, or one at exactly
                   the same position, the cell is not split on this step. */
                startnode=All.MaxPart;
                numngb_inbox = ngb_treefind_variable_targeted(P[i].Pos,P[i].KernelRadius,-1,&startnode,0,&dummy,&dummy,Pi_BITFLAG); // search for particles of matching type
                threshold_val = MAX_REAL_NUMBER;
                for(n=0; n<numngb_inbox; n++)
                {
                    j = Ngblist[n];
                    if((j < 0) || (j == i) || (P[j].Type != P[i].Type) || !(P[j].Mass > 0)) continue;
                    Vec3<double> dp = P[i].Pos - P[j].Pos;
                    nearest_xyz(dp);
                    double r2 = dp.norm_sq();
                    if(r2 < threshold_val) {threshold_val = r2;}
                }
                if((threshold_val < MAX_REAL_NUMBER) && (threshold_val > 0)) {
                    Ptmp[i].flag = 2; // mark for splitting
                    Ptmp[i].r_nearest = sqrt(threshold_val);
                }
            }
        }
    }
#endif /* MERGE_SPLIT_NEIGHBOR_SEARCH_ACROSS_RANKS */

    // actual merge-splitting loop loop. No tree-walk is allowed below here
    int failed_splits = 0; /* record failed splits to output warning message */
    for (i = 0; i < NumPart; i++) {
        if (Ptmp[i].flag == 1) { // merge this particle
            int did_merge = merge_particles_ij(i, Ptmp[i].target_index);
            if(did_merge == 1) {n_particles_merged++;}
        }
        if (Ptmp[i].flag == 2) {
            int did_split = split_particle_i(i, n_particles_split, Ptmp[i].r_nearest);
            if(did_split == 1) {n_particles_split++; if(P[i].Type==0) {n_particles_gas_split++;}} else {failed_splits++;}
        }
    }
    if(failed_splits) {printf ("On Task=%d with NumPart=%d we tried and failed to split %d elements, after running out of space (REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPart=%d, REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPartGas=%d ).\n We did split %d total (%d gas) elements. The elements refused are counted and asked for at the domain boundary below, which is where the capacity may be raised; they are retried once it has been.\n", ThisTask, NumPart, failed_splits, (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPart), (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPartGas), n_particles_split, n_particles_gas_split); fflush(stdout);}

#ifdef BOX_PERIODIC
    /* map the particles back onto the box (make sure they get wrapped if they go off the edges). Redundant
     when this runs at the start of a domain decomposition (which wraps after the re-order anyway), but NOT
     redundant under PARTICLE_MERGE_SPLIT_EVERY_TIMESTEP, where merge/split runs mid-step with no
     decomposition following. */
    do_box_wrapping();
#endif
    myfree(Ptmp);
    
    MPI_Allreduce(&n_particles_merged, &MPI_n_particles_merged, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#if defined(GALSF_RESOLVEDISM_SN_SPAWN) && defined(GALSF_RESOLVEDISM_FB)
    /* ---- SN ejecta-spawn executor (prototype, 2026-07-05) ----
     * Pending payloads (stored by the FB serialized pass when the kernel held less
     * gas than f*Mej) become NEW gas cells here, at the same safe point where splits
     * create particles (rearrange_particle_sequence follows immediately). The cell:
     * clone of the nearest local gas (all chemistry/RT fields sane), overridden with
     * ejecta mass + THERMAL energy + yields, at the star, moving with the star. The
     * split routine then regularizes it to local resolution; hydro drives the blast. */
    {
        int i_sp, NumPart_fixed = NumPart;
        for(i_sp = 0; i_sp < NumPart_fixed; i_sp++) {
            if(P[i_sp].Type != 4 || P[i_sp].SN_SpawnPending != 1) continue;
            if((NumPart + n_particles_split + 1 >= (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPart)) || (NumPart + n_particles_split + 1 >= (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPartGas))) { /* a gas cell: CellP must have room too */
                printf("SPAWNSN: out of particle headroom on task %d — deferring\n", ThisTask); break;}
            int tmpl = -1, q; double r2b = 1.e30;
            for(q = 0; q < N_gas; q++) {
                if(P[q].Type != 0 || P[q].Mass <= 0) continue;
                double dq[3]; int kq; double r2 = 0;
                for(kq = 0; kq < 3; kq++) {dq[kq] = P[i_sp].Pos[kq] - P[q].Pos[kq];}
                NEAREST_XYZ(dq[0], dq[1], dq[2], 1);
                for(kq = 0; kq < 3; kq++) {r2 += dq[kq]*dq[kq];}
                if(r2 < r2b) {r2b = r2; tmpl = q;}
            }
            if(tmpl < 0) {continue;} /* no local gas: retry next merge/split phase */
            long j_sp = NumPart + n_particles_split;
            P[j_sp] = P[tmpl];
            CellP[j_sp] = CellP[tmpl];
            P[j_sp].Type = 0;
            /* unique ID: split's child/generation convention applied to the template */
            P[j_sp].ID = P[tmpl].ID;
            P[j_sp].ID_child_number = P[tmpl].ID_child_number + (MyIDType)(1 << ((int)P[tmpl].ID_generation));
            P[tmpl].ID_generation = P[tmpl].ID_generation + 1; if(P[tmpl].ID_generation > 30) {P[tmpl].ID_generation = 0;}
            P[j_sp].ID_generation = P[tmpl].ID_generation;
            /* state: at the star (tiny deterministic offset), star velocity, hot */
            static constexpr uint64_t SPAWN_EJECTA_DIRECTION_RNG_SALT = gizmo_loop_rng_salt("spawn_ejecta_direction");
            int kk_sp; double phi_sp = 2.0*M_PI*particle_random_number(i_sp, SPAWN_EJECTA_DIRECTION_RNG_SALT, (uint64_t)All.Ti_Current, 0), cth_sp = 2.0*(particle_random_number(i_sp, SPAWN_EJECTA_DIRECTION_RNG_SALT, (uint64_t)All.Ti_Current, 1)-0.5);
            double dr_sp = 0.05 * P[tmpl].KernelRadius;
            double nvec_sp[3] = {sqrt(1.-cth_sp*cth_sp)*cos(phi_sp), sqrt(1.-cth_sp*cth_sp)*sin(phi_sp), cth_sp};
            for(kk_sp = 0; kk_sp < 3; kk_sp++) {
                P[j_sp].Pos[kk_sp] = P[i_sp].Pos[kk_sp] + dr_sp*nvec_sp[kk_sp];
                P[j_sp].Vel[kk_sp] = P[i_sp].Vel[kk_sp];
                CellP[j_sp].VelPred[kk_sp] = P[i_sp].Vel[kk_sp];
                CellP[j_sp].HydroAccel[kk_sp] = 0;
            }
            /* cap the ejecta at the star's mass */
            double ej_mass_sp = DMIN(P[i_sp].SpawnEjMass, P[i_sp].Mass), ej_frac_sp = (P[i_sp].SpawnEjMass > 0) ? ej_mass_sp / P[i_sp].SpawnEjMass : 0;
            P[j_sp].Mass = ej_mass_sp; CellP[j_sp].Mass = P[j_sp].Mass;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            CellP[j_sp].MassTrue = P[j_sp].Mass; CellP[j_sp].dMass = 0; CellP[j_sp].DtMass = 0;
#endif
            /* drop the template's extensive content */
            double m_ratio_sp = (P[tmpl].Mass > 0) ? P[j_sp].Mass / P[tmpl].Mass : 0;
#ifdef MAGNETIC
            CellP[j_sp].B = CellP[tmpl].B * m_ratio_sp; CellP[j_sp].BPred = CellP[tmpl].BPred * m_ratio_sp; CellP[j_sp].DtB = {}; CellP[j_sp].divB = 0; /* template field strength, not its flux */
#ifdef DIVBCLEANING_DEDNER
            CellP[j_sp].Phi = CellP[j_sp].PhiPred = CellP[j_sp].DtPhi = 0; CellP[j_sp].DtB_PhiCorr = {};
#endif
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
            {int kd_sp; for(kd_sp=0;kd_sp<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;kd_sp++) {CellP[j_sp].Dyield[kd_sp] = 0;}}
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
            CellP[j_sp].TD_NumPairs = 0; CellP[j_sp].TD_Touched = 0; /* nothing booked to the new cell */
#ifdef GALSF_RESOLVEDISM_FB
            for(int c_ = 0; c_ < N_METAL_ORIGIN_SLOTS; c_++) {CellP[j_sp].DMetalFrom[c_] = 0;}
#endif
#endif
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
            {int kd_sp; for(kd_sp=0;kd_sp<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;kd_sp++) {CellP[j_sp].Dyield_pending[kd_sp] = 0;}}
#endif
#if defined(GALSF_RESOLVEDISM_DUST)
            {int kd_sp; for(kd_sp=0;kd_sp<NUM_RESOLVEDISM_DUST;kd_sp++) {CellP[j_sp].Dust[kd_sp] = 0;}} /* fresh ejecta carry no grains */
#ifdef EXPERIMENTAL_DUST_HU_MODEL
            memset(CellP[j_sp].DustVrel, 0, sizeof(CellP[j_sp].DustVrel));
#endif
#endif
#if defined(SINK_THERMALFEEDBACK)
            CellP[j_sp].Injected_Sink_Energy = 0;
#endif
            double u_sp = (P[i_sp].SpawnEjMass > 0) ? (P[i_sp].SpawnEjEnergy / P[i_sp].SpawnEjMass) : 0;
            CellP[j_sp].InternalEnergy = CellP[j_sp].InternalEnergyPred = u_sp;
            CellP[j_sp].DtInternalEnergy = 0;
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
            CellP[j_sp].PairFluxSumMom = {}; CellP[j_sp].PairFluxSumEgy = 0; CellP[j_sp].PairFluxRecvMom = {}; CellP[j_sp].PairFluxRecvEgy = 0; CellP[j_sp].PairFluxMassRef = 0; /* none of the template's pair fluxes */
#ifdef MAGNETIC
            CellP[j_sp].PairFluxSumB = {}; CellP[j_sp].PairFluxSumBded = {}; CellP[j_sp].PairFluxRecvB = {}; CellP[j_sp].PairFluxRecvBded = {}; CellP[j_sp].PairFluxBScale = 1;
#endif
#endif
            ESTEP_BOOK(EBK_SN_CELL_TH, P[i_sp].SpawnEjEnergy); ESTEP_BOOK(EBK_SN_CELL_MAG, estep_cell_mag_energy(j_sp)); /* the SN energy the cell should carry; field copied from the template */
            /* metallicity: ejecta composition (slot0 = total Z; slots 1..27 = elements) */
            {double minv_sp = 1./DMAX(P[i_sp].SpawnEjMass, 1e-30), zs_sp = 0; int ke_sp;
             for(ke_sp = 0; ke_sp < NUM_RESOLVEDISM_ELEMENTS; ke_sp++) {
                 double X_sp = P[i_sp].SpawnEjZ[ke_sp]*minv_sp;
                 P[j_sp].Metallicity[ke_sp+1] = X_sp; if(ke_sp >= 2) {zs_sp += X_sp;} }
             P[j_sp].Metallicity[0] = zs_sp;}
            /* star bookkeeping: mass moves star -> new cell atomically here */
            P[i_sp].Mass -= P[j_sp].Mass;
#if defined(GALSF_RESOLVEDISM_FB) && defined(METALS)
            CumulMetalYieldToGas += P[j_sp].Mass * P[j_sp].Metallicity[0]; CumulMetalEjectedFromStars += P[j_sp].Mass * P[i_sp].Metallicity[0]; /* metal ledger, as the kernel deposit */
            for(int c_ = 0; c_ < N_METAL_ORIGIN_SLOTS; c_++) {CellP[j_sp].MetalMassFrom[c_] = 0;} /* the ejecta cell's metals are SN metals, not the template cell's labels (STL-336) */
            CellP[j_sp].MetalMassFrom[0] = P[j_sp].Metallicity[0]; CumulOriginToGas[0] += P[j_sp].Mass * P[j_sp].Metallicity[0];
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
            stella_origin_spawn_cell_slots(j_sp, i_sp);
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
            {printf("ORIGINSPAWN star=%llu child=%llu z_birth=%.17g z_cell=%.17g star", (unsigned long long)P[i_sp].ID, (unsigned long long)P[i_sp].ID_child_number, (double)P[i_sp].BirthMetallicity, (double)P[j_sp].Metallicity[0]); /* test: the ejecta cell's labels against the star's */
            for(int c_ = 0; c_ < N_METAL_ORIGIN_SLOTS; c_++) {printf(" %.17g", (double)P[i_sp].BirthMetalMassFrom[c_]);}
            printf(" cell"); for(int c_ = 0; c_ < N_METAL_ORIGIN_SLOTS; c_++) {printf(" %.17g", (double)CellP[j_sp].MetalMassFrom[c_]);} printf("\n");}
#endif
#endif
#endif
#if defined(GALSF_RESOLVEDISM_FB) && defined(METALS) && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
            for(int m_ = 0; m_ < NUM_METAL_SPECIES; m_++) {CumulElemToGas[m_] += P[j_sp].Mass * P[j_sp].Metallicity[m_]; CumulElemFromStars[m_] += P[j_sp].Mass * P[i_sp].Metallicity[m_];}
#endif
            if(ej_frac_sp < 1) {printf("SPAWNSN: star=%llu held only %.3g of its ejecta mass; payload scaled down to conserve mass\n", (unsigned long long)P[i_sp].ID, ej_frac_sp);}
            P[i_sp].SN_SpawnPending = 0;
#ifdef WAKEUP
            P[j_sp].wakeup = -2; NeedToWakeupParticles_local = 1; /* own timestep, not the template's */
#endif
            printf("SPAWNSN_EXEC: star=%llu -> cell m=%.4e Msun u=%.4e (T~%.2e K) tmpl_dist=%.3e kpc task=%d\n",
                (unsigned long long)P[i_sp].ID, P[j_sp].Mass*UNIT_MASS_IN_SOLAR, u_sp,
                u_sp*UNIT_ENERGY_IN_CGS/UNIT_MASS_IN_CGS*(2./3.)*PROTONMASS_CGS/BOLTZMANN_CGS*0.6, sqrt(r2b), ThisTask);
            fflush(stdout);
            n_particles_split++; n_particles_gas_split++;
        }
    }
#endif
    MPI_Allreduce(&n_particles_split, &MPI_n_particles_split, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&n_particles_gas_split, &MPI_n_particles_gas_split, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(ThisTask == 0)
    {
        if(MPI_n_particles_merged > 0 || MPI_n_particles_split > 0)
        {
            printf("Particle split/merge check: %d particles merged, %d particles split (%d gas) \n", MPI_n_particles_merged,MPI_n_particles_split,MPI_n_particles_gas_split);
        }
    }
    /* the reduction or increase of n_part by MPI_n_particles_merged will occur in rearrange_particle_sequence, which -must- be called immediately after this routine! */
    All.TotNumPart += (long long)MPI_n_particles_split;
    All.TotN_gas += (long long)MPI_n_particles_gas_split;
    Gas_split = n_particles_gas_split; // specific to the local processor //
    NumPart += (n_particles_split - n_particles_gas_split); // specific to the local processor; note the gas split number will be added below, this is just non-gas splits //
}




/*! This is the routine that does the particle splitting. Note this is a tricky operation if we're not using meshes to divide the volume,
    so care needs to be taken modifying this so that it's done in a way that is (1) conservative, (2) minimizes perturbations to the
    volumetric quantities of the flow, and (3) doesn't crash the tree or lead to particle 'overlap'
    Modified by Takashi Okamoto on 20/6/2019.  */
/*! Elements this rank wanted to create since the last domain boundary and could not, for want of particle
    storage. Splitting refuses rather than growing storage under itself -- growing would move the arrays the
    standing tree and the active list are indexing, and the capacity is that tree's node-index base -- so the
    demand is remembered here and the next domain boundary, which is where capacity may move, asks for it.
    Per-rank and never communicated: the boundary reduces it along with everything else it decides from. */
static int UnmetSplitDemand = 0;
int gizmo_get_unmet_split_demand(void) {return UnmetSplitDemand;}
void gizmo_reset_unmet_split_demand(void) {UnmetSplitDemand = 0;}

int split_particle_i(int i, int n_particles_split, double r_near)
{
    double mass_of_new_particle;
    if( ((P[i].Type==0) && (NumPart + n_particles_split + 1 >= (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPartGas))) || (NumPart + n_particles_split + 1 >= (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPart)) )
    {
        /* Bounded: a run pinned at its capacity ceiling refuses splits every step, and the count is only ever
           a request for slots, so it never needs to exceed what a rank could hold. */
        if(UnmetSplitDemand < All.MaxPartExpandable) {UnmetSplitDemand++;}
        //printf ("On Task=%d with NumPart=%d we tried to split a particle, but there is no space left...(All.MaxPart=%d). Try using more nodes, or raising PartAllocFac, or changing the split conditions to avoid this.\n", ThisTask, NumPart, All.MaxPart); fflush(stdout);
        return 0; /* the caller counts and reports failed splits */
    }
#ifndef SPAWN_PARTICLES_VIA_SPLITTING
    if(P[i].Type != 0) {printf("Splitting Non-Gas Particle: i=%d ID=%llu Type=%d \n",i,(unsigned long long) P[i].ID,P[i].Type);} //fflush(stdout); endrun(8889);
#endif

    /* here is where the details of the split are coded, the rest is bookkeeping */
    mass_of_new_particle = 0.5;

    int k; double phi,cos_theta;
    k=0;
    static constexpr uint64_t SPLIT_DIRECTION_RNG_SALT = gizmo_loop_rng_salt("split_direction");
    phi = 2.0*M_PI*particle_random_number(i, SPLIT_DIRECTION_RNG_SALT, (uint64_t)All.Ti_Current, 0); // random from 0 to 2pi //
    cos_theta = 2.0*(particle_random_number(i, SPLIT_DIRECTION_RNG_SALT, (uint64_t)All.Ti_Current, 1)-0.5); // random between 1 to -1 //
    /* set d_r to the Voronoi-optimal daughter offset: d = (V_daughter)^{1/NDIMS}/2 = 2^{-(NDIMS+1)/NDIMS} * dx_eff,
       placing each daughter at its sub-cell centroid. minimizes O(d^2) perturbations to neighbor density estimates
       while maintaining a glass-like configuration. dimension-general: 0.397*dx_eff in 3D, 0.354 in 2D, 0.25 in 1D */
    double dx_eff = P[i].Get_Particle_Size(), dx_h = KERNEL_CORE_SIZE * P[i].KernelRadius;
    dx_eff = DMAX(DMIN(dx_eff, 3.*dx_h), 0.1*dx_h); // clamp to reasonable range relative to kernel radius
    dx_h = r_near; dx_eff = DMAX(DMIN(dx_eff, 3.*dx_h), 0.1*dx_h); // clamp to reasonable range relative to nearest-neighbor distance
    double d_r = pow(0.5, (NUMDIMS + 1.) / (double)NUMDIMS) * dx_eff; // 2^{-(NDIMS+1)/NDIMS} * dx_eff
    d_r = DMIN(d_r, 0.4 * r_near); // keep displacement well within nearest-neighbor distance
    /*
    double r_near = sqrt(r2_nearest);
    double rkern = P[i].Get_Particle_Size();
    if(rkern < r_near) {rkern = r_near;}
    r_near *= 0.35;
    double d_r = 0.25 * rkern; // needs to be epsilon*KernelRadius where epsilon<<1, to maintain stability //
    d_r = DMAX( DMAX(0.1*r_near , 0.005*rkern) , DMIN(d_r , r_near) ); // use a 'buffer' to limit to some multiple of the distance to the nearest particle //
    */ // the change above appears to cause some numerical instability //
#ifndef SELFGRAVITY_OFF
    d_r = DMAX(d_r , 2.0*EPSILON_FOR_TREERND_SUBNODE_SPLITTING * ForceSoftening_KernelRadius(i));
#endif
#ifdef BOX_BND_PARTICLES
    if(P[i].Type != 0 && P[i].ID == 0) {d_r *= 1.e-3;}
#endif

    /* find the first non-gas particle and move it to the end of the particle list */
    long j = NumPart + n_particles_split;
    /* set the pointers equal to one another -- all quantities get copied, we only have to modify what needs changing */
    P[j] = P[i];
    //memcpy(P[j],P[i],sizeof(struct particle_data)); // safer copy to make sure we don't just end up with a pointer re-direct

#ifdef CHIMES
    int abunIndex;
    ChimesGasVars[j] = ChimesGasVars[i];
    allocate_gas_abundances_memory(&(ChimesGasVars[j]), &ChimesGlobalVars);
    for (abunIndex = 0; abunIndex < ChimesGlobalVars.totalNumberOfSpecies; abunIndex++) {ChimesGasVars[j].abundances[abunIndex] = ChimesGasVars[i].abundances[abunIndex];}
#endif

    // need to assign new particle a unique ID:
    // new method: preserve the original "ID" field, but assign a unique -child- ID: this is unique up to ~32 *GENERATIONS* of repeated splitting!
    P[j].ID_child_number = P[i].ID_child_number + (MyIDType)(1 << ((int)P[i].ID_generation)); // particle 'i' retains its child number; this ensures uniqueness
    P[i].ID_generation = P[i].ID_generation + 1;
    if(P[i].ID_generation > 30) {P[i].ID_generation=0;} // roll over at 32 generations (unlikely to ever reach this)
    P[j].ID_generation = P[i].ID_generation; // ok, all set!

    /* assign masses to both particles (so they sum correctly), but first record some numbers in case we need them below */
    double mass_before_split = 0, density_before_split = 0, volume_before_split = 0; mass_before_split = P[i].Mass; // save for use below
    if(P[i].Type==0) {density_before_split = CellP[i].Density; volume_before_split = mass_before_split/density_before_split;} // save for use below
    P[j].Mass = mass_of_new_particle * P[i].Mass;
    P[j].dp = mass_of_new_particle * P[i].dp; P[i].dp -= P[j].dp; /* the copy took the parent's pending kick: share it, or the tree gets it twice */
    P[i].Mass -= P[j].Mass;
    if(P[i].Type==0) {CellP[j].Mass = P[j].Mass; CellP[i].Mass = P[i].Mass;} // CellP[] is sized All.MaxPartGas; only gas splits get CellP writes
#ifdef BOX_BND_PARTICLES
    if(P[i].ID==0)  {P[j].ID=1; double m0=P[i].Mass+P[j].Mass; P[i].Mass=P[j].Mass=m0;}
    if(P[i].Type==0) {CellP[i].Mass = P[i].Mass; CellP[j].Mass = P[j].Mass;}
#endif

    /* prepare to shift the particle locations according to the random number we drew above */
    double dx, dy, dz;
#if (NUMDIMS == 1)
    dy=dz=0; dx=d_r; // here the split direction is trivial //
#else
    /* in 2D and 3D its not so trivial how to split the directions */
    double sin_theta = sqrt(1 - cos_theta*cos_theta);
    dx = d_r * sin_theta * cos(phi);
    dy = d_r * sin_theta * sin(phi);
    dz = d_r * cos_theta;
#if (NUMDIMS == 2)
    dz=0; dx=d_r*cos(phi); dy=d_r*sin(phi);
#endif
#endif

    if(P[i].Type==0)
    {
        /* set the pointers equal to one another -- all quantities get copied, we only have to modify what needs changing */
        CellP[j] = CellP[i];
        //memcpy(CellP[j],CellP[i],sizeof(struct gas_cell_data)); // safer copy to make sure we don't just end up with a pointer re-direct
        /* boost the condition number to be conservative, so we don't trigger madness in the kernel */
        CellP[i].ConditionNumber *= 10.0;
        CellP[j].ConditionNumber = CellP[i].ConditionNumber;
#ifdef MAGNETIC
        /* we evolve the -conserved- VB and Vphi, so this must be partitioned */
        {
            auto B_before_split = CellP[i].B * (1.0 / volume_before_split); /* calculate the real value of B pre-split to know what we need to correctly re-initialize to once the volume partition can be recomputed */
            CellP[j].BField_prerefinement = B_before_split; CellP[i].BField_prerefinement = B_before_split; /* record the real value of B pre-split */
            CellP[j].B = CellP[i].B * mass_of_new_particle; CellP[i].B -= CellP[j].B; /* take a reasonable -guess- for the new updated conserved B */
            CellP[j].BPred = CellP[i].BPred * mass_of_new_particle; CellP[i].BPred -= CellP[j].BPred; CellP[j].DtB = CellP[i].DtB * mass_of_new_particle; CellP[i].DtB -= CellP[j].DtB; /* partition these terms as well, doesn't have much effect if zero them, since before re-calc anyways */
#if defined(SGCHEM) && defined(GALSF_RESOLVEDISM_FB)
            CellP[j].DtEnergyMHDNum = CellP[i].DtEnergyMHDNum * mass_of_new_particle; CellP[i].DtEnergyMHDNum -= CellP[j].DtEnergyMHDNum; /* ledger rate partitioned with the mass (STL-428) */
#endif
            //CellP[j].BPred = CellP[j].B; CellP[i].BPred = CellP[i].B; CellP[j].DtB = CellP[i].DtB = {}; /* set BPred equal to the conserved B, and zero the time derivatives and cleaning terms */
        }
        CellP[j].divB = mass_of_new_particle * CellP[i].divB; CellP[i].divB -= CellP[j].divB; //CellP[i].divB = CellP[j].divB = 0; /* this will be self-consistently recomputed on the next timestep */
#ifdef DIVBCLEANING_DEDNER
        CellP[j].Phi = mass_of_new_particle * CellP[i].Phi; CellP[i].Phi -= CellP[j].Phi; CellP[j].DtPhi = mass_of_new_particle * CellP[i].DtPhi; CellP[i].DtPhi -= CellP[j].DtPhi; CellP[j].PhiPred = mass_of_new_particle * CellP[i].PhiPred; CellP[i].PhiPred -= CellP[j].PhiPred; /* same partition as above */
        CellP[j].DtB_PhiCorr = CellP[i].DtB_PhiCorr * mass_of_new_particle; CellP[i].DtB_PhiCorr -= CellP[j].DtB_PhiCorr; /* same partition as above */
        //CellP[i].Phi = CellP[i].PhiPred = CellP[i].DtPhi = CellP[j].Phi = CellP[j].PhiPred = CellP[j].DtPhi = 0; for(k=0;k<3;k++) {CellP[i].DtB_PhiCorr[k] = CellP[j].DtB_PhiCorr[k] = 0;} /* zero the time derivatives and cleaning terms: these will be re-calculated self-consistently from the new mesh configuration */
#endif
        /* ideally, particle-splits should be accompanied by a re-partition of the density via the density() call for the particles affected, after the tree-reconstruction, with quantities like B used to re-calculate after */
#endif
#ifdef RADTRANSFER
        for(k=0;k<N_RT_FREQ_BINS;k++)
        {
            int k_dir; k_dir=0;
            CellP[j].Rad_E_gamma[k] = mass_of_new_particle * CellP[i].Rad_E_gamma[k]; CellP[i].Rad_E_gamma[k] -= CellP[j].Rad_E_gamma[k];
#if defined(RT_EVOLVE_ENERGY)
            CellP[j].Rad_E_gamma_Pred[k] = mass_of_new_particle * CellP[i].Rad_E_gamma_Pred[k]; CellP[i].Rad_E_gamma_Pred[k] -= CellP[j].Rad_E_gamma_Pred[k];
            CellP[j].Dt_Rad_E_gamma[k] = mass_of_new_particle * CellP[i].Dt_Rad_E_gamma[k]; CellP[i].Dt_Rad_E_gamma[k] -= CellP[j].Dt_Rad_E_gamma[k];
#endif
#if defined(RT_EVOLVE_FLUX)
            for(k_dir=0;k_dir<3;k_dir++)
            {
                CellP[j].Rad_Flux[k][k_dir] = mass_of_new_particle * CellP[i].Rad_Flux[k][k_dir]; CellP[i].Rad_Flux[k][k_dir] -= CellP[j].Rad_Flux[k][k_dir];
                CellP[j].Rad_Flux_Pred[k][k_dir] = mass_of_new_particle * CellP[i].Rad_Flux_Pred[k][k_dir]; CellP[i].Rad_Flux_Pred[k][k_dir] -= CellP[j].Rad_Flux_Pred[k][k_dir];
                CellP[j].Dt_Rad_Flux[k][k_dir] = mass_of_new_particle * CellP[i].Dt_Rad_Flux[k][k_dir]; CellP[i].Dt_Rad_Flux[k][k_dir] -= CellP[j].Dt_Rad_Flux[k][k_dir];
            }
#endif
#ifdef RT_EVOLVE_INTENSITIES
            for(k_dir=0;k_dir<N_RT_INTENSITY_BINS;k_dir++)
            {
                CellP[j].Rad_Intensity[k][k_dir] = mass_of_new_particle * CellP[i].Rad_Intensity[k][k_dir]; CellP[i].Rad_Intensity[k][k_dir] -= CellP[j].Rad_Intensity[k][k_dir];
                CellP[j].Rad_Intensity_Pred[k][k_dir] = mass_of_new_particle * CellP[i].Rad_Intensity_Pred[k][k_dir]; CellP[i].Rad_Intensity_Pred[k][k_dir] -= CellP[j].Rad_Intensity_Pred[k][k_dir];
                CellP[j].Dt_Rad_Intensity[k][k_dir] = mass_of_new_particle * CellP[i].Dt_Rad_Intensity[k][k_dir]; CellP[i].Dt_Rad_Intensity[k][k_dir] -= CellP[j].Dt_Rad_Intensity[k][k_dir];
            }
#endif
        }
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        double dmass = mass_of_new_particle * CellP[i].DtMass;
        CellP[j].DtMass = dmass;
        CellP[i].DtMass -= dmass;
        dmass = mass_of_new_particle * CellP[i].dMass;
        CellP[j].dMass = dmass;
        CellP[i].dMass -= dmass;
        CellP[j].GravWorkTerm = {}; CellP[i].GravWorkTerm = {}; //= mass_of_new_particle * ...; //appears more stable with this zero'd
        CellP[j].MassTrue = mass_of_new_particle * CellP[i].MassTrue;
        CellP[i].MassTrue -= CellP[j].MassTrue;
#endif
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
        for(k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {CellP[j].Dyield_pending[k] = 0;} /* pending exchange stays with the parent */
#endif
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        { /* pair-flux sums are absolute: share them with the mass */
            double f = mass_of_new_particle;
            CellP[j].PairFluxSumMom = CellP[i].PairFluxSumMom * f; CellP[i].PairFluxSumMom -= CellP[j].PairFluxSumMom;
            CellP[j].PairFluxSumEgy = CellP[i].PairFluxSumEgy * f; CellP[i].PairFluxSumEgy -= CellP[j].PairFluxSumEgy;
            CellP[j].PairFluxRecvMom = CellP[i].PairFluxRecvMom * f; CellP[i].PairFluxRecvMom -= CellP[j].PairFluxRecvMom;
            CellP[j].PairFluxRecvEgy = CellP[i].PairFluxRecvEgy * f; CellP[i].PairFluxRecvEgy -= CellP[j].PairFluxRecvEgy;
#ifdef MAGNETIC
            CellP[j].PairFluxSumB = CellP[i].PairFluxSumB * f; CellP[i].PairFluxSumB -= CellP[j].PairFluxSumB;
            CellP[j].PairFluxSumBded = CellP[i].PairFluxSumBded * f; CellP[i].PairFluxSumBded -= CellP[j].PairFluxSumBded;
            CellP[j].PairFluxRecvB = CellP[i].PairFluxRecvB * f; CellP[i].PairFluxRecvB -= CellP[j].PairFluxRecvB;
            CellP[j].PairFluxRecvBded = CellP[i].PairFluxRecvBded * f; CellP[i].PairFluxRecvBded -= CellP[j].PairFluxRecvBded;
#endif
            CellP[j].PairFluxMassRef = CellP[i].PairFluxMassRef * f; CellP[i].PairFluxMassRef -= CellP[j].PairFluxMassRef; /* m/m_ref unchanged on both */
        }
#endif
#if defined(SINK_THERMALFEEDBACK)
        CellP[j].Injected_Sink_Energy = mass_of_new_particle * CellP[i].Injected_Sink_Energy; CellP[i].Injected_Sink_Energy -= CellP[j].Injected_Sink_Energy; /* pending energy (not specific): partition with the mass */
#endif
#ifdef COSMIC_RAY_FLUID
#if defined(CRFLUID_INJECTION_AT_SHOCKS)
        CellP[j].DtCREgyNewInjectionFromShocks = mass_of_new_particle * CellP[i].DtCREgyNewInjectionFromShocks; CellP[i].DtCREgyNewInjectionFromShocks -= CellP[j].DtCREgyNewInjectionFromShocks;
#endif
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
        CellP[j].Sink_CR_Energy_Available_For_Injection = mass_of_new_particle * CellP[i].Sink_CR_Energy_Available_For_Injection; CellP[i].Sink_CR_Energy_Available_For_Injection -= CellP[j].Sink_CR_Energy_Available_For_Injection;
#endif
        int k_CRegy; for(k_CRegy=0;k_CRegy<N_CR_PARTICLE_BINS;k_CRegy++) {
            CellP[j].CosmicRayEnergy[k_CRegy] = mass_of_new_particle * CellP[i].CosmicRayEnergy[k_CRegy]; CellP[i].CosmicRayEnergy[k_CRegy] -= CellP[j].CosmicRayEnergy[k_CRegy];
            CellP[j].CosmicRayEnergyPred[k_CRegy] = mass_of_new_particle * CellP[i].CosmicRayEnergyPred[k_CRegy]; CellP[i].CosmicRayEnergyPred[k_CRegy] -= CellP[j].CosmicRayEnergyPred[k_CRegy];
            CellP[j].DtCosmicRayEnergy[k_CRegy] = mass_of_new_particle * CellP[i].DtCosmicRayEnergy[k_CRegy]; CellP[i].DtCosmicRayEnergy[k_CRegy] -= CellP[j].DtCosmicRayEnergy[k_CRegy];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
            CellP[j].CosmicRay_Number_in_Bin[k_CRegy] = mass_of_new_particle * CellP[i].CosmicRay_Number_in_Bin[k_CRegy]; CellP[i].CosmicRay_Number_in_Bin[k_CRegy] -= CellP[j].CosmicRay_Number_in_Bin[k_CRegy];
            CellP[j].DtCosmicRay_Number_in_Bin[k_CRegy] = mass_of_new_particle * CellP[i].DtCosmicRay_Number_in_Bin[k_CRegy]; CellP[i].DtCosmicRay_Number_in_Bin[k_CRegy] -= CellP[j].DtCosmicRay_Number_in_Bin[k_CRegy];
#endif
            CellP[j].CosmicRayFlux[k_CRegy] = CellP[i].CosmicRayFlux[k_CRegy] * mass_of_new_particle; CellP[i].CosmicRayFlux[k_CRegy] -= CellP[j].CosmicRayFlux[k_CRegy];
            CellP[j].CosmicRayFluxPred[k_CRegy] = CellP[i].CosmicRayFluxPred[k_CRegy] * mass_of_new_particle; CellP[i].CosmicRayFluxPred[k_CRegy] -= CellP[j].CosmicRayFluxPred[k_CRegy];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            for(k=0;k<2;k++)
            {
                CellP[j].CosmicRayAlfvenEnergy[k_CRegy][k] = mass_of_new_particle * CellP[i].CosmicRayAlfvenEnergy[k_CRegy][k]; CellP[i].CosmicRayAlfvenEnergy[k_CRegy][k] -= CellP[j].CosmicRayAlfvenEnergy[k_CRegy][k];
                CellP[j].CosmicRayAlfvenEnergyPred[k_CRegy][k] = mass_of_new_particle * CellP[i].CosmicRayAlfvenEnergyPred[k_CRegy][k]; CellP[i].CosmicRayAlfvenEnergyPred[k_CRegy][k] -= CellP[j].CosmicRayAlfvenEnergyPred[k_CRegy][k];
                CellP[j].DtCosmicRayAlfvenEnergy[k_CRegy][k] = mass_of_new_particle * CellP[i].DtCosmicRayAlfvenEnergy[k_CRegy][k]; CellP[i].DtCosmicRayAlfvenEnergy[k_CRegy][k] -= CellP[j].DtCosmicRayAlfvenEnergy[k_CRegy][k];
            }
#endif
        }
#endif

#if (GALSF_ISMDUSTCHEM_MODEL & 2) && defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
        int l;
        double total_bin_num, total_bin_mass;
        for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {
            for(l=0;l<NUM_ISMDUSTCHEM_SIZE_BINS;l++) {
                total_bin_num = mass_of_new_particle * CellP[i].ISMDustChem_Dust_NumberInBin[k][l]; /* dust grain number conserving */
                total_bin_mass = mass_of_new_particle * get_ISMDustChemEvo_bin_mass(i,k,l); /* dust grain mass conserving */
                update_ISMDustChemEvo_bin_number_and_slope(j,k,l,total_bin_num,total_bin_mass); /* update new particle */
                update_ISMDustChemEvo_bin_number_and_slope(i,k,l,total_bin_num,total_bin_mass); /* update old particle */
            }
        }
#endif
        /* use a better particle shift based on the moment of inertia tensor to place new particles in the direction which is less well-sampled */
#if (NUMDIMS > 1)        
        double norm=0, dp[3]; int m; dp[0]=dp[1]=dp[2]=0;

        // get the eigenvector of NV_T that has the largest eigenvalue (= sparsest sampling direction, if assume equal-mass particles, for our definition of NV_T)
        double nvt[NUMDIMS*NUMDIMS]={0}; for(k=0;k<NUMDIMS;k++) {for(m=0;m<NUMDIMS;m++) {nvt[NUMDIMS*k + m]=CellP[i].NV_T[k][m];}} // auxiliary array to store NV_T in for feeding to GSL eigen routine
        gsl_matrix_view M = gsl_matrix_view_array(nvt,NUMDIMS,NUMDIMS); gsl_vector *eigvals = gsl_vector_alloc(NUMDIMS); gsl_matrix *eigvecs = gsl_matrix_alloc(NUMDIMS,NUMDIMS);
        gsl_eigen_symmv_workspace *v = gsl_eigen_symmv_alloc(NUMDIMS); gsl_eigen_symmv(&M.matrix, eigvals, eigvecs, v);
        int min_eigvec_index = 0; double max_eigval = -MAX_REAL_NUMBER; //
        for(k=0;k<NUMDIMS;k++) {if(gsl_vector_get(eigvals,k) > max_eigval) {max_eigval = gsl_vector_get(eigvals,k); min_eigvec_index=k;}}
        for(k=0;k<NUMDIMS;k++) {dp[k] = gsl_matrix_get(eigvecs, k, min_eigvec_index);}
#ifdef MERGE_SPLIT_NEIGHBOR_SEARCH_ACROSS_RANKS
        { /* the axis must not hang on round-off (on a lattice the eigenvalues coincide, and which one is largest follows the neighbour order): if the largest eigenvalue is not separated from the next, the axis comes from the cell's own random stream, kept perpendicular to the direction of the smallest eigenvalue if that one is separated; otherwise the eigenvector's sign is fixed by its first component above 0.45 of its length (not the largest one: two of equal size, as along a lattice diagonal, would leave it to round-off) */
            double lam[3] = {0, 0, 0}; int imin = 0; for(k=0;k<NUMDIMS;k++) {lam[k] = gsl_vector_get(eigvals,k); if(lam[k] < lam[imin]) {imin = k;}}
            double lmax = lam[min_eigvec_index], lmin = lam[imin], lmid = (NUMDIMS == 3) ? (lam[0] + lam[1] + lam[2] - lmax - lmin) : lmin;
            const double tol = 1.e-6 * fabs(lmax);
            if(lmax - lmid <= tol)
            {
                static constexpr uint64_t SPLIT_AXIS_DEGENERATE_RNG_SALT = gizmo_loop_rng_salt("split_axis_degenerate");
                double u1 = particle_random_number(i, SPLIT_AXIS_DEGENERATE_RNG_SALT, (uint64_t)All.Ti_Current, 0), u2 = particle_random_number(i, SPLIT_AXIS_DEGENERATE_RNG_SALT, (uint64_t)All.Ti_Current, 1);
                double ct = (NUMDIMS == 3) ? 2.*u1 - 1. : 0., st = sqrt(1. - ct*ct), ph = 2.*M_PI*u2;
                dp[0] = st*cos(ph); dp[1] = st*sin(ph); dp[2] = ct;
                if(NUMDIMS == 3) {if(lmid - lmin > tol) {
                    double e_min[3], dot_min = 0, n2 = 0; for(k=0;k<3;k++) {e_min[k] = gsl_matrix_get(eigvecs, k, imin); dot_min += dp[k]*e_min[k]; n2 += e_min[k]*e_min[k];}
                    if(n2 > 0) {double q[3], q2 = 0; for(k=0;k<3;k++) {q[k] = dp[k] - dot_min*e_min[k]/n2; q2 += q[k]*q[k];} if(q2 > 1.e-4) {for(k=0;k<3;k++) {dp[k] = q[k];}}}
                }}
            }
            else
            {
                double n2 = 0; for(k=0;k<NUMDIMS;k++) {n2 += dp[k]*dp[k];}
                int kfix = 0; for(k=NUMDIMS-1;k>=0;k--) {if(fabs(dp[k]) > 0.45*sqrt(n2)) {kfix = k;}}
                if(dp[kfix] < 0) {for(k=0;k<NUMDIMS;k++) {dp[k] = -dp[k];}}
            }
        }
#endif
        gsl_eigen_symmv_free(v); gsl_vector_free(eigvals); gsl_matrix_free(eigvecs);
        for(k=0;k<NUMDIMS;k++) {norm += dp[k] * dp[k];}
        if(norm > 0)
        {
            norm = 1/sqrt(norm);
            static constexpr uint64_t SPLIT_AXIS_SIGN_RNG_SALT = gizmo_loop_rng_salt("split_axis_sign");
            double qq = particle_random_number(i, SPLIT_AXIS_SIGN_RNG_SALT, (uint64_t)All.Ti_Current, 0);
            if(qq < 0.5) {norm *= -1.;} // randomly decide which direction along principle axis to orient split (since this is arbitrary, this helps prevent accidental collisions)
            for(k=0;k<NUMDIMS;k++) {dp[k] *= norm;}
            /* project dp onto the isodensity plane (perpendicular to grad_rho): placing daughters on the same
               isodensity surface eliminates the leading O(d . grad_rho) density mismatch between the two daughters,
               which is first-order in d and dominates over the second-order neighbor perturbation the NV_T direction minimizes */
            {
                double grad_rho[3]={0}, grad_rho_norm=0;
                for(k=0;k<NUMDIMS;k++) {grad_rho[k]=CellP[i].Gradients.Density[k]; grad_rho_norm+=grad_rho[k]*grad_rho[k];}
                grad_rho_norm = sqrt(grad_rho_norm);
                if(grad_rho_norm > 0 && CellP[i].Density > 0) {
                    double relative_gradient = grad_rho_norm * P[i].Get_Particle_Size() / CellP[i].Density; // dimensionless: |grad_rho|*dx/rho
                    if(relative_gradient > 0.1) { // non-trivial gradient: project dp onto isodensity plane
                        double dot=0; for(k=0;k<NUMDIMS;k++) {dot += dp[k] * grad_rho[k] / grad_rho_norm;}
                        double dp_perp[3]={0}, perp_norm=0;
                        for(k=0;k<NUMDIMS;k++) {dp_perp[k] = dp[k] - dot*(grad_rho[k]/grad_rho_norm); perp_norm += dp_perp[k]*dp_perp[k];}
                        perp_norm = sqrt(perp_norm);
                        if(perp_norm > 0.1) {for(k=0;k<NUMDIMS;k++) {dp[k] = dp_perp[k] / perp_norm;}} // adopt projected direction; else dp near-parallel to grad_rho, fall through to NV_T direction
                    }
                }
            }
            dx=d_r*dp[0]; dy=d_r*dp[1]; dz=d_r*dp[2];
        }
#endif
#ifdef WAKEUP  /* TO: rather conservative. But we want to update Density and KernelRadius after the particle masses were changed */
        P[i].wakeup = -2; P[j].wakeup = -2; NeedToWakeupParticles_local = 1; wakeup_list_note(i); wakeup_list_note(j); /* -2 = split; only the sign is semantic, the value is for attribution.
            NB the daughter needs no ActiveParticleList push: the timebin splice below puts it on the
            parent's cadence, so force_update_hmax covers it from the next step; within the remainder of
            THIS step its own leaf is covered by the child-kernel hmax bump in force_add_element_to_tree */
#endif

    } // closes special operations required only of gas particles

    /* this is allowed to push particles over the 'edges' of periodic boxes, because we will call the box-wrapping routine immediately below.
     but it is important that the periodicity of the box be accounted for in relative positions and that we correct for this before allowing
     any other operations on the particles */
#ifdef TEST_WAKEUP_DUMP
    printf("TEST_SPLIT_DUMP step %lld task %d ID %llu h %.9e r_near %.9e d_r %.9e parent %.12e %.12e %.12e offset %.12e %.12e %.12e\n", (long long) All.NumCurrentTiStep, ThisTask, (unsigned long long) P[i].ID,
           (double) P[i].KernelRadius, (double) r_near, (double) d_r, (double) P[i].Pos[0], (double) P[i].Pos[1], (double) P[i].Pos[2], dx, dy, dz); /* daughters at parent +- offset */
#endif
    P[i].Pos[0] += dx; P[j].Pos[0] -= dx; P[i].Pos[1] += dy; P[j].Pos[1] -= dy; P[i].Pos[2] += dz; P[j].Pos[2] -= dz;

#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    P[i].Time_Of_Last_MergeSplit = All.Time; P[j].Time_Of_Last_MergeSplit = All.Time;
#endif
    
    /* Under PARTICLE_MERGE_SPLIT_EVERY_TIMESTEP the daughter must be spliced into the live tree and the
       timebin lists, since no decomposition follows this call. In the default configuration these are
       deliberately skipped: merge/split then runs only at the start of a domain decomposition, which
       frees and rebuilds the tree before anything walks it, so the daughter needs no insertion. */
#ifdef PARTICLE_MERGE_SPLIT_EVERY_TIMESTEP
    long bin = P[i].TimeBin;
    if(FirstInTimeBin[bin] < 0) {FirstInTimeBin[bin]=j; LastInTimeBin[bin]=j; NextInTimeBin[j]=-1; PrevInTimeBin[j]=-1;} /* only particle in this time bin on this task */
    else {NextInTimeBin[j]=FirstInTimeBin[bin]; PrevInTimeBin[j]=-1; PrevInTimeBin[FirstInTimeBin[bin]]=j; FirstInTimeBin[bin]=j;} /* there is already at least one particle; add this one "to the front" of the list */
    force_add_element_to_tree(i, j);
#endif
    
#if defined(MHD_CONSERVE_B_ON_REFINEMENT)
    /* flag cells as having just undergone refinement/derefinement for other subroutines to be aware */
    CellP[j].recent_refinement_flag = CellP[i].recent_refinement_flag = 1;
#endif

    return 1; // completed routine successfully
}



/*! Routine to merge particle 'i' into particle 'j'
    The volumetric quantities (density, pressure, gradients, kernel lengths)
    can be re-estimated after the merger operation. but we need to make sure
    all conserved quantities are appropriately dealt with. This also requires some care, to be
    done appropriately, but is a little bit less sensitive and more well-defined compared to
    particle splitting */
/* where merging i into j puts the survivor: their centre of mass, measured from i across the nearest periodic image */
static Vec3<double> merged_position(int i, int j)
{
    double wt_j = P[j].Mass / (P[j].Mass + P[i].Mass);
    Vec3<double> dp = P[j].Pos - P[i].Pos;
    nearest_xyz(dp,-1);
    return P[i].Pos + dp * wt_j;
}

int merge_particles_ij(int i, int j)
{
    int k;
    if(P[i].Mass <= 0)
    {
        P[i].Mass = 0; if(P[i].Type==0) {CellP[i].Mass = P[i].Mass;} /* CellP only exists for gas */
        return 0;
    }
    if(P[j].Mass <= 0)
    {
        P[j].Mass = 0; if(P[j].Type==0) {CellP[j].Mass = P[j].Mass;}
        return 0;
    }
    double mtot = P[j].Mass + P[i].Mass;
    double wt_i = P[i].Mass / mtot;
    double wt_j = P[j].Mass / mtot;
    
    if(((P[i].Type==0)||(P[j].Type==0)) && (P[j].Type!=P[i].Type)) {printf("WARNING: code is trying to merge a gas cell with a non-gas particle. I dont know how to do this. Exiting the merge subroutine."); fflush(stdout); return 0;}

    int swap_ids = 0; if(P[i].Mass > P[j].Mass) {swap_ids = 1;} /* retain the IDs of the more massive progenitor */
#ifdef SINK_WIND_SPAWN
    if(P[i].ID == All.SpawnedWindCellID) {swap_ids = 0;} /* don't copy an agn wind id */
    if(P[j].ID == All.SpawnedWindCellID) {P[j].ID = All.SpawnedWindCellID + 1;} /* offset this to avoid checks through code */
#endif
    if(swap_ids) {P[j].ID=P[i].ID; P[j].ID_child_number=P[i].ID_child_number; P[j].ID_generation=P[i].ID_generation;} /* swap the ids so save the desired set */
    
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    if(P[i].Type==4 && P[j].Type==P[i].Type) /* identify a star-star merger, need to update the effective size -before- updating anything else */
    {
        double m_i=P[i].Mass, m_j=P[j].Mass, dr_i=P[i].StarParticleEffectiveSize*All.cf_atime, dr_j=P[j].StarParticleEffectiveSize*All.cf_atime;
        Vec3<double> dp_star = (P[j].Pos - P[i].Pos) * All.cf_atime; double dr2_ij = dp_star.norm_sq(); // ij position separation (physical units)
        Vec3<double> dv_star = (P[j].Vel - P[i].Vel) / All.cf_atime; double dv2_ij = dv_star.norm_sq(); // ij velocity separation (physical units)
        double phi_prefac=2.01887, phi_tot=-All.G*(0.5*phi_prefac*m_i*m_i/dr_i + 0.5*phi_prefac*m_j*m_j/dr_j + m_i*m_j/sqrt(dr_i*dr_i + dr_j*dr_j + dr2_ij)); // estimate the total gravitational energy of the system here; the '0.5' in phi_prefac accounts for assuming each is virialized, so will sum such that only 1/2 of the potential adds to the total; note phi_prefac is the integral over the kernel functions. its pre-computed here for the cubic spline default choice with this module, but can in general be numerically computed from the kernel functions, though its not so important as long as you are consistent
        double ke_sum = 0.5 * (m_i*m_j/(m_i+m_j)) * dv2_ij; // kinetic energy sum
        double etot_new = DMIN(phi_tot + ke_sum , 0.5 * (-All.G*0.5*phi_prefac*(m_i*m_i/dr_i + m_j*m_j/dr_j))); // updated total energy -- don't let it get too close to zero or positive or this will give a bogus result for the final softening
        double dr_new = -0.5 * All.G*phi_prefac*mtot*mtot / etot_new;  /* solve etot_new = -0.5*All.G*phi_prefac*m_sum*m_sum/dr_new */
        P[j].StarParticleEffectiveSize = dr_new; // particle i will be zero'd out
    }
#endif
    
    // block for merging non-gas particles (much simpler, assume collisionless)
    if((P[i].Type>0)&&(P[j].Type>0))
    {
        Vec3<double> p_old_i = P[i].Vel * P[i].Mass;
        Vec3<double> p_old_j = P[j].Vel * P[j].Mass;
        P[j].Pos = merged_position(i, j); // center-of-mass conserving //
        P[j].Vel = P[j].Vel * wt_j + P[i].Vel * wt_i; // momentum-conserving //
        P[j].GravAccel = P[j].GravAccel * wt_j + P[i].GravAccel * wt_i; // force-conserving //
#ifdef GRAVACCEL_RETAINED_ON_SKIPPED_WALK
        P[j].GravAccel_Retained = P[j].GravAccel_Retained * wt_j + P[i].GravAccel_Retained * wt_i;
#endif
#ifdef PMGRID
        P[j].GravPM = P[j].GravPM * wt_j + P[i].GravPM * wt_i; // force-conserving //
#endif
        P[j].KernelRadius = pow(pow(P[j].KernelRadius,NUMDIMS)+pow(P[i].KernelRadius,NUMDIMS),1.0/NUMDIMS); // volume-conserving to leading order //
#ifdef METALS
        for(k=0;k<NUM_METAL_SPECIES;k++) {P[j].Metallicity[k] = wt_j*P[j].Metallicity[k] + wt_i*P[i].Metallicity[k];} // metal-mass conserving //
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
        /* Force Σ Met[1..27] = 1 bit-exact via H from conservation. */
        {
            double X_H_new = 1.0 - P[j].Metallicity[0] - P[j].Metallicity[MET_OF(ELEM_He)];
            if(X_H_new < 0) X_H_new = 0;
            P[j].Metallicity[MET_OF(ELEM_H)] = (MyFloat)X_H_new;
        }
#endif
#endif
#ifdef GALSF
        if(P[i].Type==4 && P[j].Type==4) // couple extra potentially-important fields to carry for star particles
        {
#ifdef GALSF_SFR_IMF_SAMPLING
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
            P[j].TimeDistribOfStarFormation = wt_j*P[j].TimeDistribOfStarFormation + wt_i*P[i].TimeDistribOfStarFormation; // average formation time //
            if(P[i].IMF_NumMassiveStars + P[j].IMF_NumMassiveStars > 0) {
                P[j].IMF_WeightedMeanStellarFormationTime = (P[j].IMF_NumMassiveStars*P[j].IMF_WeightedMeanStellarFormationTime + P[i].IMF_NumMassiveStars*P[i].IMF_WeightedMeanStellarFormationTime)/(P[j].IMF_NumMassiveStars + P[i].IMF_NumMassiveStars);}
            else {
                P[j].IMF_WeightedMeanStellarFormationTime = wt_j*P[j].IMF_WeightedMeanStellarFormationTime + wt_i*P[i].IMF_WeightedMeanStellarFormationTime;} // weight by number of massive stars if we still have any since these are still active and needed for stellar evolution, otherwise weight by mass
#endif
            P[j].IMF_NumMassiveStars += P[i].IMF_NumMassiveStars; // O-star number conserving //
#endif
            P[j].StellarAge = wt_j*P[j].StellarAge + wt_i*P[i].StellarAge; // average formation time //
        }
#endif
        /* finally zero out the particle mass so it will be deleted */
        P[i].Mass = 0;
        P[j].Mass = mtot;
        /* (no CellP writes here: this branch is explicitly non-gas; CellP[] is sized All.MaxPartGas and indexing it for non-gas slots is OOB) */
        /* momentum shift for passing to tree (so we know how to move it) */
        P[i].dp += P[i].Vel * P[i].Mass - p_old_i;
        P[j].dp += P[j].Vel * P[j].Mass - p_old_j;
        force_raise_motion_bound(j);
#ifdef TREE_REFRESH_INCREMENTAL
        if(!TreeDiscardImminent && force_tree_is_allocated()) {force_mark_moments_dirty(j);} /* j's ancestors gain i's mass (i's are marked when it is eliminated) */
#endif
        return 1;
    } // closes merger of non-gas particles, only gas particles will see the blocks below //


    // now we have to deal with gas particle mergers //
    double mass_before_merger_i,mass_before_merger_j,volume_before_merger_i,volume_before_merger_j; mass_before_merger_i=P[i].Mass; mass_before_merger_j=P[j].Mass; volume_before_merger_i=P[i].Mass/CellP[i].Density; volume_before_merger_j=P[j].Mass/CellP[j].Density; // save some numbers for potential use below
    if(P[i].TimeBin < P[j].TimeBin)
    {
#ifdef WAKEUP
        P[j].wakeup = -1; NeedToWakeupParticles_local = 1; wakeup_list_note(j);
#endif
    }
#ifdef MERGE_INACTIVE_PARENT_COMPLETES_STEP_WITH_OWN_RATES
    if(!TimeBinActive[P[j].TimeBin] && !P[j].MergeOldStepCompleted && P[j].Ti_current == All.Ti_Current && P[j].integertime_step() == GET_INTEGERTIME_FROM_TIMEBIN(P[j].TimeBin))
    { /* j is kicked to its step's midpoint (ahead of now or behind it): from there to now with its own rates and mass, before they become the merged ones; the wake then skips its completion kick. Step bounds unchanged. */
        const integertime mid_j = P[j].Ti_begstep + P[j].integertime_step() / 2;
        const double e_before_kick = P[j].Mass * (CellP[j].InternalEnergy + 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv); (void) e_before_kick;
        KickTreatsParticleAsActive = 1; do_the_kick(j, mid_j, All.Ti_Current, P[j].Ti_current, 1); KickTreatsParticleAsActive = 0;
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        pairflux_wake_kick_correction(j, (double)(All.Ti_Current - mid_j) * unit_integertime_in_physical(j), 1);
#endif
        P[j].MergeOldStepCompleted = 1;
        ESTEP_BOOK(EBK_MERGE_PARENT_KICK, P[j].Mass * (CellP[j].InternalEnergy + 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv) - e_before_kick); /* inside the merge stage */
        ESTEP_BOOK(EBK_MERGE_PARENT_KICK_TO_INT, -(P[j].Mass * (CellP[j].InternalEnergy + 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv) - e_before_kick)); /* and back into the integration residual, where kicks belong */
#ifdef TEST_PAIRFLUX_MERGE_DUMP
        printf("TEST_PAIRFLUX_MERGE_PARENT_KICK step %lld task %d IDj %llu bin %d half %d dt %.6e dE %.6e\n", (long long) All.NumCurrentTiStep, ThisTask, (unsigned long long) P[j].ID, (int) P[j].TimeBin,
               (mid_j > All.Ti_Current) ? 1 : 2, (double)(All.Ti_Current - mid_j) * unit_integertime_in_physical(j), P[j].Mass * (CellP[j].InternalEnergy + 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv) - e_before_kick);
#endif
    }
#endif
#if defined(MAGNETIC) && defined(SGCHEM) && defined(GALSF_RESOLVEDISM_FB)
    CellP[j].DtEnergyMHDNum += CellP[i].DtEnergyMHDNum; /* ledger (STL-428): the merged cell's kicks book both parents' hydro/MHD energy rates */
#endif
#ifdef TEST_PAIRFLUX_MERGE_DUMP
    const double tmd_a = All.cf_atime; const int tmd_bi = P[i].TimeBin, tmd_bj = P[j].TimeBin, tmd_ai = TimeBinActive[P[i].TimeBin], tmd_aj = TimeBinActive[P[j].TimeBin];
    const double tmd_mi = P[i].Mass, tmd_mj = P[j].Mass, tmd_dui = CellP[i].DtInternalEnergy, tmd_duj = CellP[j].DtInternalEnergy;
    double tmd_ri = 0, tmd_rj = 0, tmd_Si = 0, tmd_Sj = 0;
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    tmd_ri = CellP[i].PairFluxMassRef; tmd_rj = CellP[j].PairFluxMassRef; tmd_Si = CellP[i].PairFluxSumEgy; tmd_Sj = CellP[j].PairFluxSumEgy;
#endif
    const double tmd_Eb = P[i].Mass * (CellP[i].InternalEnergy + 0.5 * (P[i].Vel / tmd_a).norm_sq()) + P[j].Mass * (CellP[j].InternalEnergy + 0.5 * (P[j].Vel / tmd_a).norm_sq());
    const double tmd_ui = CellP[i].InternalEnergy, tmd_uj = CellP[j].InternalEnergy;
#endif
    double dm_i=0,dm_j=0,de_i=0,de_j=0,dm_ij,de_ij;
    Vec3<double> dp_i{}, dp_j{}, dp_ij{};
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    dm_i += CellP[i].DtMass;
    dm_j += CellP[j].DtMass;
#endif
    de_i = P[i].Mass * CellP[i].DtInternalEnergy + dm_i*CellP[i].InternalEnergyPred; /* undo the conversion of hydro_final_operations_and_cleanup, which removed DtMass*InternalEnergyPred */
    de_j = P[j].Mass * CellP[j].DtInternalEnergy + dm_j*CellP[j].InternalEnergyPred;
    dp_i = CellP[i].HydroAccel * P[i].Mass + CellP[i].VelPred * (dm_i / All.cf_atime);
    dp_j = CellP[j].HydroAccel * P[j].Mass + CellP[j].VelPred * (dm_j / All.cf_atime);
#ifdef HYDRO_KICK_TOTAL_ENERGY_EXACT
    de_i += dot(dp_i, CellP[i].HydroVelRef) - 0.5 * dm_i * CellP[i].VelPred.norm_sq() * All.cf_a2inv; /* the kick's energy rate is m (du/dt + v_ref.a) */
    de_j += dot(dp_j, CellP[j].HydroVelRef) - 0.5 * dm_j * CellP[j].VelPred.norm_sq() * All.cf_a2inv;
#else
    de_i += dot(dp_i, CellP[i].VelPred) / All.cf_atime - 0.5 * dm_i * CellP[i].VelPred.norm_sq() * All.cf_a2inv;
    de_j += dot(dp_j, CellP[j].VelPred) / All.cf_atime - 0.5 * dm_j * CellP[j].VelPred.norm_sq() * All.cf_a2inv;
#endif
    dp_ij = dp_i + dp_j;
    dm_ij = dm_i+dm_j;
    de_ij = de_i+de_j;

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[j].MassTrue += CellP[i].MassTrue;
    CellP[i].MassTrue = 0;
    CellP[j].DtMass=dm_ij;
    CellP[i].DtMass=0;
    CellP[j].dMass = CellP[i].dMass + CellP[j].dMass;
    CellP[i].dMass = 0;
#endif

    /* make sure to update the conserved variables correctly: mass and momentum are easy, energy is non-trivial */
    double egy_old = 0;
    egy_old += mtot * (wt_j*CellP[j].InternalEnergy + wt_i*CellP[i].InternalEnergy); // internal energy //
    /* for periodic boxes, we need to (arbitrarily) pick one position as our coordinate center. we pick i. then everything defined in
        position differences relative to i. the final position will be appropriately box-wrapped after these operations are completed */
    Vec3<double> dp = P[j].Pos - P[i].Pos;
    nearest_xyz(dp,-1);
#ifdef BOX_SHEARING
    {Vec3<double> dv_frame = {}; NGB_SHEARBOX_BOUNDARY_VELCORR_(P[i].Pos,P[j].Pos,dv_frame,-1); /* j's velocities in i's frame (they differ across the shearing-box x-boundary) */
     P[j].Vel += dv_frame; CellP[j].VelPred += dv_frame;}
#endif
    Vec3<double> pos_new = merged_position(i, j);
    Vec3<double> dr_j = (P[i].Pos + dp - pos_new) * All.cf_atime; // displacement of j relative to new pos (physical)
    Vec3<double> dr_i = (P[i].Pos - pos_new) * All.cf_atime;       // displacement of i relative to new pos (physical)

    egy_old += mtot*wt_j * 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv; // kinetic energy (j) //
    egy_old += mtot*wt_i * 0.5 * P[i].Vel.norm_sq() * All.cf_a2inv; // kinetic energy (i) //
    const double estep_egy_mech = egy_old; (void)estep_egy_mech; /* energy step trace: before the work terms */
    // gravitational energy terms need to be added (including work for moving particles 'together') //
    // Egrav = m*g*h = m * (-grav_acc) * (position relative to zero point) //
    egy_old -= mtot*wt_j * dot(dr_j, P[j].GravAccel) * All.cf_a2inv; // work (j) //
    egy_old -= mtot*wt_i * dot(dr_i, P[i].GravAccel) * All.cf_a2inv; // work (i) //
#ifdef PMGRID
    egy_old -= mtot*wt_j * dot(dr_j, P[j].GravPM) * All.cf_a2inv; // work (j) [PMGRID] //
    egy_old -= mtot*wt_i * dot(dr_i, P[i].GravPM) * All.cf_a2inv; // work (i) [PMGRID] //
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[j].GravWorkTerm = {}; // since we're accounting for the work above and dont want to accidentally double-count //
#endif
#ifdef MERGE_SPLIT_CONSERVE_ENERGY
    /* Same accounting for the PREDICTED state, which carries its own (VelPred, InternalEnergyPred) pair
       and is mass-weighted separately below. The true-state residual does not balance it, since VelPred
       != Vel mid-step, so reusing it leaves the predicted state inconsistent -- and the hydro builds its
       fluxes from the predicted state, so that error propagates. Must be captured here, before the
       assignments below overwrite VelPred/InternalEnergyPred. GravAccel has no predicted variant, so the
       work terms are the same ones. */
    double egy_old_pred = mtot * (wt_j*CellP[j].InternalEnergyPred + wt_i*CellP[i].InternalEnergyPred);
    egy_old_pred += mtot*wt_j * 0.5 * CellP[j].VelPred.norm_sq() * All.cf_a2inv;
    egy_old_pred += mtot*wt_i * 0.5 * CellP[i].VelPred.norm_sq() * All.cf_a2inv;
    egy_old_pred -= mtot*wt_j * dot(dr_j, P[j].GravAccel) * All.cf_a2inv;
    egy_old_pred -= mtot*wt_i * dot(dr_i, P[i].GravAccel) * All.cf_a2inv;
#ifdef PMGRID
    egy_old_pred -= mtot*wt_j * dot(dr_j, P[j].GravPM) * All.cf_a2inv;
    egy_old_pred -= mtot*wt_i * dot(dr_i, P[i].GravPM) * All.cf_a2inv;
#endif
#endif


    CellP[j].InternalEnergy = wt_j*CellP[j].InternalEnergy + wt_i*CellP[i].InternalEnergy;
#if defined(RT_INFRARED) && defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    CellP[j].InternalEnergy_FromIR_Pending = wt_j*CellP[j].InternalEnergy_FromIR_Pending + wt_i*CellP[i].InternalEnergy_FromIR_Pending; /* IR energy not yet given to the cooling solve, mass-weighted like the internal energy */
#endif
    CellP[j].InternalEnergyPred = wt_j*CellP[j].InternalEnergyPred + wt_i*CellP[i].InternalEnergyPred;
    Vec3<double> p_old_i = P[i].Vel * P[i].Mass;
    Vec3<double> p_old_j = P[j].Vel * P[j].Mass;
    P[j].Pos = pos_new; // center-of-mass conserving //
    P[j].Vel = P[j].Vel * wt_j + P[i].Vel * wt_i; // momentum-conserving //
    CellP[j].VelPred = CellP[j].VelPred * wt_j + CellP[i].VelPred * wt_i; // momentum-conserving //
    P[j].GravAccel = P[j].GravAccel * wt_j + P[i].GravAccel * wt_i; // force-conserving //
#ifdef GRAVACCEL_RETAINED_ON_SKIPPED_WALK
    P[j].GravAccel_Retained = P[j].GravAccel_Retained * wt_j + P[i].GravAccel_Retained * wt_i;
#endif
#ifdef PMGRID
    P[j].GravPM = P[j].GravPM * wt_j + P[i].GravPM * wt_i; // force-conserving //
#endif
#ifdef MAGNETIC
    // we evolve the conservative variables VB and Vpsi, these should simply add in particle-merge operations //
    ESTEP_BOOK(EBK_MERGE_MAG_LOST, 0.5 / All.cf_atime * ((CellP[i].B + CellP[j].B).norm_sq() / (volume_before_merger_i + volume_before_merger_j)
        - CellP[i].B.norm_sq() / volume_before_merger_i - CellP[j].B.norm_sq() / volume_before_merger_j)); /* summed flux in the summed volume; not returned as heat */
    { Vec3<double> B_before_split = (CellP[i].B + CellP[j].B) * (1.0 / (volume_before_merger_i + volume_before_merger_j)); /* calculate the real value of B pre-split to know what we need to correctly re-initialize to once the volume partition can be recomputed. here since VB is the conserved variable explicitly integrated, that gets added with the pre-summation volumes (so we take a volume-weighted mean here) */
    CellP[j].BField_prerefinement = B_before_split; CellP[i].BField_prerefinement = B_before_split; } /* record the real value of B pre-split to know what we need to correctly re-initialize to once the volume partition can be recomputed */
    CellP[j].B += CellP[i].B; CellP[j].BPred += CellP[i].BPred; CellP[j].DtB += CellP[i].DtB; /* simply add conserved quantities */
    //CellP[j].DtB = CellP[i].DtB = {}; CellP[j].BPred = CellP[j].B; CellP[i].BPred = CellP[i].B; /* zero the time derivatives and cleaning terms: these will be re-calculated self-consistently from the new mesh configuration */
    CellP[j].divB += CellP[i].divB; // CellP[i].divB = CellP[j].divB = 0; /* this is a conserved quantity (volume-integrated) so can simply be added */
#ifdef DIVBCLEANING_DEDNER
    CellP[j].Phi += CellP[i].Phi; CellP[j].PhiPred += CellP[i].PhiPred; CellP[j].DtPhi += CellP[i].DtPhi; CellP[j].DtB_PhiCorr += CellP[i].DtB_PhiCorr; /* on a merge, can simply add all of these conservative quantities */
    //CellP[i].Phi = CellP[i].PhiPred = CellP[i].DtPhi = CellP[j].Phi = CellP[j].PhiPred = CellP[j].DtPhi = 0; CellP[i].DtB_PhiCorr = CellP[j].DtB_PhiCorr = {}; /* zero the time derivatives and cleaning terms: these will be re-calculated self-consistently from the new mesh configuration */
#endif
#endif

    /* correct our 'guess' for the internal energy with the residual from exact energy conservation */
    double egy_new = mtot * CellP[j].InternalEnergy + mtot * 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv;
    egy_new = (egy_old - egy_new) / mtot; /* this residual needs to be put into the thermal energy */
    const double estep_res_raw = egy_new; (void)estep_res_raw;
    if(egy_new < -0.5*CellP[j].InternalEnergy) egy_new = -0.5 * CellP[j].InternalEnergy;
    ESTEP_BOOK(EBK_MERGE_GRAVWORK, egy_old - estep_egy_mech); /* the merge moves both cells to their centre of mass */
#ifdef MERGE_SPLIT_CONSERVE_ENERGY
    /* The merge sets the velocity momentum-conservingly, so the pair's COM-frame kinetic energy
       (1/2)*mu*|dv|^2 leaves the kinetic budget; returning it here as heat makes the operation
       energy-conserving. Without this the residual is computed and then discarded -- the line had
       been commented out (originally marked '//???') since the earliest revision in this repo, so
       every merge silently destroyed that energy: ~23% of the injected energy in the adiabatic
       wind_singlestar test, where E_kin+E_th = L*t exactly. Auto-enabled with SINK_WIND_SPAWN
       (precompiler_logic.h); MERGE_SPLIT_DISCARD_ENERGY opts back out. */
    double egy_new_pred = mtot * CellP[j].InternalEnergyPred + mtot * 0.5 * CellP[j].VelPred.norm_sq() * All.cf_a2inv;
    egy_new_pred = (egy_old_pred - egy_new_pred) / mtot;
    if(egy_new_pred < -0.5*CellP[j].InternalEnergyPred) egy_new_pred = -0.5 * CellP[j].InternalEnergyPred;
    CellP[j].InternalEnergy += egy_new; CellP[j].InternalEnergyPred += egy_new_pred;
    ESTEP_BOOK(EBK_MERGE_HEAT_NOT_RETURNED, mtot * (egy_new - estep_res_raw)); /* the -u/2 clamp */
#else
    ESTEP_BOOK(EBK_MERGE_HEAT_NOT_RETURNED, -mtot * estep_res_raw); /* residual discarded */
    //CellP[j].InternalEnergy += egy_new; CellP[j].InternalEnergyPred += egy_new;//test during splits
#endif
    if(CellP[j].InternalEnergyPred<0.5*CellP[j].InternalEnergy) CellP[j].InternalEnergyPred=0.5*CellP[j].InternalEnergy;


    // now use the conserved variables to correct the derivatives to primitive variables //
    de_ij -= dm_ij * CellP[j].InternalEnergyPred;
    CellP[j].HydroAccel = (dp_ij - CellP[j].VelPred * (dm_ij / All.cf_atime)) * (1.0 / mtot);
    de_ij -= mtot * dot(CellP[j].VelPred, CellP[j].HydroAccel) / All.cf_atime + 0.5 * dm_ij * CellP[j].VelPred.norm_sq() * All.cf_a2inv;
    CellP[j].DtInternalEnergy = de_ij / mtot; /* de_ij is the merged cell's total energy rate: the kick wants the rate per unit mass, as HydroAccel above */
#ifdef HYDRO_KICK_TOTAL_ENERGY_EXACT
    CellP[j].HydroVelRef = CellP[j].VelPred / All.cf_atime; /* the velocity the merged du/dt was formed with */
#endif
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    { /* merged sums are what the merged rates carry: each cell's sum at its m/m_ref (mom, energy) or B factor (B), merged m_ref = m_tot */
        double fi = (CellP[i].PairFluxMassRef > 0) ? P[i].Mass / CellP[i].PairFluxMassRef : 1, fj = (CellP[j].PairFluxMassRef > 0) ? P[j].Mass / CellP[j].PairFluxMassRef : 1;
        CellP[j].PairFluxSumMom = CellP[j].PairFluxSumMom * fj + CellP[i].PairFluxSumMom * fi; CellP[j].PairFluxSumEgy = CellP[j].PairFluxSumEgy * fj + CellP[i].PairFluxSumEgy * fi;
        CellP[j].PairFluxRecvMom = CellP[j].PairFluxRecvMom * fj + CellP[i].PairFluxRecvMom * fi; CellP[j].PairFluxRecvEgy = CellP[j].PairFluxRecvEgy * fj + CellP[i].PairFluxRecvEgy * fi;
#ifdef MAGNETIC
        double bi = CellP[i].PairFluxBScale, bj = CellP[j].PairFluxBScale;
        CellP[j].PairFluxSumB = CellP[j].PairFluxSumB * bj + CellP[i].PairFluxSumB * bi; CellP[j].PairFluxSumBded = CellP[j].PairFluxSumBded * bj + CellP[i].PairFluxSumBded * bi;
        CellP[j].PairFluxRecvB = CellP[j].PairFluxRecvB * bj + CellP[i].PairFluxRecvB * bi; CellP[j].PairFluxRecvBded = CellP[j].PairFluxRecvBded * bj + CellP[i].PairFluxRecvBded * bi;
        CellP[j].PairFluxBScale = 1;
#endif
    }
    CellP[j].PairFluxMassRef = mtot; /* after the sums above, which read the old references */
#endif
#ifdef TEST_PAIRFLUX_MERGE_DUMP
    {
        double Ea = mtot * (CellP[j].InternalEnergy + 0.5 * (P[j].Vel / tmd_a).norm_sq()), Sm = 0; /* P[j].Mass is set to mtot later */
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        Sm = CellP[j].PairFluxSumEgy;
#endif
        printf("TEST_PAIRFLUX_MERGE_DUMP step %lld task %d IDi %llu IDj %llu bin %d %d active %d %d wake_j %d m %.17g %.17g mref %.17g %.17g u %.17g %.17g SumEgy %.17g %.17g merged %.17g DtU %.17g %.17g mergedDtU %.17g dtstep %.6g %.6g E_before %.17g E_after %.17g dE %.3e\n",
               (long long) All.NumCurrentTiStep, ThisTask, (unsigned long long) P[i].ID, (unsigned long long) P[j].ID, tmd_bi, tmd_bj, tmd_ai, tmd_aj, (int) P[j].wakeup,
               tmd_mi, tmd_mj, tmd_ri, tmd_rj, tmd_ui, tmd_uj, tmd_Si, tmd_Sj, Sm, tmd_dui, tmd_duj, CellP[j].DtInternalEnergy,
               (double) P[i].integertime_step() * All.Timebase_interval, (double) P[j].integertime_step() * All.Timebase_interval, tmd_Eb, Ea, Ea - tmd_Eb);
    }
#endif
    // to be conservative adopt the maximum signal velocity and kernel length //
    CellP[j].MaxSignalVel = sqrt(CellP[j].MaxSignalVel*CellP[j].MaxSignalVel + CellP[i].MaxSignalVel*CellP[i].MaxSignalVel); /* need to be conservative */
    P[j].KernelRadius = pow(pow(P[j].KernelRadius,NUMDIMS)+pow(P[i].KernelRadius,NUMDIMS),1.0/NUMDIMS); /* sum the volume of the two particles */
    CellP[j].ConditionNumber = CellP[j].ConditionNumber + CellP[i].ConditionNumber; /* sum to be conservative */
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
    CellP[j].MaxKineticEnergyNgb = DMAX(CellP[j].MaxKineticEnergyNgb,CellP[i].MaxKineticEnergyNgb); /* for the entropy/energy switch condition */
#endif

    // below, we need to take care of additional physics //
#if defined(RADTRANSFER)
    int k_dir;
    for(k=0;k<N_RT_FREQ_BINS;k++)
    {
        CellP[j].ET[k] = wt_j * CellP[j].ET[k] + wt_i * CellP[i].ET[k];
        CellP[j].Rad_E_gamma[k] = CellP[j].Rad_E_gamma[k] + CellP[i].Rad_E_gamma[k]; /* this is a photon number, so its conserved (we simply add) */
#if defined(RT_EVOLVE_ENERGY)
        CellP[j].Rad_E_gamma_Pred[k] = CellP[j].Rad_E_gamma_Pred[k] + CellP[i].Rad_E_gamma_Pred[k];
        CellP[j].Dt_Rad_E_gamma[k] = CellP[j].Dt_Rad_E_gamma[k] + CellP[i].Dt_Rad_E_gamma[k];
#endif
#if defined(RT_EVOLVE_FLUX)
        for(k_dir=0;k_dir<3;k_dir++)
        {
            CellP[j].Rad_Flux[k][k_dir] = CellP[j].Rad_Flux[k][k_dir] + CellP[i].Rad_Flux[k][k_dir];
            CellP[j].Rad_Flux_Pred[k][k_dir] = CellP[j].Rad_Flux_Pred[k][k_dir] + CellP[i].Rad_Flux_Pred[k][k_dir];
            CellP[j].Dt_Rad_Flux[k][k_dir] = CellP[j].Dt_Rad_Flux[k][k_dir] + CellP[i].Dt_Rad_Flux[k][k_dir];
        }
#endif
#ifdef RT_EVOLVE_INTENSITIES
        for(k_dir=0;k_dir<N_RT_INTENSITY_BINS;k_dir++)
        {
            CellP[j].Rad_Intensity[k][k_dir] = CellP[j].Rad_Intensity[k][k_dir] + CellP[i].Rad_Intensity[k][k_dir];
            CellP[j].Rad_Intensity_Pred[k][k_dir] = CellP[j].Rad_Intensity_Pred[k][k_dir] + CellP[i].Rad_Intensity_Pred[k][k_dir];
            CellP[j].Dt_Rad_Intensity[k][k_dir] = CellP[j].Dt_Rad_Intensity[k][k_dir] + CellP[i].Dt_Rad_Intensity[k][k_dir];
        }
#endif
    }
#endif
#ifdef CHIMES
    double wt_h_i, wt_h_j; // Ratio of hydrogen mass fractions.
#ifdef COOL_METAL_LINES_BY_SPECIES
    wt_h_i = 1.0 - (P[i].Metallicity[0] + P[i].Metallicity[1]);
    wt_h_j = 1.0 - (P[j].Metallicity[0] + P[j].Metallicity[1]);
#else
    wt_h_i = 1.0;
    wt_h_j = 1.0;
#endif
    for (k = 0; k < ChimesGlobalVars.totalNumberOfSpecies; k++) {ChimesGasVars[j].abundances[k] = (ChimesFloat) ((ChimesGasVars[j].abundances[k] * wt_j * wt_h_j) + (ChimesGasVars[i].abundances[k] * wt_i * wt_h_i));}
#endif // CHIMES
#ifdef METALS
#if defined(SGCHEM)
    double X_H_i_premerge = DMAX(particle_hydrogen_massfrac(i), 1e-10), X_H_j_premerge = DMAX(particle_hydrogen_massfrac(j), 1e-10); /* before j's metallicity is overwritten */
#endif
    for(k=0;k<NUM_METAL_SPECIES;k++) {P[j].Metallicity[k] = wt_j*P[j].Metallicity[k] + wt_i*P[i].Metallicity[k];} /* metal-mass conserving */
#ifdef GALSF_RESOLVEDISM_FB
    for(k=0;k<N_METAL_ORIGIN_SLOTS;k++) {CellP[j].MetalMassFrom[k] = wt_j*CellP[j].MetalMassFrom[k] + wt_i*CellP[i].MetalMassFrom[k];} /* metal mass by channel per unit cell mass: mass-weighted like Z */
#endif
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
    for(k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {CellP[j].Dyield_pending[k] += CellP[i].Dyield_pending[k];} /* pending exchange adds */
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    /* Force Σ Met[1..27] = 1 bit-exact via H from conservation. */
    {
        double X_H_new = 1.0 - P[j].Metallicity[0] - P[j].Metallicity[MET_OF(ELEM_He)];
        if(X_H_new < 0) X_H_new = 0;
        P[j].Metallicity[MET_OF(ELEM_H)] = (MyFloat)X_H_new;
    }
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    for(k=0;k<NUM_ISMDUSTCHEM_ELEMENTS;k++) {CellP[j].ISMDustChem_Dust_Metal[k] = wt_j*CellP[j].ISMDustChem_Dust_Metal[k] + wt_i*CellP[i].ISMDustChem_Dust_Metal[k];} /* dust-mass conserving */
    for(k=0;k<NUM_ISMDUSTCHEM_SOURCES;k++) {CellP[j].ISMDustChem_Dust_Source[k] = wt_j*CellP[j].ISMDustChem_Dust_Source[k] + wt_i*CellP[i].ISMDustChem_Dust_Source[k];} /* dust source-mass conserving */
    for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {CellP[j].ISMDustChem_Dust_Species[k] = wt_j*CellP[j].ISMDustChem_Dust_Species[k] + wt_i*CellP[i].ISMDustChem_Dust_Species[k];} /* dust species-mass conserving */
#if defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
    int l;
    double total_bin_num, total_bin_mass;
    for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {
        for(l=0;l<NUM_ISMDUSTCHEM_SIZE_BINS;l++) {
            total_bin_num = CellP[j].ISMDustChem_Dust_NumberInBin[k][l] + CellP[i].ISMDustChem_Dust_NumberInBin[k][l]; /* dust grain bin number conserving */
            total_bin_mass = get_ISMDustChemEvo_bin_mass(j,k,l) + get_ISMDustChemEvo_bin_mass(i,k,l); /* dust grain bin mass conserving */
            update_ISMDustChemEvo_bin_number_and_slope(j,k,l,total_bin_num,total_bin_mass);
        }
    }
#endif
#endif
#if defined(GALSF_RESOLVEDISM_DUST)
#ifdef EXPERIMENTAL_DUST_HU_MODEL
    {double dj = 0, di = 0; for(k=0;k<NUM_RESOLVEDISM_DUST;k++) {dj += wt_j*CellP[j].Dust[k]; di += wt_i*CellP[i].Dust[k];}
     int b; for(b=0;b<NUM_RESOLVEDISM_DUST_BINS;b++) {for(k=0;k<3;k++) {CellP[j].DustVrel[b][k] = (dj+di > 0) ? (dj*CellP[j].DustVrel[b][k] + di*CellP[i].DustVrel[b][k])/(dj+di) : 0;}}} /* dust-mass weighted */
#endif
    for(k=0;k<NUM_RESOLVEDISM_DUST;k++) {CellP[j].Dust[k] = wt_j*CellP[j].Dust[k] + wt_i*CellP[i].Dust[k];} /* dust-mass conserving */
#endif
#if defined(SGCHEM)
    {/* TracAbund is n_X/n_H (abundance ratio).  Convert to mass fractions
        using each cell's pre-merge X_H, mass-weight, then back to ratios using merged X_H. */
     const double *trac_molwt = sgchem_trac_molwt;
     double X_H_i = X_H_i_premerge, X_H_j = X_H_j_premerge;
     double X_H_new = wt_j * X_H_j + wt_i * X_H_i;
     for(k=0;k<TRAC_NUM;k++) {
         double mf_i = CellP[i].TracAbund[k] * trac_molwt[k] * X_H_i;
         double mf_j = CellP[j].TracAbund[k] * trac_molwt[k] * X_H_j;
         double mf_merged = wt_j * mf_j + wt_i * mf_i;
         CellP[j].TracAbund[k] = mf_merged / (trac_molwt[k] * DMAX(X_H_new, 1e-10));
     }
     CellP[j].DustTemp = wt_j*CellP[j].DustTemp + wt_i*CellP[i].DustTemp;
     CellP[j].Temp = wt_j*CellP[j].Temp + wt_i*CellP[i].Temp;
    }
#endif
    /* GALSF_RESOLVEDISM_METALS_INDIVIDUAL: per-element merge happens inside the
     * Metallicity[] block below (NUM_METAL_SPECIES=27 covers all 27 slots).  No
     * separate ElementAbundance[] array exists in this mode. */
#if defined(SGCHEM) && (CHEMISTRYNETWORK == 17)
    P[j].DeuteriumAbundance = wt_j*P[j].DeuteriumAbundance + wt_i*P[i].DeuteriumAbundance; /* D mass conserving */
#endif
#endif
#if defined(SINK_THERMALFEEDBACK)
    CellP[j].Injected_Sink_Energy += CellP[i].Injected_Sink_Energy; /* pending energy (not specific): the survivor keeps both */
#endif
#ifdef COSMIC_RAY_FLUID
#if defined(CRFLUID_INJECTION_AT_SHOCKS)
    CellP[j].DtCREgyNewInjectionFromShocks += CellP[i].DtCREgyNewInjectionFromShocks;
#endif
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
    CellP[j].Sink_CR_Energy_Available_For_Injection += CellP[i].Sink_CR_Energy_Available_For_Injection;
#endif
    int k_CRegy; for(k_CRegy=0;k_CRegy<N_CR_PARTICLE_BINS;k_CRegy++)
    {
        CellP[j].CosmicRayEnergy[k_CRegy] += CellP[i].CosmicRayEnergy[k_CRegy];
        CellP[j].CosmicRayEnergyPred[k_CRegy] += CellP[i].CosmicRayEnergyPred[k_CRegy];
        CellP[j].DtCosmicRayEnergy[k_CRegy] += CellP[i].DtCosmicRayEnergy[k_CRegy];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        CellP[j].CosmicRay_Number_in_Bin[k_CRegy] += CellP[i].CosmicRay_Number_in_Bin[k_CRegy];
        CellP[j].DtCosmicRay_Number_in_Bin[k_CRegy] += CellP[i].DtCosmicRay_Number_in_Bin[k_CRegy];
#endif
        CellP[j].CosmicRayFlux[k_CRegy] += CellP[i].CosmicRayFlux[k_CRegy];
        CellP[j].CosmicRayFluxPred[k_CRegy] += CellP[i].CosmicRayFluxPred[k_CRegy];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        int kAlfDir; for(kAlfDir=0; kAlfDir<2; kAlfDir++) {
            CellP[j].CosmicRayAlfvenEnergy[k_CRegy][kAlfDir] += CellP[i].CosmicRayAlfvenEnergy[k_CRegy][kAlfDir];
            CellP[j].CosmicRayAlfvenEnergyPred[k_CRegy][kAlfDir] += CellP[i].CosmicRayAlfvenEnergyPred[k_CRegy][kAlfDir];
            CellP[j].DtCosmicRayAlfvenEnergy[k_CRegy][kAlfDir] += CellP[i].DtCosmicRayAlfvenEnergy[k_CRegy][kAlfDir];
        }
#endif
    }
#endif

#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    P[i].Time_Of_Last_MergeSplit = All.Time; P[j].Time_Of_Last_MergeSplit = All.Time;
#endif
    
    /* finally zero out the particle mass so it will be deleted */
    P[i].Mass = 0; CellP[i].Mass = P[i].Mass;
    P[j].Mass = mtot; CellP[j].Mass = P[j].Mass;
    /* momentum shift for passing to tree (so we know how to move it) */
    P[i].dp += P[i].Vel * P[i].Mass - p_old_i;
    P[j].dp += P[j].Vel * P[j].Mass - p_old_j;
    force_raise_motion_bound(j);
#ifdef TREE_REFRESH_INCREMENTAL
    if(!TreeDiscardImminent && force_tree_is_allocated()) {force_mark_moments_dirty(j);} /* j's ancestors gain i's mass (i's are marked when it is eliminated) */
#endif
    /* call the pressure routine to re-calculate pressure (and sound speeds) as needed */
    set_eos_pressure(j, P, CellP);
#if defined(MHD_CONSERVE_B_ON_REFINEMENT)
    /* flag cells as having just undergone refinement/derefinement for other subroutines to be aware */
    CellP[j].recent_refinement_flag = CellP[i].recent_refinement_flag = 1;
#endif
    return 1;
}


/*!
  This routine swaps the location of two pointers/indices (either to a node or to a particle) in the treewalk needed for neighbor searches and gravity.
  This should be run if you are messing around with the indices of things but don't intend to do a whole treebuild after. - MYG
  CAVEAT: both slots must currently be IN the tree. If one is not (e.g. a freshly split daughter that
  was never spliced in), the swap silently orphans the real particle: it becomes unreachable from the
  walk and its Father[] is garbage. Cost is O(all tree nodes) per call -- the price of not rebuilding.
 */

/* Thread pointers into slot x (Nextnode, nextnode or sibling) all lie in the subtree of Father[x]: x's thread
   predecessor is Father[x] itself or something inside it, and every node whose sibling skips to x ends just before
   x inside that subtree. So the edits a whole-tree walk makes can be made by walking only the subtrees of Father[i]
   and Father[j] (once, if one contains the other). Returns 0, touching nothing, if those subtrees do not hold a
   pointer to each slot (a slot outside the tree, or a stale Father): the caller then walks the whole tree. */
static int treewalk_retarget_local(int i, int j, int remove_mode)
{
    int fi = Father[i], fj = (remove_mode ? fi : Father[j]);
    if(fi < All.MaxPart || fj < All.MaxPart || fi >= All.MaxPart + MaxNodes || fj >= All.MaxPart + MaxNodes) {return 0;}
    int roots[2] = {fi, fj}, nroots = 2, a;
    for(a = fi; a >= 0; a = Nodes[a].u.d.father) {if(a == fj) {nroots = 1; roots[0] = fj; break;}}
    if(nroots == 2) {for(a = fj; a >= 0; a = Nodes[a].u.d.father) {if(a == fi) {nroots = 1; roots[0] = fi; break;}}}
    int found_i = 0, found_j = 0, pass, r, no, next;
    for(pass = 0; pass < 2; pass++) /* pass 0 counts, pass 1 edits exactly as the whole-tree walk would */
    {
        for(r = 0; r < nroots; r++)
        {
            int end = Nodes[roots[r]].u.d.sibling;
            no = roots[r];
            while(no >= 0 && no != end)
            {
                if(no < All.MaxPart)
                {
                    next = Nextnode[no];
                    if(remove_mode) {if(next == i) {found_i++; if(pass) {Nextnode[no] = Nextnode[i];}}}
                    else if(no != i && no != j)
                    {
                        if(next == i) {found_i++; if(pass) {Nextnode[no] = j;}}
                        else if(next == j) {found_j++; if(pass) {Nextnode[no] = i;}}
                    }
                    no = next;
                }
                else if(no < All.MaxPart + MaxNodes)
                {
                    next = Nodes[no].u.d.nextnode;
                    if(remove_mode)
                    {
                        if(next == i) {found_i++; if(pass) {Nodes[no].u.d.nextnode = Nextnode[i];}}
                        if(Nodes[no].u.d.sibling == i) {found_i++; if(pass) {Nodes[no].u.d.sibling = Nextnode[i];}}
                    }
                    else
                    {
                        if(next == i) {found_i++; if(pass) {Nodes[no].u.d.nextnode = j;}}
                        else if(next == j) {found_j++; if(pass) {Nodes[no].u.d.nextnode = i;}}
                        if(Nodes[no].u.d.sibling == i) {found_i++; if(pass) {Nodes[no].u.d.sibling = j;}}
                        else if(Nodes[no].u.d.sibling == j) {found_j++; if(pass) {Nodes[no].u.d.sibling = i;}}
                    }
                    no = next;
                }
                else {return 0;} /* a pseudo-particle: not a local subtree after all */
            }
        }
        if(pass == 0 && (found_i == 0 || (!remove_mode && found_j == 0))) {return 0;}
    }
    for(r = 0; r < nroots; r++) {tree_edit_note_local(roots[r]);} /* the edits stayed inside these subtrees */
    return 1;
}

void swap_treewalk_pointers(int i, int j){
    // walk the tree and any time we see a nextnode or sibling set to i, swap it to j and vice versa
    double _t0 = my_second(); TreeMaintCount_SwapPointers++;
    int no, next;
    no = All.MaxPart;

    if(treewalk_retarget_local(i, j, 0)) {no = -1;} /* done within the two parents' subtrees */
    else {tree_edit_note_global();}
    tree_edit_note_slot(i); tree_edit_note_slot(j);
    while(no >= 0){ // walk the whole tree, starting from the root node (=All.MaxPart)
        if(no < All.MaxPart) { // we got a particle
            next=Nextnode[no];
            if(no != i && no != j){ // don't mess with Nextnodes if looking at i or j - handle that separately
                if(next == i) {Nextnode[no] = j;}
                else if(next == j) {Nextnode[no] = i;}
            }
            no = next;
        } else if(no < All.MaxPart+MaxNodes)  { // we have a node
            next = Nodes[no].u.d.nextnode;
            if(next == i) {Nodes[no].u.d.nextnode = j;}
            else if(next == j) {Nodes[no].u.d.nextnode = i;}
            if(Nodes[no].u.d.sibling == i) {Nodes[no].u.d.sibling = j;}
            else if(Nodes[no].u.d.sibling == j) {Nodes[no].u.d.sibling = i;}
            no = next;
        } else { // pseudoparticle
            next = Nextnode[no - MaxNodes];
            if(next==i) {Nextnode[no-MaxNodes] = j;}
            else if(next == j) {Nextnode[no-MaxNodes] = i;}
            no = next;
        }
    }

    if(Nextnode[i] == j){ // handle case if i->j
        Nextnode[i] = Nextnode[j];
        Nextnode[j] = i;
    } else if (Nextnode[j] == i) { // if j->i
        Nextnode[j] = Nextnode[i];
        Nextnode[i] = j;
    } else { // neither i->j nor j->i
        no = Nextnode[i];
        Nextnode[i] = Nextnode[j];
        Nextnode[j] = no;
    }
    no = Father[i];
    Father[i] = Father[j];
    Father[j] = no;
    TreeMaintTime_SwapPointers += my_second() - _t0;
}


/*!
  This routine deletes a particle from the linked list for the treewalk, preserving the LIST's integrity
  (Nextnode/sibling threading only). It does NOT touch Father[] of anything, and it does NOT remove the
  particle's contribution from any ancestor node moment (mass, N_part, hmax, ...) -- those stay stale
  until the next rebuild or moments refresh. Callers rely on the removed slot always being NumPart-1
  immediately before NumPart--, so its stale Father/Nextnode fall out of every i<NumPart loop and are
  overwritten on slot reuse. - MYG
*/
void remove_particle_from_treewalk(int i){
    int no, next;
    no = All.MaxPart;
    if(treewalk_retarget_local(i, i, 1)) {return;} /* done within the parent's subtree */
    tree_edit_note_global();
    while(no >= 0){ // walk the tree to find anything that might point to i and redirect it to i's nextnode
        if(no < All.MaxPart){
            next = Nextnode[no];
            if(Nextnode[no] == i) {Nextnode[no] = Nextnode[i];}
        } else if (no < All.MaxPart+MaxNodes){
            next = Nodes[no].u.d.nextnode;
            if(next == i) {Nodes[no].u.d.nextnode = Nextnode[i];}
            if(Nodes[no].u.d.sibling == i) {Nodes[no].u.d.sibling = Nextnode[i];}
        } else {
            next = Nextnode[no - MaxNodes];
            if(next == i) {Nextnode[no - MaxNodes] = Nextnode[i];}
        }
        no = next;
    }
}

/*! This is an important routine used throughout -- any time particle masses are variable OR particles can
    be created/destroyed: it goes through the particle list, makes sure they are in the appropriate order (gas
    must all come before collisionless particles, though the collisionless particles can be blocked into any order
    we like), swaps particles as needed to restore the correct ordering, eliminates particles from the main list
    if they have zero or negative mass (i.e. this does the actual 'deletion' operation), and then reconstructs the
    list of particles in each timestep (if particles had to be re-ordered) so that the code will not crash looking for
    the 'wrong' particles (or non-existent particles). In general, if you do any operations that involve particle
    creation, this needs to be called before anything is 'done' with those particles. If you do anything involving particle
    'deletion', the standard procedure should be to set the deleted particle mass to zero, and then let this routine
    (when it is called in standard sequence) do its job and 'clean up' the particle
 */
#ifdef REARRANGE_INCREMENTAL_TIMEBINS
/* Timebin-list edits for a rearrange that moves only a few slots, in place of rebuilding every list from
   all NumPart particles. Each keeps a particle's position in its list and only renames its slot, so the
   lists stay what they were; the full rebuild instead leaves every list in ascending slot order. */
static void timebin_unlink(int i, int bin)
{
    int prev = PrevInTimeBin[i], next = NextInTimeBin[i];
    if(prev >= 0) {NextInTimeBin[prev] = next;} else {FirstInTimeBin[bin] = next;}
    if(next >= 0) {PrevInTimeBin[next] = prev;} else {LastInTimeBin[bin] = prev;}
}
/* the particle linked at slot 'from' moves to the unlinked slot 'to' */
static void timebin_relabel(int from, int to, int bin)
{
    int prev = PrevInTimeBin[from], next = NextInTimeBin[from];
    PrevInTimeBin[to] = prev; NextInTimeBin[to] = next;
    if(prev >= 0) {NextInTimeBin[prev] = to;} else {FirstInTimeBin[bin] = to;}
    if(next >= 0) {PrevInTimeBin[next] = to;} else {LastInTimeBin[bin] = to;}
}
/* exchange two linked slots; 'spare' is any slot outside the lists */
static void timebin_swap(int i, int j, int spare)
{
    int bi = P[i].TimeBin, bj = P[j].TimeBin;
    timebin_relabel(i, spare, bi); timebin_relabel(j, i, bj); timebin_relabel(spare, j, bi);
}
/* what reconstruct_timebins derives besides the lists, for a call that only moved or removed slots: the
   counts were kept by the caller, the sink sums are re-derived from the non-gas block (in the same order,
   so they are bitwise what the full pass gives), then the active list and its global count */
static void timebin_finish_incremental(void)
{
#ifdef SINK_PARTICLES
    for(int bin = 0; bin < TIMEBINS; bin++) {TimeBin_Sink_mass[bin] = 0; TimeBin_Sink_dynamicalmass[bin] = 0; TimeBin_Sink_Mdot[bin] = 0; TimeBin_Sink_Medd[bin] = 0;}
    for(int i = N_gas; i < NumPart; i++)
        if(P[i].Type == 5)
        {
            int bin = P[i].TimeBin;
            TimeBin_Sink_mass[bin] += P[i].Sink_Mass; TimeBin_Sink_dynamicalmass[bin] += P[i].Mass;
            TimeBin_Sink_Mdot[bin] += P[i].Sink_Mdot; TimeBin_Sink_Medd[bin] += P[i].Sink_Mdot / P[i].Sink_Mass;
        }
#endif
    make_list_of_active_particles();
    NumForceUpdate = (int) ActiveParticleList.size();
    long long glob_sum; sumup_large_ints(1, &NumForceUpdate, &glob_sum);
    GlobNumForceUpdate = glob_sum;
}
#endif

void rearrange_particle_sequence(int tree_rebuilt_before_next_walk)
{
    /* Under MAINTAIN_TREE_IN_REARRANGE every slot move repairs the standing tree's walk links, and
       finding the links into one slot walks the whole tree, so a call that moves many particles costs
       that many full-tree walks. A caller that frees or rebuilds the tree before anything walks it
       again would discard those repairs unread; such calls only condemn the tree, as without the flag. */
#ifdef MAINTAIN_TREE_IN_REARRANGE
    const int repair_walk_links = !tree_rebuilt_before_next_walk;
#else
    const int repair_walk_links = 0; (void) tree_rebuilt_before_next_walk;
#endif
    TreeOpsCount[TREEOPS_REARRANGE]++;
    double _t0_rearr = my_second();
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    pairflux_note_rearrange(); /* pair-flux records hold particle indices */
#endif
#ifdef REARRANGE_INCREMENTAL_TIMEBINS
    /* mid-step calls (sink cleanup, per-step merge/split) move a handful of slots; decomposition-path calls are
       followed by a full rebuild of the lists anyway */
    const int incr_bins = !tree_rebuilt_before_next_walk;
#else
    const int incr_bins = 0;
#endif
    int i, j, flag = 0, flag_sum, j_next;
    int count_elim, count_gaselim, count_sink_elim, tot_elim, tot_gaselim, tot_sink_elim;
    struct particle_data psave;
    struct gas_cell_data gascellsave;
#ifdef CHIMES
    struct gasVariables gasVarsSave;
#endif

    int do_loop_check = 0;
    /* the gas block was ordered at the last rearrange, so with spawned/split cells as the only change its non-gas
       slots are exactly the ones the new cells push into it, [N_gas, N_gas+Gas_split): scan only those */
    int gas_scan_lo = 0;
    if(Gas_split > 0) {gas_scan_lo = N_gas;}
#ifdef GALSF
    if(Stars_converted) {gas_scan_lo = 0;} /* conversions can sit anywhere in the block */
#endif
    if(Gas_split>0)
    {
        N_gas += Gas_split;
        NumPart += Gas_split;
        Gas_split = 0;
        do_loop_check = 1;
    }
#ifdef GALSF
    if(Stars_converted)
    {
        N_gas -= Stars_converted;
        Stars_converted = 0;
        do_loop_check = 1;
    }
#endif
    if(NumPart <= N_gas) {do_loop_check=0;}
    if(N_gas <= 0) {do_loop_check=0;}

    /* if more gas than stars, need to be sure the block ordering is correct (gas first, then stars) */
    if(do_loop_check)
    {
        j_next = N_gas;
        for(i = gas_scan_lo; i < N_gas; i++) /* loop over the gas block */
            if(P[i].Type != 0) /* and look for a particle converted to non-gas */
            {
                /* ok found a non-gas particle: */
                for(j = j_next; j < NumPart; j++) /* loop from N_gas to Numpart, to find first labeled as gas */
                    if(P[j].Type == 0) break; /* break on that to record the j of interest */
                if(j >= NumPart) endrun(181170); /* if that j is too large, exit with error */
                
                if(j < NumPart-1) {j_next = j + 1;} else {j_next = NumPart - 1;}
#ifdef REARRANGE_INCREMENTAL_TIMEBINS
                if(incr_bins) {timebin_swap(i, j, NumPart);} /* slot NumPart is past every list */
#endif
                psave = P[i]; /* otherwise, save the old pointer */
                P[i] = P[j]; /* now set the pointer equal to this new P[j] */
                P[j] = psave; /* now set the P[j] equal to the old, saved pointer */
                /* so we've swapped the two P[i] and P[j] */
                gascellsave = CellP[i];
                CellP[i] = CellP[j];
                CellP[j] = gascellsave;  /* have the gas particle take its gas/fluid cell pointer with it */
                if(repair_walk_links) {swap_treewalk_pointers(i,j);}
#ifdef CHIMES /* swap chimes-specific 'gasvars' structure which is separate from the default code gas cell structure */
                gasVarsSave = ChimesGasVars[i]; ChimesGasVars[i] = ChimesGasVars[j]; ChimesGasVars[j] = gasVarsSave;
                /* Old particle (now at position j) is no longer a gas particle, so delete its abundance array. */
                free_gas_abundances_memory(&(ChimesGasVars[j]), &ChimesGlobalVars);
                ChimesGasVars[j].abundances = NULL; ChimesGasVars[j].isotropic_photon_density = NULL; ChimesGasVars[j].G0_parameter = NULL; ChimesGasVars[j].H2_dissocJ = NULL;
#endif /* CHIMES */

                /* ok we've now swapped the ordering so the gas particle is still inside the block */
                flag = 1;
            }
    }

    count_elim = 0;
    count_gaselim = 0;
    count_sink_elim = 0;
    /* loop over entire block looking for things with zero mass, which need to be eliminated */
    for(i = 0; i < NumPart; i++)
        if(P[i].Mass <= 0 || !isfinite(P[i].Mass))
        {
            P[i].Mass = 0; if(P[i].Type==0) {CellP[i].Mass = P[i].Mass;} /* CellP only exists for gas */
#ifdef TREE_REFRESH_INCREMENTAL
            if(repair_walk_links) {force_mark_moments_dirty(i);} /* its ancestors lose its mass at the next refresh */
#endif
            TimeBinCount[P[i].TimeBin]--;
            if(TimeBinActive[P[i].TimeBin]) {NumForceUpdate--;}
#ifdef REARRANGE_INCREMENTAL_TIMEBINS
            if(incr_bins)
            {
                timebin_unlink(i, P[i].TimeBin);
#ifdef GALSF
                if(P[i].Type == 0) {TimeBinSfr[P[i].TimeBin] -= CellP[i].Sfr;}
#endif
                if(P[i].Type == 0)
                {
                    if(N_gas - 1 != i) {timebin_relabel(N_gas - 1, i, P[N_gas - 1].TimeBin);}
                    if(NumPart - 1 != N_gas - 1) {timebin_relabel(NumPart - 1, N_gas - 1, P[NumPart - 1].TimeBin);}
                }
                else if(NumPart - 1 != i) {timebin_relabel(NumPart - 1, i, P[NumPart - 1].TimeBin);}
            }
#endif

            if(P[i].Type == 0)
            {
                TimeBinCountGas[P[i].TimeBin]--;

                P[i] = P[N_gas - 1];
                CellP[i] = CellP[N_gas - 1];
                if(repair_walk_links) {swap_treewalk_pointers(i, N_gas-1);}
                /* swap with properties of last gas particle (i-- below will force a check of this so its ok) */
#ifdef CHIMES
                free_gas_abundances_memory(&(ChimesGasVars[i]), &ChimesGlobalVars);
                ChimesGasVars[i] = ChimesGasVars[N_gas - 1];
                ChimesGasVars[N_gas - 1].abundances = NULL; ChimesGasVars[N_gas - 1].isotropic_photon_density = NULL; ChimesGasVars[N_gas - 1].G0_parameter = NULL; ChimesGasVars[N_gas - 1].H2_dissocJ = NULL;
#endif

                P[N_gas - 1] = P[NumPart - 1]; /* redirect the final gas pointer to go to the final particle (BH) */
                if(repair_walk_links) {swap_treewalk_pointers(N_gas - 1, NumPart-1); remove_particle_from_treewalk(NumPart - 1);}
                N_gas--; /* shorten the total N_gas count */
                count_gaselim++; /* record that a BH was eliminated */
            }
            else
            {
                if(P[i].Type == 5) {count_sink_elim++;} /* record elimination if BH */
                P[i] = P[NumPart - 1]; /* re-directs pointer for this particle to pointer at final particle -- so we
                                        swap the two; note that ordering -does not- matter among the non-fluid/gas cells
                                        so its fine if this mixes up the list ordering of different particle types */
                if(repair_walk_links) {swap_treewalk_pointers(i, NumPart - 1); remove_particle_from_treewalk(NumPart - 1);}
            }

            NumPart--;
            i--;
            count_elim++;
        }

    MPI_Allreduce(&count_elim, &tot_elim, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&count_gaselim, &tot_gaselim, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&count_sink_elim, &tot_sink_elim, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    if(count_elim) {flag = 1;}
    if(flag) {wakeup_list_invalidate();} /* slots moved */

    if(ThisTask == 0) {if(tot_elim > 0) {printf("Rearrange: Eliminated %d/%d gas/star particles and merged away %d sink particles.\n", tot_gaselim, tot_elim - tot_gaselim - tot_sink_elim, tot_sink_elim);}}

    All.TotNumPart -= tot_elim;
    All.TotN_gas -= tot_gaselim;
#ifdef SINK_PARTICLES
    All.TotSinks -= tot_sink_elim;
#endif

    MPI_Allreduce(&flag, &flag_sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#ifdef REARRANGE_INCREMENTAL_TIMEBINS
    if(flag_sum) {if(incr_bins) {timebin_finish_incremental();} else {reconstruct_timebins();}}
#else
    if(flag_sum) {reconstruct_timebins();}
#endif
#ifdef KETJU_REGULARIZATION
    if(flag_sum) {ketju_mark_regions_stale();} /* slots moved; flag_sum (not the rank-local flag) keeps the mark rank-uniform, which ketju_find_regions' collective rebuild requires */
#endif
    if(!repair_walk_links)
    {
        /* Slots moved and nothing above repaired the tree's walk links: the standing tree no longer
           describes the particle list. Condemn it deterministically -- flag_sum is the SUM every rank
           just reduced, so all ranks agree, and no walk may run before the rebuild. Covers every
           elimination path (swallow victims, outflow BCs, excision, mergers) and every reorder in one
           place; the old code was safe only when a rebuild happened to follow. (cf. gizmo-cpp a06e0073) */
        if(flag_sum) {TreeReconstructFlag = 1;}
    }
#ifdef MAINTAIN_TREE_IN_REARRANGE
    else
    {
        /* Topology was maintained per-swap above, but an eliminated particle's mass and type-conditioned
           contributions are still in every ancestor moment. Re-derive them before the next force
           evaluation -- tot_elim is Allreduce'd above, so this is rank-uniform. Safety net: this fires
           even if the site that zeroed the mass forgot to raise the moments flag itself. */
#ifdef TREE_REFRESH_INCREMENTAL
        if(tot_elim > 0) {TreeMomentsDirtyFlag = 1;} /* the eliminated particles' ancestors were marked above */
#else
        if(tot_elim > 0) {TreeMomentsStaleFlag = 1;}
#endif
        if(flag) {TreeWalkValidatePending = 1;} /* rank-local note: this rank's threading was edited; the next tree consumer validates it (tier-0) */
        if(flag || count_elim) {TreeAuditMomentsPending = 1;} /* the next refresh audits moments un-strided: post-mutation is exactly when a wrong Father shows as a moment mismatch */
#ifdef TREE_INTEGRITY_AUDITS
        /* not when the tree is about to be freed (decomposition prelude): splits there deliberately
           leave daughters uninserted, which the audit would misread as orphans (and the audit work
           would be spent on a structure nothing will walk) */
        if(flag && !TreeDiscardImminent) {force_tree_full_audit(0, "rearrange");}
#endif
    }
#endif
    TreeMaintTime_Rearrange += my_second() - _t0_rearr;
}



#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
/* check if a star-star particle pair is eligible to be merged within this model context, when representing essentially degenerate kinematic information (sub-softening) */
double evaluate_starstar_merger_for_starcluster_particle_pair(int i, int j)
{
    if(evaluate_starstar_merger_for_starcluster_eligibility(j)) // already evaluated i, make sure j is also eligible
    {
        double eta_position = 1., eta_velocity2 = 2.; // variables for below, defined for convenience here
        
        // consider separation and relative velocities
        int k; Vec3<double> dp = P[j].Pos - P[i].Pos; // calculate separation
        nearest_xyz(dp,-1); // correct for box appropriately
        double r2 = dp.norm_sq(); // squared position difference
        
        double eps_i = ForceSoftening_KernelRadius(i), eps_j = ForceSoftening_KernelRadius(j), eps_ij = DMAX(eps_i,eps_j);
        double threshold_separation = eta_position * eps_ij; // threshold separation to consider
        if(r2 > threshold_separation*threshold_separation) {return -1;} // only allow if sufficiently close
        
        Vec3<double> dv = P[j].Vel - P[i].Vel; // calculate velocity difference
        NGB_SHEARBOX_BOUNDARY_VELCORR_(P[i].Pos,P[j].Pos,dv,-1); // correct for box appropriately
        double v2 = dv.norm_sq(); // squared velocity difference
        v2 *= All.cf_a2inv; // physical
        
        double threshold_velocity2 = eta_velocity2 * All.G*(P[i].Mass+P[j].Mass)/(All.cf_atime*sqrt(r2)); // threshold 'escape' velocity to consider
        if(v2 > threshold_velocity2) {return -1;} // only allow if relative velocity is sufficiently low (bound)
        
        return r2; // we'll use this as our threshold criterion (considering the closest pair which meets all our criteria)
    }
    return -1; // default to no merger allowed
}

/* check if a star is -potentially- eligible to enter this subroutine for looking for a merger pair companion, which can only occur if it is sufficiently old and in a very dense region, otherwise it will not be allowed */
int evaluate_starstar_merger_for_starcluster_eligibility(int i)
{
    if(All.Time <= All.TimeBegin) {return 0;} // don't allow on first timestep
    if(P[i].Type != 4) {return 0;} // only stars
    if(P[i].Mass*UNIT_MASS_IN_SOLAR > 1.e6) {return 0;} // stop merging beyond a certain point, only want to downgrade the resolution so much
    double dt_gyr = evaluate_stellar_age_Gyr(i), dt_threshold_gyr = 0.05;
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
    dt_gyr -= P[i].TimeDistribOfStarFormation*UNIT_TIME_IN_GYR; // want to be sure we're this far past the last possible star that formed
#endif
    if(dt_gyr < dt_threshold_gyr) {return 0;} // sufficiently old (don't want to do this for extremely young stars as messes up feedback and early dynamics)
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION // need to figure out if the new version of this makes sense
    double r_NGB = 1.25 * pow((All.DesNumNgb*All.G*P[i].Mass)/P[i].tidal_tensor_mag_prev , 1./3.); // kernel size enclosing some target neighbor number in a constant-density medium
    if(r_NGB > 0.5*ForceSoftening_KernelRadius(i)) {return 0;} // sufficiently dense region (need to have effective nearest-neighbor spacing approaching the minimum softening, with some arbitrary threshold we set)
#elif defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)
    double h_i=ForceSoftening_KernelRadius(i), tidal_mag=0., fac_self=-P[i].Mass*kernel_gravity(0.,1.,1.,1)/(h_i*h_i*h_i); // get what's needed for tidal tensor computation
    tidal_mag -= P[i].tidal_tensorps.trace(); // want the (negative) trace, actually, and in general this -shouldn't- include the self-contribution
    if(tidal_mag > 0) {
        double ngb_dist = 1.25 * pow( (All.DesNumNgb * All.G * P[i].Mass / tidal_mag) , 1./3. ); // distance to the N'th nearest-neighbor
        if(ngb_dist > h_i) {return 0;} // sufficiently dense region (need to have effective nearest-neighbor spacing approaching the minimum softening, with some arbitrary threshold we set)
    }
#else
    if(get_particle_timestep_in_physical(i)*UNIT_TIME_IN_GYR*1000. > 0.01) {return 0;} // if the particle is taking a very long timestep, it's probably in a very low-density region, so don't allow it to merge (this is a crude proxy for the local density, but it's very fast to check and works well in practice) 
#endif
    return 1; // allow this particle to -consider- the possibility of a merger
}
#endif



#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
/* subroutine to check if too little time has passed since the last merge-split, in which case we won't allow it again */
int check_if_sufficient_mergesplit_time_has_passed(int i)
{
    double N_timesteps_fac = 300.; // require > N timesteps before next merge/split, default was 100, but can be more aggressive - something between 10-100 works well in practice [definitely shorter than 10 can cause problems]
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 2) || defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT)
    N_timesteps_fac = 30.;
#endif
    if(P[i].Time_Of_Last_MergeSplit <= All.TimeBegin) /* spread initial timing out over a broader range so it doesn't all happen at once after the startup: one fixed delay per element, drawn from its identity alone so it is the same at every check */
    {
        static constexpr uint64_t STARTUP_DELAY_RNG_SALT = gizmo_loop_rng_salt("initial_merge_split_delay");
        N_timesteps_fac *= 10. * gizmo_gpu_rand_double(gizmo_rng_particle_identity_key(P[i]), gizmo_rng_event_counter(STARTUP_DELAY_RNG_SALT, 0, 0));
    }
    double dtime_code = All.Time - P[i].Time_Of_Last_MergeSplit; // time [in code units] since last merge/split
    double dt_incodescale = (get_particle_timestep_in_physical(i) * All.cf_hubble_a) * All.cf_atime; // timestep converted appropriately to code units [physical if non-comoving, else scale factor]
    if(dtime_code < N_timesteps_fac*dt_incodescale) {return 0;} // not enough time passed, prohibit
#if !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(All.ComovingIntegrationOn) {if(dtime_code < 1.e-8) {return 0;}} // also enforce an absolute time limit (don't use for nuclear zooms since absolute timesteps can become arbitrarily short
#endif
    return 1; // otherwise, if no check so far to reject, allow this merge/split
}
#endif
