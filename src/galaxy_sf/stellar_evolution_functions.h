/* stellar_evolution_functions.h — Canonical implementations of the stellar
 * age / luminosity / metallicity helper cores shared by host and device.
 * The host externals in stellar_evolution.cc and sfr_eff.cc are one-line
 * wrappers around these cores (passing the global P/CellP arrays), so each
 * formula exists once; device callers pass explicit particle-array pointers.
 *
 * Body visibility: a device translation unit that will evaluate the source
 * payload on-device defines GRAVTREE_SOURCE_DEVICE_TU before its includes and,
 * when GRAVTREE_SOURCE_LAZY_SUPPORTED holds (every gravity-tree source-payload
 * helper enabled in this build is device-callable), sees the bodies as device
 * inlines; translation units that own the host wrapper externals define
 * GRAVTREE_SOURCE_HOST_OWNER_TU before their includes and always see the bodies
 * (host-inline), whatever the compiler. TUs that define neither marker never
 * parse the bodies as device code.
 *
 * Under a protostellar-evolution model, StarLuminosity_Solar is cadence-owned
 * by the stellar-evolution update; these cores READ it and never write particle
 * state, so they are side-effect-free on the device lazy path.
 *
 * Caller must include allvars.h and proto.h first (proto.h has no include
 * guard, standard convention).
 */
#ifndef STELLAR_EVOLUTION_FUNCTIONS_H
#define STELLAR_EVOLUTION_FUNCTIONS_H

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#include "../gravity/cosmology_functions.h"

#ifdef GALSF

#if defined(GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF) && \
    (defined(GRAVTREE_SOURCE_HOST_OWNER_TU) || defined(GIZMO_DISTRIBUTED_IMF_DEVICE_TU))
#include "../declarations/gpu_rng.h"

/* The draw is keyed at the current sync time even when its active slots come
 * from the previous kick. The interval starts at the actual birth time. */
static constexpr uint64_t NEW_MASSIVE_STARS_RNG_SALT = gizmo_loop_rng_salt("massive_star_count_during_evolution");

KOKKOS_INLINE_FUNCTION void update_distributed_imf_particle_core(int i, struct particle_data *pp)
{
    auto &p = pp[i];
    if(!(p.Type == 4 && p.Mass > 0)) {return;}

    const double dt_since_form_code = evaluate_time_since_t_initial_in_Gyr_core(p.StellarAge) / UNIT_TIME_IN_GYR;
    if(!(dt_since_form_code < p.TimeDistribOfStarFormation && p.TimeDistribOfStarFormation > 0)) {return;}

    const double dt_remaining = p.TimeDistribOfStarFormation - dt_since_form_code;
    const double dt_timestep = get_particle_feedback_timestep_in_physical(i, pp);
    const double d_tau = DMAX(DMIN(dt_timestep, dt_remaining), 0) / p.TimeDistribOfStarFormation;
    const double f_highz = 0.0115;
    double f_m = f_highz;
#ifdef FIRE_SNE_ENERGY_METAL_DEPENDENCE_EXPERIMENT
    const double f_lowz = 2.;
    double zmin = -7, zmax = -5;
    const double z0 = log10(p.Metallicity[0] / 0.01 + 1.e-15);
#if (FIRE_SNE_ENERGY_METAL_DEPENDENCE_EXPERIMENT > 3)
    zmin = -5.;
    zmax = -3.;
#endif
    if(z0 <= zmin) {f_m = f_lowz;}
    else if(z0 < zmax) {f_m = f_lowz + (f_highz - f_lowz) * (z0 - zmin) / (zmax - zmin);}
    f_m = DMIN(f_m, 0.1);  /* each massive star uses up about 10 solar masses of the particle */
#endif
    const double n_expected_total = f_m * p.Mass * UNIT_MASS_IN_SOLAR;
    const double dn_expected_in_dt = n_expected_total * d_tau;
    const unsigned int n_to_add = (unsigned int)gizmo_gpu_rand_poisson(
        gizmo_rng_particle_event_key(p), gizmo_rng_event_counter(NEW_MASSIVE_STARS_RNG_SALT, (uint64_t)All.Ti_Current, 0),
        dn_expected_in_dt);
    if(n_to_add > 0) {
        p.IMF_WeightedMeanStellarFormationTime =
            (p.IMF_NumMassiveStars * p.IMF_WeightedMeanStellarFormationTime + n_to_add * All.Time) /
            (p.IMF_NumMassiveStars + n_to_add);
        p.IMF_NumMassiveStars += n_to_add;
    }
}
#endif

/* The mechanical-feedback event draws below can run on the device unless the model's rates read host-only state:
 * single-star winds and luminosities, the AGORA thermal model, or custom age-tracer bins (searched on the host). */
#if defined(GALSF_FB_MECHANICAL) && defined(GRAVTREE_SOURCE_LAZY_SUPPORTED) && !defined(GALSF_FB_THERMAL) \
 && !defined(SINGLE_STAR_SINK_DYNAMICS) && !defined(SINGLE_STAR_FB_WINDS) && !defined(SINGLE_STAR_FB_SNE) \
 && !defined(GALSF_FB_FIRE_AGE_TRACERS_CUSTOM) && !defined(GALSF_RESOLVEDISM_STELLAR_TABLES)
#define MECHFB_EVENTRATES_DEVICE_SUPPORTED
#endif
/* Stops the run when stars on this rank had an age outside every age-tracer bin (defined in stellar_evolution.cc). */
void mechfb_age_tracer_bin_failed(long n_stars);
#if defined(GRAVTREE_SOURCE_HOST_OWNER_TU) || (defined(GRAVTREE_SOURCE_DEVICE_TU) && defined(GRAVTREE_SOURCE_LAZY_SUPPORTED)) || defined(GIZMO_TIMESTEP_STELLAR_AGE_DEVICE)
/* stellar age in Gyr from the tracked formation time (pure device-safe helper used by
 * both gravity-tree source evaluation and GPU timestep assignment). */
KOKKOS_INLINE_FUNCTION double evaluate_stellar_age_Gyr_core(long i, const struct particle_data *pp)
{
    double tform_code = pp[i].StellarAge; // formation time as tracked in-code
#if defined(GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF)
    if(pp[i].Type==4) {tform_code = pp[i].IMF_WeightedMeanStellarFormationTime;} // use this 'effective' age for this module, to reflect the spread-out duration of SF
#endif
    double age = evaluate_time_since_t_initial_in_Gyr_core(tform_code);
    age = DMAX(age, 1.e-5); // set a floor for some routines
    return age;
}
#endif

#if defined(GRAVTREE_SOURCE_HOST_OWNER_TU) || (defined(GRAVTREE_SOURCE_DEVICE_TU) && defined(GRAVTREE_SOURCE_LAZY_SUPPORTED))

/* function to say whether a given particle should be treated as a "single star" or as -eligible to become- a single star (if it is gas), or
    whether it should be treated as a stellar population with some total mass, with IMF-integrated properties */
KOKKOS_INLINE_FUNCTION int is_particle_single_star_eligible_core(long i, struct particle_data *pp)
{
#if defined(SINGLE_STAR_SINK_DYNAMICS)
    if(pp[i].Type == 0 || pp[i].Type == 5) // only type=0 or type=5 (sinks) are eligible in our models here to be 'single star' candidates
    {
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL) // here's the interesting regime, where we have some criterion for deciding which cells are eligible for 'single-star' status
        if(pp[i].Type == 5) {return 1;} // all type-5 elements are assumed sinks
        if(pp[i].Type == 0) {if(pp[i].Mass*UNIT_MASS_IN_SOLAR > (SINGLE_STAR_AND_SSP_HYBRID_MODEL)) {return 0;} else {return 1;}} // use a simple mass threshold to decide which model we will use, specified by using this as a compile-time parameter
#else
        return 1; // no hybrid model, so all particles satisfying these criteria are automatically single-star eligible
#endif
    }
#endif
    return 0; // catch - default to non-single-star (SSP), unless satisfy some of the criteria above
}


/* subroutine to calculate luminosity of an individual star, according to accretion rate,
    mass, age, etc. Modify your assumptions about main-sequence evolution here. ONLY relevant for SINGLE-STAR inputs. */
KOKKOS_INLINE_FUNCTION double calculate_individual_stellar_luminosity_core(double mdot, double mass, long i, struct particle_data *pp)
{
#if !defined(SINGLE_STAR_SINK_DYNAMICS)
    return 0; /* not defined */
#endif
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
    /* both protostellar-evolution models: luminosity is cadence-owned by the stellar-evolution update
       (singlestar_subgrid_protostellar_evolution_update_track); read the cached value, stale-by-contract */
    return pp[i].StarLuminosity_Solar / UNIT_LUM_IN_SOLAR;
#else
    /* single-star without a protostellar-evolution model: accretion + main-sequence estimate */
    double lum=0, lum_sol=0, c_code = C_LIGHT_CODE, m_solar = mass * UNIT_MASS_IN_SOLAR;
    double rad_eff_protostar = 5.0e-7; /* if below the deuterium burning limit, just use the potential energy efficiency at the surface of a jupiter-density object */
    if(m_solar < 0.012) {rad_eff_protostar = 5.e-8 * pow(m_solar/0.00095,2./3.);}
    lum = rad_eff_protostar * mdot * c_code*c_code;
    if(m_solar >= 0.012) /* now for pre-main sequence and main sequence, need to also check the mass-luminosity relation */
    {
        if(m_solar < 0.43) {lum_sol = 0.185 * m_solar*m_solar;}
        else if(m_solar < 2.) {lum_sol = m_solar*m_solar*m_solar*m_solar;}
        else if(m_solar < 53.9) {lum_sol = 1.5 * m_solar*m_solar*m_solar * sqrt(m_solar);}
        else {lum_sol = 32000. * m_solar;}
    }
    (void)lum_sol;
    return lum;
#endif
}


/* return the metallicity (in solar units) used by the stellar evolution fits; bounded because the tables are not arbitrarily extrapolable */
KOKKOS_INLINE_FUNCTION double Z_for_stellar_evol_core(int i, struct particle_data *pp)
{
    if(i<0) {return 1;}
#ifdef METALS
    double Z_solar = pp[i].Metallicity[0]/All.SolarAbundances[0]; // use total metallicity
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2) && defined(COOL_METAL_LINES_BY_SPECIES)
    int i_Fe=10; Z_solar = pp[i].Metallicity[i_Fe]/All.SolarAbundances[i_Fe]; // use Fe, specifically, for computing stellar properties, as its most relevant here. MAKE SURE this is set to the correct abundance in the list, to match Fe!
#endif
    return DMIN(DMAX(Z_solar,0.01),3.); // stellar evolution tables here are not arbitrarily extrapolable, so this is bounded //
#else
    return 1; // metals not evolved, return unity
#endif
}


/* return the light-to-mass ratio, for the IMF of a given particle, relative to the Chabrier/Kroupa IMF.
    ONLY relevant for STELLAR POPULATION integrated inputs. "mode" denotes if we're interested in very massive stars (or other special behaviors): for now -1=bolometric, +1=very massive */
KOKKOS_INLINE_FUNCTION double calculate_relative_light_to_mass_ratio_from_imf_core(double stellar_age_in_gyr, int i, int mode, struct particle_data *pp)
{
#ifdef GALSF_SFR_IMF_VARIATION // fitting function from David Guszejnov's IMF calculations (ok for Mturnover in range 0.01-100) for how mass-to-light ratio varies with IMF shape/effective turnover mass
    double log_mimf = log10(pp[i].IMF_Mturnover);
    return (0.051+0.042*(log_mimf+2)+0.031*(log_mimf+2)*(log_mimf+2)) / 0.31;
#endif
#ifdef GALSF_SFR_IMF_SAMPLING // account for IMF sampling model if not evolving individual stars
    double mu = 0.0115 * pp[i].Mass * UNIT_MASS_IN_SOLAR; // 1 O-star per 100 Msun [more exactly calculated here as number of stars per solar mass with mass > 8 Msun, from our adopted Kroupa IMF from 0.01-100 Msun]
    double t=stellar_age_in_gyr*1000.,t1=3.7,t2=7.,t3=44.,a0=0.13,mu_min=1.e-3*mu;
    if(t>t3) {mu*=0;} else {if(t>t2) {mu*=(1.-a0)*(1.-(t-t2)/(t3-t2));} else {if(t>t1) {mu*=1.-a0*(t-t1)/(t2-t1);}}} // expectation value is declining with time, so 'effective multiplier' is larger
    if(mode > 0) {
        return pp[i].IMF_NumMassiveStars / DMAX(mu,mu_min); // scales just with the number of massive stars
    } else {
        if(t>=t3) {return 1;} else {return 0.01 + pp[i].IMF_NumMassiveStars / DMAX(mu,mu_min);} // scales with a minimum and a long-timescale baseline
    }
#endif
    return 1; // Chabrier or Kroupa IMF //
}


/* return the light-to-mass ratio [in units of Lsun/Msun] of a star or stellar population with a given age; used throughout the code below */
KOKKOS_INLINE_FUNCTION double evaluate_light_to_mass_ratio_core(double stellar_age_in_gyr, int i, struct particle_data *pp)
{
    if(is_particle_single_star_eligible_core(i, pp)) // SINGLE-STAR VERSION: calculate single-star luminosity (and convert to solar luminosity-to-mass ratio, which this output assumes)
    {
#ifdef SINGLE_STAR_SINK_DYNAMICS
        double m0=pp[i].Mass; if(pp[i].Type == 5) {m0=pp[i].Sink_Mass;}
        return calculate_individual_stellar_luminosity_core(0, m0, i, pp) / m0 * (UNIT_LUM_IN_SOLAR) / (UNIT_MASS_IN_SOLAR);
#endif
    }
    else // STELLAR-POPULATION VERSION: compute integrated mass-to-light ratio of an SSP
    {
        double lum=1; if(stellar_age_in_gyr < 0.01) {lum=1000;} // default to a dumb imf-averaged 'young/high-mass' vs 'old/low-mass' distinction
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION // fit to updated SB99 tracks: including rotation, new mass-loss tracks, etc.
        if(stellar_age_in_gyr < 0.0035) {lum=1136.59;} else {double log_age=log10(stellar_age_in_gyr/0.0035); lum=1500.*pow(10.,-1.8*log_age+0.3*log_age*log_age-0.025*log_age*log_age*log_age);}
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
        double t1=0.0012, t2=0.0037, f1=800., f2=1100.*pow(Z_for_stellar_evol_core(i, pp),-0.1), tx=log10(stellar_age_in_gyr/t2), t_g=log10(stellar_age_in_gyr/1.2)/0.05;
        if(stellar_age_in_gyr<=t1) {lum=f1;} else if(stellar_age_in_gyr<=t2) {lum=f1*pow(stellar_age_in_gyr/t1,log(f2/f1)/log(t2/t1));} else {lum=f2*pow(10.,-1.82*tx+0.42*tx*tx-0.07*tx*tx*tx)*(1.+1.2*exp(-0.5*t_g*t_g));}
#endif
#endif
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
        lum *= calculate_relative_light_to_mass_ratio_from_imf_core(stellar_age_in_gyr,i,-1,pp); // account for IMF variation model [if used; currently must be custom set as desired for modules]
#endif
        return lum;
    }
    return 0; // catch
}

/* particle_ionizing_luminosity_in_cgs_core lives in radiation/rt_functions.h
 * (with the RT source-spectrum helpers): it needs sink_lum_bol_core, and
 * keeping it there avoids a stellar<->sink header cycle. */


/* ---- Mechanical-feedback event draws ----
 * The per-star event draws of determine_where_SNe_occur (SNe, stellar mass return, r-process events, age-tracer
 * deposition) and the per-star step of that loop. A translation unit opts in with MECHFB_EVENTRATES_TU:
 * stellar_evolution.cc owns the host externals (wrappers over P), mechanical_fb.cc runs the host loop, and
 * mechfb_loop.cc runs the same step on the device when MECHFB_EVENTRATES_DEVICE_SUPPORTED holds. Where it does
 * not (models whose rates read host-only state), the bodies are host-inline and only the host evaluates them.
 * Draws key on the particle (gizmo_rng_particle_event_key) and Ti_Current, as particle_random_number does, so
 * a star draws the same numbers on either side. */
#if (defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL)) && defined(MECHFB_EVENTRATES_TU) \
 && (defined(GRAVTREE_SOURCE_HOST_OWNER_TU) || defined(MECHFB_EVENTRATES_DEVICE_SUPPORTED))
#include "../declarations/gpu_rng.h"

#ifdef MECHFB_EVENTRATES_DEVICE_SUPPORTED
#define MECHFB_EVENTRATE_FUNCTION KOKKOS_INLINE_FUNCTION
#else
#define MECHFB_EVENTRATE_FUNCTION inline
#endif

#ifdef GALSF_FB_MECHANICAL
static constexpr uint64_t SN_EVENT_RNG_SALT = gizmo_loop_rng_salt("supernova_event"); /* whether a star particle has a supernova this step */
#endif
#if defined(GALSF_FB_MECHANICAL) && defined(GALSF_FB_FIRE_STELLAREVOLUTION)
static constexpr uint64_t WIND_MASS_REMAINDER_RNG_SALT = gizmo_loop_rng_salt("stellar_wind_mass_remainder");
#ifdef GALSF_FB_FIRE_RPROCESS
static constexpr uint64_t RPROCESS_EVENT_RNG_SALT = gizmo_loop_rng_salt("rprocess_event");
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
static constexpr uint64_t AGE_TRACER_RNG_SALT = gizmo_loop_rng_salt("age_tracer_deposit");
#endif
#endif

/* particle_random_number(i, salt, All.Ti_Current, 0) for the particle array pp */
MECHFB_EVENTRATE_FUNCTION double mechfb_event_random_core(long i, uint64_t salt, struct particle_data *pp)
{
    return gizmo_gpu_rand_double(gizmo_rng_particle_event_key(pp[i]), gizmo_rng_event_counter(salt, (uint64_t)All.Ti_Current, 0));
}

#if defined(GALSF_FB_MECHANICAL) && defined(GALSF_FB_FIRE_STELLAREVOLUTION)
/* functions below contain pre-calculation of event rates and energetics, masses, etc, for FIRE mechanical feedback modules */

MECHFB_EVENTRATE_FUNCTION double mechanical_fb_calculate_eventrates_SNe_core(long i, double dt, struct particle_data *pp)
{
#if defined(SINGLE_STAR_SINK_DYNAMICS) && (!defined(SINGLE_STAR_FB_SNE) || defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)) /* no single-star module to use here, for these flags its in the spawn routine */
    if(is_particle_single_star_eligible_core(i, pp)) {return 0;}
#endif

    if(All.SNe_Energy_Renormalization <= 0) {return 0;}
    double star_age = evaluate_stellar_age_Gyr_core(i, pp), RSNe=0, agemin=0.003401, agebrk=0.01037, agemax=0.03753; // some ages in Gyr used below
    /* here we are determining an expected SNe rate, so SNe occur stochastically but with an age dependence in the population */
    // calculate: NSNe/Myr *if* each SNe had exactly 10^51 ergs; really from the energy curve [do this so we are gauranteed to get the correct SNe energy] //
#if (GALSF_FB_FIRE_STELLAREVOLUTION == 1) || (GALSF_FB_FIRE_STELLAREVOLUTION == 2)
    if(star_age>agemin) {if(star_age<=agebrk) {RSNe=5.408e-4;} else {if(star_age<=agemax) {RSNe=2.516e-4;}}} // core-collapse rate [super-simple 2-piece constant] //
    if(star_age>agemax) {RSNe=5.3e-8 + 1.6e-5*exp(-0.5*((star_age-0.05)/0.01)*((star_age-0.05)/0.01));} // Ia (prompt Gaussian+delay, Manucci+06)
#elif (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
    agemin=0.0037; agebrk=0.7e-2; agemax=0.044; double f1=3.9e-4, f2=5.1e-4, f3=1.8e-4;
    if(star_age<agemin) {RSNe=0;} else if(star_age<=agebrk) {RSNe=f1*pow(star_age/agemin,log(f2/f1)/log(agebrk/agemin));}
        else if(star_age<=agemax) {RSNe=f2*pow(star_age/agebrk,log(f3/f2)/log(agemax/agebrk));} else {RSNe=0;} // core-collapse; updated with same stellar evolution models for wind mass loss [see there for references]. simple 2-part power-law provides extremely-accurate fit. models predict a totally negligible metallicity-dependence.
    double t_Ia_min=agemax, norm_Ia=1.6e-3; // t_Ia_min = delay time to first Ia, in Gyr; norm_Ia = Hubble-time integrated number of Ia's per solar mass
    if(star_age>t_Ia_min) {RSNe += norm_Ia * 7.94e-5 * pow(star_age,-1.1) / fabs(pow(t_Ia_min/0.1,-0.1) - 0.61);} // Ia DTD following Maoz & Graur 2017, ApJ, 848, 25
#endif

    double renorm = calculate_relative_light_to_mass_ratio_from_imf_core(star_age,i,1,pp); // account for higher # of O-stars with a different IMF
    if(star_age<agemax) {RSNe *= renorm;}
#ifdef GALSF_SFR_IMF_SAMPLING
    if(star_age>agemax && pp[i].IMF_NumMassiveStars>0) {RSNe += 2.516e-4*renorm;} // account for un-exploded O-stars
#endif
    double p = RSNe * (pp[i].Mass*UNIT_MASS_IN_SOLAR) * (dt*UNIT_TIME_IN_MYR); // unit conversion factor
    double n_sn_0=(float)floor(p); p-=n_sn_0; if(mechfb_event_random_core(i, SN_EVENT_RNG_SALT, pp) < p) {n_sn_0++;} // determine if SNe occurs
#ifdef GALSF_SFR_IMF_SAMPLING
    if(star_age<agemax && pp[i].IMF_NumMassiveStars<n_sn_0) {n_sn_0=pp[i].IMF_NumMassiveStars;} // limit to number of O-stars for SNe //
#endif
    pp[i].SNe_ThisTimeStep = n_sn_0; // assign to particle
    return RSNe;
}


MECHFB_EVENTRATE_FUNCTION void mechanical_fb_calculate_eventrates_Rprocess_core(long i, double dt, struct particle_data *pp)
{
#ifdef GALSF_FB_FIRE_RPROCESS
    /* we'll use the maximum rate here, then in the -yields- setting, 'cut' each down to its sub-population */
    double star_age = evaluate_stellar_age_Gyr_core(i, pp);
    if(star_age>=0.003) // rate is zero at <3e6 yr
    {
        double p = 3.0e-5 / (1000.*star_age) * (pp[i].Mass*UNIT_MASS_IN_SOLAR) * (dt*UNIT_TIME_IN_MYR); // Nsne/Myr for a 1 Msun population
        double n_sn_0=(float)floor(p); p-=n_sn_0; if(mechfb_event_random_core(i, RPROCESS_EVENT_RNG_SALT, pp) < p) {n_sn_0++;} // if > 1, this cuts that part off so we get appropriate n > 1 solution
        pp[i].RProcessEvent_ThisTimeStep = n_sn_0; // assign event
    }
#else
    (void)i; (void)dt; (void)pp;
#endif
}


#ifdef GALSF_FB_FIRE_AGE_TRACERS
/* For enrichment-age-tracers, the age bin of the given star's age (in Myr), or -1 if no valid bin is found (the
    host wrapper get_age_tracer_bin stops the run on that). If the age is less than the minimum age bin, include it
    in the first bin, and if it is greater than the maximum age bin, include it in the final bin. */
MECHFB_EVENTRATE_FUNCTION int get_age_tracer_bin_core(double age)
{
    int index = -1;
#ifdef GALSF_FB_FIRE_AGE_TRACERS_CUSTOM
    /* Bins are custom with arbitrary sizes - perform a search */
    if(age < All.AgeTracerTimeBins[0]) {index=0;}  /* too young - return as the initial age bin */
        else if(age >= All.AgeTracerTimeBins[NUM_AGE_TRACERS]) {index = NUM_AGE_TRACERS-1;}  /* too old - return as the final age bin */
        else {index = binarySearch(All.AgeTracerTimeBins,age,0,NUM_AGE_TRACERS+1,NUM_AGE_TRACERS+1); /* find the age bin */
            if(age < All.AgeTracerTimeBins[index]) {index = -1;}}
#else
    /* Bins are log-spaced we do not need to perform a search */
    double binstart=log10(All.AgeTracerBinStart), binend=log10(All.AgeTracerBinEnd), log_bin_dt=(binend - binstart)/((double)NUM_AGE_TRACERS);
    if(age <= All.AgeTracerBinStart) {index=0;} /* too young - return as the initial age bin */
        else if(age >= All.AgeTracerBinEnd) {index = NUM_AGE_TRACERS-1;}  /* too old - return as the final age bin */
        else {index=(int) floor((log10(age)-binstart)/log_bin_dt);} /* find the age bin */
#endif
    if(index < 0 || index >= NUM_AGE_TRACERS) {index = -1;} // invalid result
    return index;
}


/* Returns the start time, in Myr, of the enrichment-age-tracer age bin with index "k" */
MECHFB_EVENTRATE_FUNCTION double get_age_tracer_bin_start_time_core(int k)
{
    if(k <= 0) {return 0;}  /* return 0 Myr for arbitrarily small indices and for first bin */
    if(k > NUM_AGE_TRACERS) {k = NUM_AGE_TRACERS;}  // should not happen, but set to final age bin just in case
#ifdef GALSF_FB_FIRE_AGE_TRACERS_CUSTOM
    return All.AgeTracerTimeBins[k]; // use pre-tabulated age bins, in Myr
#else
    return All.AgeTracerBinStart * pow(All.AgeTracerBinEnd/All.AgeTracerBinStart , ((double)k)/((double)NUM_AGE_TRACERS)); // uniform log-spaced age bins
#endif
}
#endif


/* function to determine if deposition into age-tracer bins occurs this time step. Returns 1 if the star's age has
    no valid age-tracer bin (no deposition is drawn then), 0 otherwise. */
MECHFB_EVENTRATE_FUNCTION int mechanical_fb_calculate_eventrates_Agetracers_core(long i, double dt, struct particle_data *pp)
{
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    pp[i].AgeDeposition_ThisTimeStep=0; // reset
    if(pp[i].Type != 4) {return 0;} // only new stars are eligible sources
    double rate_normalization = All.AgeTracerRateNormalization; // determines the fraction of time spent depositing tracers, or rate-per-particle
    if(rate_normalization == 0 || rate_normalization <= -1) {pp[i].AgeDeposition_ThisTimeStep=1; return 0;} // rate_normalization = 0 means deposit every time step
    double stellar_age_myr = evaluate_stellar_age_Gyr_core(i, pp)*1000.; int k = get_age_tracer_bin_core(stellar_age_myr); // get age in Myr and bin for age
    if(k < 0) {return 1;}
    double bin_dt_myr = get_age_tracer_bin_start_time_core(k+1)-get_age_tracer_bin_start_time_core(k); // get bin duration in Myr
    if(rate_normalization <= 0) // there is a constant probability of event -per timestep-, with 'amount returned' depending on timestep duration
    {
        if(dt*UNIT_TIME_IN_MYR/bin_dt_myr > fabs(rate_normalization)) {pp[i].AgeDeposition_ThisTimeStep=1;} else  // if dt is large compared to bin spacing, might 'miss' an event, so we want to always make an event and return
            {if(mechfb_event_random_core(i, AGE_TRACER_RNG_SALT, pp) < fabs(rate_normalization)) {pp[i].AgeDeposition_ThisTimeStep=1./fabs(rate_normalization);}} // rate limit according to the return fraction this represents fraction of time star should be depositing; if selected, deposit age tracer and use this scaling to increase the normalization of the tracer field
    } else { // there is a constant probability per -time- (target 'number of events per bin per particle'), with 'amount returned' constant
        double p=fabs(rate_normalization)*(dt*UNIT_TIME_IN_MYR/bin_dt_myr), n_events=(float)floor(p); p-=n_events; if(mechfb_event_random_core(i, AGE_TRACER_RNG_SALT, pp) < p) {n_events++;} // if > 1, this cuts that part off so we get appropriate n > 1 solution
        pp[i].AgeDeposition_ThisTimeStep = n_events / fabs(rate_normalization); // assign event
    }
#else
    (void)i; (void)dt; (void)pp;
#endif
    return 0;
}


MECHFB_EVENTRATE_FUNCTION void mechanical_fb_calculate_eventrates_Winds_core(long i, double dt, struct particle_data *pp)
{
    double D_RETURN_FRAC=1.e-15, p=0;

    if(is_particle_single_star_eligible_core(i, pp)) /* SINGLE-STAR VERSION: single-star wind mass-loss rates */
    {
#if defined(SINGLE_STAR_FB_WINDS)
        double fire_wind_rel_mass_res = 1e-4; /* relative mass resolution of winds, essentially the wind will get spawned in packets of fire_wind_rel_mass_res*(gas_mass_resolution) mass */
        D_RETURN_FRAC = (fire_wind_rel_mass_res * pp[i].Sink_Formation_Mass) / pp[i].Mass;
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION /* for 'fancy' multi-stage modules, have a separate subroutine to compute this */
        if(pp[i].wind_mode == 1) {return;} /* the winds already hold the discrete-spawn channel (see single_star_wind_mdot), so there is nothing to inject continuously here. Jets get no continuous fallback: while the winds dominate, jet mass simply banks in its own reservoir (unspawned_jet_mass, sink.cc) and waits until the jets dominate again */
        p = single_star_wind_mdot(i,0) * dt / pp[i].Mass; /* the jets hold the discrete-spawn channel, so wind mass loss comes out here as continuous injection; actual mdot from its own subroutine, given in code units */
#else /* otherwise use standard scaling from e.g. Castor, Abbot, & Klein */
        double m_sol=pp[i].Mass*UNIT_MASS_IN_SOLAR, l_sol=sink_lum_bol(0,pp[i].Mass,i)*UNIT_LUM_IN_SOLAR; /* luminosity in solar */
        double gam=DMIN(0.5,3.2e-5*l_sol/m_sol), alpha=0.5+0.4/(1.+16./m_sol), q0=(1.-alpha)*gam/(1.-gam), k0=1./30.; // Eddington factor (~L/Ledd for winds), capped at 1/2 for sanity reasons, approximate scaling for alpha factor with stellar type (weak effect)
        p = (2.338 * alpha * pow(L_sol,7./8.) * pow(M_sol,0.1845) * (1./q0) * pow(q0*k0,1./alpha) / m_sol) * (dt*UNIT_TIME_IN_GYR); // mdot in M_sun/Gyr, times dt
#endif
#endif
        p=1.-exp(-p);
    }
    else /* STELLAR POPULATION VERSION: now do stellar-population-averaged inputs */
    {
        D_RETURN_FRAC = 0.01; // fraction of particle mass to return on a recycling step //
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
        if(All.StellarMassLoss_Rate_Renormalization <= 0) {return;}
#endif
        double star_age=evaluate_stellar_age_Gyr_core(i, pp), ZZ=Z_for_stellar_evol_core(i, pp);
#if (GALSF_FB_FIRE_STELLAREVOLUTION == 1)
        if(star_age<=0.001){p=4.76317;} else {if(star_age<=0.0035){p=4.76317*pow(10.,1.838*(0.79+log10(ZZ))*(log10(star_age)-(-3.00)));} else {
            if(star_age<=0.1){p=29.4*pow(star_age/0.0035,-3.25)+0.0041987;} else {p=0.41987*pow(star_age,-1.1)/(12.9-log(star_age));}}} // normalized  to give expected return fraction from stellar winds alone (~17%)
#elif (GALSF_FB_FIRE_STELLAREVOLUTION == 2)
        double t_agb = 0.1;
#if defined(GALSF_ISMDUSTCHEM_MODEL)
        t_agb = 0.03753; // dust routines slightly adjust the wind rates so that prompt AGB winds start at the same time SNe II end instead of at 100 Myr. Overall has neglible effects to energetics but a large amount of dust can be produced by these massive AGBs early on in a stellar population's life
#endif
        if(star_age<=0.001){p=4.76317*ZZ;} else {if(star_age<=0.0035){p=4.76317*ZZ*pow(10.,1.838*(0.79+log10(ZZ))*(log10(star_age)-(-3.00)));} else {
            if(star_age<=t_agb){p=29.4*pow(star_age/0.0035,-3.25)+0.0041987;} else {p=0.41987*pow(star_age,-1.1)/(12.9-log(star_age));}}} // normalized  to give expected return fraction from stellar winds alone (~17%)
#elif (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
        /* updated fit. separates the more robust line-driven winds [massive-star-dominated] component, and -very- uncertain AGB. extremely good fits to updated STARBURST99 result for a 3-part Kroupa IMF (0.3,1.3,2.3 slope, 0.01-0.08-0.5-100 Msun, 8-120 SNe/BH cutoff, wind model evolution, Geneva v40 [rotating, Geneva 2013 updated tracks, at all metallicities available, ~0.1-1 solar], sampling times 1e4-2e10 yr at high resolution */
        double f1=3.*pow(ZZ,0.87), f2=20.*pow(ZZ,0.45), f3=0.6*ZZ, t1=0.0017, t2=0.004, t3=0.02, t=star_age; /* fit parameters for 'massive star' mass-loss */
        if(t<=t1) {p=f1;} else if(t<=t2) {p=f1*pow(t/t1,log(f2/f1)/log(t2/t1));} else if(t<=t3) {p=f2*pow(t/t2,log(f3/f2)/log(t3/t2));} else {p=f3*pow(t/t3,-3.1);} /* piecewise continuous function linking constant early and rapid late decay */
        // double f_agb=0.01, t_agb=1.; p += f_agb/((1. + pow(t/t_agb,1.1)) * (1. + 0.01/(t/t_agb))); /* add AGB component. note that essentially no models [any of the SB99 geneva or padova tracks, or NuGrid, or recent other MESA models] predict a significant dependence on metallicity (that shifts slightly when the 'bump' occurs, but not the overall loss rate), so this term is effectively metallicity-independent */
        double f_agb=0.1, t_agb=0.8, x_agb=t_agb/DMAX(t,1.e-4); x_agb*=x_agb; p += f_agb * pow(x_agb,0.8) * (exp(-DMIN(50.,x_agb*x_agb*x_agb)) + 1./(100. + x_agb)); /* May 28, 2022: re-fit AGB component based on inputs from Caleb Choban: previous model for FIRE-3 doesn't make sense for stars 1.5-4 Msol, can't possibly give sub-Chandrasekhar WDs or the correct initial-final mass relation. Here we re-fit the AGB mass loss for the Geneva v00 (rotating models show too little), 2013 tracks, 1x solar, times at same resolution as above, using the 'Empirical' wind prescription in STARBURST99. Have validated that nothing else, including wind specific energies, changes - only the mass-loss rates */
#endif
        if(star_age < 0.033) {p *= 0.01 + calculate_relative_light_to_mass_ratio_from_imf_core(star_age,i,1,pp);} // late-time independent of massive stars
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
        p *= All.StellarMassLoss_Rate_Renormalization * (dt*UNIT_TIME_IN_GYR); // fraction of particle mass expected to return in the timestep //
#endif
        p = 1.0 - exp(-p); // need to account for p>1 cases //
    }

    double n_wind_0=(double)floor(p/D_RETURN_FRAC); p-=n_wind_0*D_RETURN_FRAC; // if p >> return frac, should have > 1 event, so we inject the correct wind mass
    pp[i].MassReturn_ThisTimeStep += n_wind_0*D_RETURN_FRAC; // add this in, then determine if there is a 'remainder' to be added as well
    if(mechfb_event_random_core(i, WIND_MASS_REMAINDER_RNG_SALT, pp) < p/D_RETURN_FRAC) {pp[i].MassReturn_ThisTimeStep += D_RETURN_FRAC;} // add the 'remainder' stochastically
}
#endif /* GALSF_FB_MECHANICAL && GALSF_FB_FIRE_STELLAREVOLUTION */


/* this routine calculates the event rates for different types of mechanical/thermal feedback
    algorithms. things like SNe rates, which determine when energy/momentum/mass are injected, should go here.
    you can easily modify this to accomodate any form of thermal or mechanical feedback/injection of various
    quantities from stars. Sets *bad_age_bin when the star's age has no valid age-tracer bin. */
MECHFB_EVENTRATE_FUNCTION double mechanical_fb_calculate_eventrates_core(long i, double dt, struct particle_data *pp, int *bad_age_bin)
{
#if defined(GALSF_FB_MECHANICAL) && defined(GALSF_FB_FIRE_STELLAREVOLUTION) // FIRE-specific stellar population version: separate calculation for SNe, stellar mass loss, R-process injection //
    double SNe_rate = mechanical_fb_calculate_eventrates_SNe_core(i,dt,pp);
    mechanical_fb_calculate_eventrates_Winds_core(i,dt,pp);
    mechanical_fb_calculate_eventrates_Rprocess_core(i,dt,pp);
    if(mechanical_fb_calculate_eventrates_Agetracers_core(i,dt,pp)) {*bad_age_bin = 1;}
    return SNe_rate;
#else
    (void)bad_age_bin;

#if defined(SINGLE_STAR_SINK_DYNAMICS) && !defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION) /* SINGLE-STAR version: simple implementation of single-star wind mass-loss and SNe rates */
    if(is_particle_single_star_eligible_core(i, pp))
    {
        double m_sol,l_sol; m_sol=pp[i].Mass*UNIT_MASS_IN_SOLAR; l_sol=sink_lum_bol(0,pp[i].Mass,i)*UNIT_LUM_IN_SOLAR;
#ifdef SINGLE_STAR_FB_WINDS
        double gam=DMIN(0.5,3.2e-5*l_sol/m_sol), alpha=0.5+0.4/(1.+16./m_sol), q0=(1.-alpha)*gam/(1.-gam), k0=1./30.; // Eddington factor (~L/Ledd for winds), capped at 1/2 for sanity reasons, approximate scaling for alpha factor with stellar type (weak effect)
        pp[i].SNe_ThisTimeStep = DMIN(0.5, (2.338 * alpha * pow(l_sol,7./8.) * pow(m_sol,0.1845) * (1./q0) * pow(q0*k0,1./alpha) / m_sol) * (dt*UNIT_TIME_IN_GYR)); // Castor, Abbot, & Klein scaling
#endif
#ifdef SINGLE_STAR_FB_SNE
        double t_lifetime_Gyr = 10.*(m_sol/l_sol) + 0.003; /* crude estimate of main-sequence lifetime, capped at 3 Myr*/
        if(evaluate_stellar_age_Gyr_core(i, pp) >= t_lifetime_Gyr) {pp[i].SNe_ThisTimeStep=1;}
#endif
        return 1;
    }
#endif

#ifdef GALSF_FB_THERMAL /* STELLAR-POPULATION version: pure thermal feedback: assumes AGORA model (Kim et al., 2016 ApJ, 833, 202) where everything occurs at 5Myr exactly */
    if(pp[i].SNe_ThisTimeStep != 0) {pp[i].SNe_ThisTimeStep=-1; return 0;} // already had an event, so this particle is "done"
    if(evaluate_stellar_age_Gyr_core(i, pp) < 0.005) {return 0;} // enforce age limit of 5 Myr
    pp[i].SNe_ThisTimeStep = pp[i].Mass*UNIT_MASS_IN_SOLAR / 91.; // 1 event per 91 solar masses
    return 1;
#endif

#ifdef GALSF_FB_MECHANICAL /* STELLAR-POPULATION version: mechanical feedback: 'dummy' example model below assumes a constant SNe rate for t < 30 Myr, then nothing. experiment! */
    double star_age = evaluate_stellar_age_Gyr_core(i, pp);
    if(star_age < 0.03)
    {
        double RSNe = 3.e-4; // assume a constant rate ~ 3e-4 SNe/Myr/solar mass for t = 0-30 Myr //
        double p = RSNe * (pp[i].Mass*UNIT_MASS_IN_SOLAR) * (dt*UNIT_TIME_IN_MYR); // unit conversion factor
        double n_sn_0=(float)floor(p); p-=n_sn_0; if(mechfb_event_random_core(i, SN_EVENT_RNG_SALT, pp) < p) {n_sn_0++;} // determine if SNe occurs
        pp[i].SNe_ThisTimeStep = n_sn_0; // assign to particle
        return RSNe;
    }
#endif
    return 0;
#endif /* GALSF_FB_MECHANICAL && GALSF_FB_FIRE_STELLAREVOLUTION */
}


#ifdef GALSF_FB_MECHANICAL
/* determine_where_SNe_occur, one active particle at a time. clear: zero its event counts. candidate: whether it can
    have events at all (a stellar candidate with mass). draw: draw a candidate's events and add its log-file sums to
    diag = {dtmean, rmean, ptotal, nhosttotal, ntotal, npossible}; returns 1 if its age had no valid age-tracer bin. */
MECHFB_EVENTRATE_FUNCTION void mechfb_clear_events_core(long i, struct particle_data *pp)
{
    pp[i].SNe_ThisTimeStep=0;
#if defined(GALSF_FB_FIRE_STELLAREVOLUTION) || defined(GALSF_RESOLVEDISM_MASS_RETURN_EVENTS)
    pp[i].MassReturn_ThisTimeStep=0;
#ifdef GALSF_FB_FIRE_RPROCESS
    pp[i].RProcessEvent_ThisTimeStep=0;
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    pp[i].AgeDeposition_ThisTimeStep=0;
#endif
#endif
}

MECHFB_EVENTRATE_FUNCTION int mechfb_event_candidate_core(long i, struct particle_data *pp)
{
#if defined(SINGLE_STAR_SINK_DYNAMICS)
    if(pp[i].Type == 0) {return 0;} // any non-gas type is eligible to be a 'star' here
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
    if(pp[i].Type == 5)
    {   // single sink type, for type 5
        if((pp[i].ProtoStellarStage != 5) && (pp[i].ProtoStellarStage != 6)) {return 0;} // only MS or SN-tagged particles eligible to have winds or SN in this routine
    } else { // stellar population type allowed here
        if(!is_galsf_stellar_candidate_type(pp[i].Type, All.ComovingIntegrationOn)) {return 0;} // stellar-candidate type (see proto.h)
    }
#endif
#else
    if(!is_galsf_stellar_candidate_type(pp[i].Type, All.ComovingIntegrationOn)) {return 0;} // stellar-candidate type (see proto.h)
#endif
    return pp[i].Mass > 0;
}

MECHFB_EVENTRATE_FUNCTION int mechfb_draw_events_core(long i, struct particle_data *pp, double diag[6])
{
    double dt = get_particle_feedback_timestep_in_physical(i, pp);
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    if(pp[i].Type == 5) {dt = pp[i].dt_since_last_gas_search;}
#endif
    if(dt<=0) {return 0;} // no time, no events
    double star_age = evaluate_stellar_age_Gyr_core(i, pp);
    if(star_age<=0) {return 0;} // unphysical age, no events
    // now use a calculation of mechanical event rates to determine where/when the events actually occur //
    int bad_age_bin = 0;
    diag[5]++;
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)
    double RSNe = mechanical_fb_calculate_eventrates(i, dt);
#else
    double RSNe = mechanical_fb_calculate_eventrates_core(i,dt,pp,&bad_age_bin);
#endif
    diag[1] += RSNe; diag[2] += RSNe * (pp[i].Mass*UNIT_MASS_IN_SOLAR) * (dt*UNIT_TIME_IN_MYR);
#ifdef GALSF_SFR_IMF_SAMPLING
    if(pp[i].Type<5) {if(pp[i].IMF_NumMassiveStars>0) {pp[i].IMF_NumMassiveStars=DMAX(0,pp[i].IMF_NumMassiveStars-pp[i].SNe_ThisTimeStep);}} // lose an O-star for every SNe //
#endif
    if(pp[i].SNe_ThisTimeStep>0) {diag[4]+=pp[i].SNe_ThisTimeStep; diag[3]++;}
    diag[0] += dt;
    return bad_age_bin;
}

/* Superset predicate of addFB_evaluate_active_check: returns 1 if particle i has any
 * non-zero mechanical-feedback event count this step (so returning 0 for all active
 * particles across all ranks certifies mechanical_fb_calc_toplevel has zero work). */
MECHFB_EVENTRATE_FUNCTION int mechfb_has_any_event_core(long i, const struct particle_data *pp)
{
    if(pp[i].Type <= 1) {return 0;}
    if(pp[i].SNe_ThisTimeStep > 0) {return 1;}
#if defined(GALSF_FB_FIRE_STELLAREVOLUTION) || defined(GALSF_RESOLVEDISM_MASS_RETURN_EVENTS)
    if(pp[i].MassReturn_ThisTimeStep > 0) {return 1;}
#ifdef GALSF_FB_FIRE_RPROCESS
    if(pp[i].RProcessEvent_ThisTimeStep > 0) {return 1;}
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    if(pp[i].AgeDeposition_ThisTimeStep > 0) {return 1;}
#endif
#endif
    return 0;
}
#endif /* GALSF_FB_MECHANICAL */
#endif /* (GALSF_FB_MECHANICAL || GALSF_FB_THERMAL) && MECHFB_EVENTRATES_TU */

#endif /* GRAVTREE_SOURCE_HOST_OWNER_TU || (GRAVTREE_SOURCE_DEVICE_TU && GRAVTREE_SOURCE_LAZY_SUPPORTED) */

#endif /* GALSF */

#endif /* STELLAR_EVOLUTION_FUNCTIONS_H */
