/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_rng.h"
#include "single_star_record.h"
#include "stellar_evolution_tables.h"
#include "single_star_luminosity_functions.h"
#include "stellar_solar_abundances.h"
#include "single_star_ejecta_composition.h"
#include "single_star_checks.h"
#ifdef GALSF_ISMDUSTCHEM_MODEL
#include "../solids/ism_dust_chemistry_functions.h"
#endif

/* Single-star source model for the shared mechanical feedback loop: IMF-sampled stars (single_star_record.h) take their
 * event times, ejecta, energies, yields and remnants from the stellar-evolution tables (stellar_evolution_tables.h).
 * The coupling is the mechanical feedback loop's: mode 0 = supernovae (pure thermal by default), mode 1 = mass return
 * (winds and AGB deaths, momentum-conserving).
 *   - winds (drawn mass >= 8 Msun, after the pre-main sequence): every star step returns the table's cumulative wind mass
 *     less what the star has returned (its birth mass less its mass), at the table wind speed, with the composition of the
 *     table since the last delivery; the last delivery age advances only when the mass coupled;
 *   - death: at the first star step past PMS time + table lifetime; the wind mass still owed up to the end of life leaves
 *     first, as a wind delivery, and the death follows on the next step; the star's mass at the death trigger is stored in
 *     the record (M_at_SN_trigger), and every pack of the event recomputes ejecta, energy and yields from it;
 *   - supernova classes (table remnant type): CCSN, ECSN, PPISN and PISN 1e51 erg; failed SN and direct BH no energy;
 *     ejecta and remnant are the table's fractions of the stored mass (stellar_death_ejecta);
 *   - white-dwarf remnants (AGB death): the same at 30 km/s, with the AGB element ejecta;
 *   - winds only with GALSF_RESOLVEDISM_WINDS; without it no winds are returned during the life and none are owed at the death:
 *     the star keeps its mass to the death, whose ejecta (supernova or AGB) add the table's cumulative wind of the whole life;
 *   - with GALSF_RESOLVEDISM_TYPE_IA a white dwarf explodes with the per-step hazard
 *     (t^-1 delay-time distribution normalised to the dead-progenitor fraction, keyed random number): the whole mass at
 *     1e51 erg with the table's Type Ia yields, no remnant;
 *   - after the loop the star keeps exactly the table remnant mass; the difference to what the loop removed (rounding
 *     of the weight sums) is booked in the event log. An event that found no neighbour weight stays pending and fires
 *     again next step (counted). */

#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)

/* luminosities of a living single star from the tables, at its current age (log age >= 2 during the pre-main sequence, as
   the reference implementation); a star whose death has happened emits nothing */
static int single_star_luminosity_age(int i, double *logM, double *logZ, double *log_age)
{
    if(P[i].StarIdx <= 0 || P[i].Mass <= 0) {return 0;}
    int s = single_star_slot(P[i].StarIdx);
#if defined(GALSF_FB_MECHANICAL)
    if(SingleStars.event_bits[s] & (SINGLE_STAR_EVENT_SN_DONE | SINGLE_STAR_EVENT_AGB_DONE)) {return 0;}
#endif
    *logM = log10(SingleStars.M_drawn[s]); *logZ = log10(DMAX(SingleStars.Z_birth[s], 1e-10));
    double age = single_star_age_yr(i);
    if(age > stellar_t_PMS(*logM, *logZ) + stellar_lifetime(*logM, *logZ)) {return 0;}
    *log_age = log10(DMAX(age - stellar_t_PMS(*logM, *logZ), 100.));
    return 1;
}

/* age [yr] from which single star i ionises: stars of at least 8 Msun, from the end of the pre-main sequence and of
   min(Kelvin-Helmholtz time 1.5e7 yr (M/Msun)^-2.1, free-fall time at the birth density), at most 1 Myr, as the reference
   implementation (no second delay when the birth density is unknown); -1 if it never does */
double single_star_ionizing_onset_yr(int i) {return single_star_ionizing_onset_yr_core(stellar_tables_host_view(), GALSF_RESOLVEDISM_RECORD_HOST_VIEW(), P, i);} /* single_star_luminosity_functions.h */

/* as single_star_luminosity_age, for the ionising band (from single_star_ionizing_onset_yr) */
static int single_star_ionizing_age(int i, double *logM, double *logZ, double *log_age)
{
#if defined(TEST_SINGLE_STARS_LUMINOSITY_PINNED) || defined(TEST_SINGLE_STARS_RADIATION_OFF)
    return 0; /* test only: no ionising photons */
#endif
    if(!single_star_luminosity_age(i, logM, logZ, log_age)) {return 0;}
    double t_on = single_star_ionizing_onset_yr(i);
    return (t_on >= 0 && single_star_age_yr(i) >= t_on);
}

/* ionising luminosity (> 13.6 eV) [erg/s] */
double single_star_ionizing_luminosity_cgs(int i)
{
    double logM, logZ, la;
    if(!single_star_ionizing_age(i, &logM, &logZ, &la)) {return 0;}
    return pow(10., stellar_log_L_ion_tot(logM, logZ, la));
}

/* ionising photon rate [1/s] */
double single_star_ionizing_photon_rate(int i)
{
    double logM, logZ, la;
    if(!single_star_ionizing_age(i, &logM, &logZ, &la)) {return 0;}
    return pow(10., stellar_log_Q_ion(logM, logZ, la));
}

#endif

#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM) && defined(GALSF_FB_MECHANICAL)

#define GALSF_RESOLVEDISM_WIND_MIN_MASS 8.0    /* drawn mass [Msun] above which winds are returned during the star's life */
#define GALSF_RESOLVEDISM_AGB_SPEED_KMS 30.0   /* planetary-nebula ejection speed */
#ifdef GALSF_RESOLVEDISM_TYPE_IA
#define IA_T_MIN_GYR 0.04     /* minimum delay [Gyr] */
#define IA_F_WD 0.76          /* mass fraction of the IMF in white-dwarf progenitors */
#define IA_DTD_NORM 2.93e-4   /* rate = IA_DTD_NORM / t per Msun formed */
static constexpr uint64_t SINGLE_STAR_IA_RNG_SALT = gizmo_loop_rng_salt("single_star_type_ia");
#endif

/* table element of each FIRE metal slot 1..10 (slot 0 = sum of all table metals C..Zn; H implicit) */
static const int single_star_fire_slot_elem[11] = {-1, ELEM_He, ELEM_C, ELEM_N, ELEM_O, ELEM_Ne, ELEM_Mg, ELEM_Si, ELEM_S, ELEM_Ca, ELEM_Fe};

enum single_star_event_kind {SSE_NONE = 0, SSE_SN = 1, SSE_AGB = 2, SSE_WIND = 3, SSE_IA = 4};

struct single_star_event {
    int kind, remnant_type;
    double M_trigger, M_rem, Mej, E, v_kms; /* [Msun], [Msun], [Msun], [erg], [km/s] */
    double log_age_to;                      /* winds: table age (log10 yr) the delivery reaches */
    double y[STBL_NELEM];                   /* element ejecta [Msun], sum = Mej */
#ifdef GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION
    double birth_clip;                      /* ejecta mass clipped from slots below zero by the birth-composition swap [Msun] */
#endif
};

#ifdef GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION
static double SingleStarCumulBirthClip = 0; /* cumulative ejecta mass clipped by the birth-composition swap on this rank [Msun] */
static void single_star_book_birth_clip(int i, int kind, double clip)
{
    if(!(clip > 0)) {return;}
    SingleStarCumulBirthClip += clip;
    printf("SINGLE_STAR EJECTA BIRTH CLIP: Task=%d ID=%llu kind=%d clipped=%.10e Msun cumul=%.10e Msun\n",
           ThisTask, (unsigned long long)P[i].ID, kind, clip, SingleStarCumulBirthClip);
}
#endif

static inline void single_star_logMZ(int s, double *logM, double *logZ)
{
    *logM = log10(SingleStars.M_drawn[s]);
    *logZ = log10(DMAX(SingleStars.Z_birth[s], 1e-10));
}

static inline double single_star_death_age_yr(double logM, double logZ) {return stellar_t_PMS(logM, logZ) + stellar_lifetime(logM, logZ);}

/* table age since the zero-age main sequence [yr] at stellar age age_yr; <= 0 means still pre-main-sequence */
static inline double single_star_table_age(double age_yr, double logM, double logZ)
{
#ifdef TEST_SINGLE_STARS_WIND_PINNED_RATE_AND_SPEED
    return age_yr; /* test only: the pinned wind runs from birth, no pre-main-sequence delay */
#endif
    return age_yr - stellar_t_PMS(logM, logZ);
}
static inline double single_star_log_table_age(double t) {return log10(DMAX(t, 100.));}

/* scale the element ejecta y[] to the total mass Mej */
static void single_star_scale(double *y, double Mej)
{
    double sum = 0; for(int k = 0; k < STBL_NELEM; k++) {sum += y[k];}
    double f = (sum > 0) ? Mej / sum : 0;
    for(int k = 0; k < STBL_NELEM; k++) {y[k] *= f;}
}

/* the table's cumulative wind mass [Msun] from birth to table age log_age */
double single_star_wind_cumulative(double logM, double logZ, double log_age)
{
    double y[STBL_NELEM], c = 0;
    stellar_elem_ej_wind_cumulative_all(logM, logZ, log_age, y);
    for(int k = 0; k < STBL_NELEM; k++) {c += y[k];}
    return c;
}

/* the wind mass [Msun] star i owes at table age la: the table's cumulative wind less what the star has returned, its birth mass
   less its mass now, so that the total returned follows the table whatever was skipped or merged in between; with the stochastic
   IMF the particle's mass is not the star's, and what it has returned is the table up to the last delivery */
static double single_star_wind_owed(int i, int s, double logM, double logZ, double la)
{
#ifdef TEST_SINGLE_STARS_WIND_PINNED_RATE_AND_SPEED /* test only: constant rate */
    double cum = All.TestFixedWindMdot * pow(10., la);
#else
    double cum = single_star_wind_cumulative(logM, logZ, la);
#endif
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
    double la_from = SingleStars.last_wind_log_age[s], returned = (la_from > 0) ? single_star_wind_cumulative(logM, logZ, la_from) : 0;
    (void) i;
#else
    double returned = single_star_birth_mass(s) - P[i].Mass * UNIT_MASS_IN_SOLAR;
#endif
    return DMAX(cum - returned, 0);
}

/* the wind speed [km/s] at table age la */
static double single_star_wind_speed(double logM, double logZ, double la)
{
#ifdef TEST_SINGLE_STARS_WIND_PINNED_RATE_AND_SPEED
    return DMAX(All.TestFixedWindVel, 10.); /* test only */
#endif
    return DMAX(stellar_v_wind(logM, logZ, la), 10.);
}

/* the wind delivery star i makes this step (mass and speed held in its record by single_star_eventrates): the composition of the
   cumulative table between the last delivery and now, or the surface composition where the table is flat */
static void single_star_wind_event(int i, int s, double logM, double logZ, struct single_star_event *ev)
{
    const double la = single_star_log_table_age(single_star_table_age(single_star_age_yr(i), logM, logZ)), la_from = SingleStars.last_wind_log_age[s];
    double sum = 0;
#ifndef TEST_SINGLE_STARS_WIND_PINNED_RATE_AND_SPEED
    double y_to[STBL_NELEM], y_from[STBL_NELEM];
    stellar_elem_ej_wind_cumulative_all(logM, logZ, la, y_to);
    stellar_elem_ej_wind_cumulative_all(logM, logZ, la_from, y_from);
    for(int k = 0; k < STBL_NELEM; k++) {ev->y[k] = y_to[k] - y_from[k]; sum += ev->y[k];}
#endif
    if(sum <= 0) {stellar_surface_abundance_all(logM, logZ, la, ev->y);}
    ev->Mej = SingleStars.wind_mass[s]; ev->v_kms = SingleStars.wind_speed[s]; ev->log_age_to = la;
    single_star_scale(ev->y, ev->Mej);
#ifdef GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION
    ev->birth_clip = single_star_ejecta_birth_composition(stellar_tables_host_view(), P[i].Metallicity, logZ, ev->y);
#endif
}

/* star i delivers dM [Msun] of wind this step, at the speed the table gives at la */
static void single_star_deliver_wind(int i, int s, double logM, double logZ, double la, double dM)
{
    SingleStars.wind_mass[s] = DMIN(dM, P[i].Mass * UNIT_MASS_IN_SOLAR); SingleStars.wind_speed[s] = single_star_wind_speed(logM, logZ, la);
    P[i].MassReturn_ThisTimeStep = SingleStars.wind_mass[s] / UNIT_MASS_IN_SOLAR / P[i].Mass;
}

/* the event of star i this step (the kind set by single_star_eventrates), all from the record and the tables */
static void single_star_event_of(int i, int kind, struct single_star_event *ev)
{
    int s = single_star_slot(P[i].StarIdx);
    double logM, logZ; single_star_logMZ(s, &logM, &logZ);
    memset(ev, 0, sizeof(*ev)); ev->kind = kind;
    ev->remnant_type = stellar_remnant_type(logM, logZ);
    if(kind == SSE_WIND) {single_star_wind_event(i, s, logM, logZ, ev); return;}
    ev->M_trigger = SingleStars.M_at_SN_trigger[s] * UNIT_MASS_IN_SOLAR;
    if(kind == SSE_IA) {
        ev->M_rem = 0; ev->E = 1.e51; ev->Mej = ev->M_trigger;
        for(int k = 0; k < STBL_NELEM; k++) {ev->y[k] = stellar_type_ia_yield(logZ, k);}
        single_star_scale(ev->y, ev->Mej);
        return;
    }
    if(kind == SSE_AGB) {
        ev->v_kms = GALSF_RESOLVEDISM_AGB_SPEED_KMS;
    } else {
        ev->E = 1.e51;
#ifdef RESOLVED_ISM_VARIABLE_SN_ENERGY /* Uli 2026-11-19: by default every explosion 1e51 erg */
        if(ev->remnant_type == REM_PISN) {ev->E = 1.e52;}
        if(ev->remnant_type == REM_ECSN) {ev->E = 5.e50;}
#endif
        if(ev->remnant_type == REM_FSN || ev->remnant_type == REM_DBH) {ev->E = 0;}
    }
    ev->M_rem = stellar_death_ejecta(logM, logZ, ev->M_trigger, ev->y);
    for(int k = 0; k < STBL_NELEM; k++) {ev->Mej += ev->y[k];}
#ifdef GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION
    ev->birth_clip = single_star_ejecta_birth_composition(stellar_tables_host_view(), P[i].Metallicity, logZ, ev->y);
#endif
}

static inline int single_star_kind_this_step(int i)
{
    int s = single_star_slot(P[i].StarIdx);
    if(P[i].SNe_ThisTimeStep > 0) {return (SingleStars.event_bits[s] & SINGLE_STAR_EVENT_AGB_DONE) ? SSE_IA : SSE_SN;}
    if(P[i].MassReturn_ThisTimeStep > 0) {return (SingleStars.M_at_SN_trigger[s] > 0) ? SSE_AGB : SSE_WIND;}
    return SSE_NONE;
}

/* largest timestep of a living single star [code], 0 (none) for a remnant: the death needs no step of its own */
double single_star_max_timestep(int p) {return SingleStars.event_bits[single_star_slot(P[p].StarIdx)] ? 0 : All.MaxStellarTimestep / UNIT_TIME_IN_YR;}

/* single-star branch of mechanical_fb_calculate_eventrates: sets SNe_ThisTimeStep (supernova, Type Ia) or
   MassReturn_ThisTimeStep (wind, AGB death; the fraction of the star's mass) */
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
/* stochastic IMF: the particle carries one drawn star; that star's own mass now [code]: the drawn mass less the winds it returned,
   a white dwarf the table remnant. The events scale to it, not to the particle's mass. */
static double single_star_stochastic_mass_now(int s, double logM, double logZ, int wd)
{
    if(wd) {return DMAX(stellar_remnant_mass(logM, logZ), 0) / UNIT_MASS_IN_SOLAR;}
    double la = SingleStars.last_wind_log_age[s], w = 0;
    if(la > 0) {
        double y[STBL_NELEM];
        stellar_elem_ej_wind_cumulative_all(logM, logZ, la, y);
        for(int k = 0; k < STBL_NELEM; k++) {w += DMAX(y[k], 0);}
    }
    return DMAX(SingleStars.M_drawn[s] - w, 0) / UNIT_MASS_IN_SOLAR;
}
#define GALSF_RESOLVEDISM_TRIGGER_MASS(i, s, logM, logZ, wd) single_star_stochastic_mass_now(s, logM, logZ, wd)
#else
#define GALSF_RESOLVEDISM_TRIGGER_MASS(i, s, logM, logZ, wd) (P[i].Mass)
#endif
static long long SingleStarStochasticClamps = 0;
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
#define GALSF_RESOLVEDISM_MASS_AFTER_DEATH(i, ev) (P[i].Mass) /* the carrier keeps what the ejecta left: no remnant reset */
#else
#define GALSF_RESOLVEDISM_MASS_AFTER_DEATH(i, ev) ((ev).M_rem / UNIT_MASS_IN_SOLAR)
#endif /* stochastic IMF: events whose ejecta exceeded the carrier particle's mass */

double single_star_eventrates(int i, double dt)
{
    int s = single_star_slot(P[i].StarIdx);
    P[i].SNe_ThisTimeStep = 0; P[i].MassReturn_ThisTimeStep = 0;
    uint8_t bits = SingleStars.event_bits[s];
    double logM, logZ; single_star_logMZ(s, &logM, &logZ);
    if(bits & SINGLE_STAR_EVENT_SN_DONE) {return 0;}
    if(bits & SINGLE_STAR_EVENT_AGB_DONE) { /* white dwarf */
#ifdef GALSF_RESOLVEDISM_TYPE_IA
        if(SingleStars.M_at_SN_trigger[s] > 0) {P[i].SNe_ThisTimeStep = 1; return 1;} /* pending */
        double t_Gyr = single_star_age_yr(i) * 1.e-9, dt_Gyr = dt * UNIT_TIME_IN_GYR;
        if(t_Gyr < IA_T_MIN_GYR || dt_Gyr <= 0) {return 0;}
        double p = (IA_DTD_NORM / t_Gyr) * SingleStars.M_drawn[s] * dt_Gyr * IA_F_WD / DMAX(stellar_ia_fdead(t_Gyr * 1.e9, logZ), 1.e-6);
#ifdef TEST_SINGLE_STARS_TYPE_IA_RATE_MULTIPLIER
        p *= (TEST_SINGLE_STARS_TYPE_IA_RATE_MULTIPLIER); /* test only */
#endif
        if(single_star_random_number(i, SINGLE_STAR_IA_RNG_SALT, (uint64_t)All.Ti_Current, 0) < p) {
            SingleStars.M_at_SN_trigger[s] = GALSF_RESOLVEDISM_TRIGGER_MASS(i, s, logM, logZ, 1); P[i].SNe_ThisTimeStep = 1; return 1;
        }
#endif
        return 0;
    }
    int is_wd = (stellar_remnant_type(logM, logZ) == REM_WD);
    if(SingleStars.M_at_SN_trigger[s] > 0) { /* a death that did not couple yet */
        if(is_wd) {P[i].MassReturn_ThisTimeStep = 1;} else {P[i].SNe_ThisTimeStep = 1;}
        return 1;
    }
    double age = single_star_age_yr(i), age_end = single_star_death_age_yr(logM, logZ);
    if(age <= 0) {return 0;} /* born this step */
    double t_end = age_end; /* stellar age at the end of its life */
    int dead = (age > age_end);
#ifdef TEST_SINGLE_STARS_SN_AT_FORCED_TIMES
    if(All.TestSNTime0 > 0 && P[i].ID >= 1 && P[i].ID <= (MyIDType)DMAX(All.TestNumStars, 1) && P[i].ID_generation == 0) { /* test only: the winds of its whole life are owed at the death */
        dead = (All.Time >= All.TestSNTime0 + ((double)P[i].ID - 1.) * All.TestSNSpacing);}
#endif
#ifdef GALSF_RESOLVEDISM_INSTANT_SN
    if(All.Time < All.TimeInstantSN && SingleStars.M_drawn[s] >= 8.0) {dead = 1; t_end = 0;} /* stars of 8 Msun and up explode at once, with no winds owed */
#endif
#ifdef GALSF_RESOLVEDISM_WINDS
    const int winds = 1;
#else
    const int winds = 0; /* the star keeps its mass until it dies, and its death ejecta carry the lifetime winds (stellar_death_ejecta) */
#endif
    if(!dead) {
        double t = single_star_table_age(DMIN(age, age_end), logM, logZ), la = single_star_log_table_age(t), dM_min = 1.e-10;
        if(!winds || SingleStars.M_drawn[s] < GALSF_RESOLVEDISM_WIND_MIN_MASS || t <= 0) {return 0;}
#ifndef GALSF_RESOLVEDISM_WINDS_CONTINUOUS
        dM_min = DMIN(0.01 + 0.19 * (SingleStars.M_drawn[s] - GALSF_RESOLVEDISM_WIND_MIN_MASS) / 342., 0.2) * SingleStars.M_drawn[s]; /* hold it until the mass owed is 1% (8 Msun) to 20% of the drawn mass */
#endif
        double dM = single_star_wind_owed(i, s, logM, logZ, la);
        if(dM > dM_min) {single_star_deliver_wind(i, s, logM, logZ, la, dM);}
        return 0;
    }
    if(winds) { /* the winds still owed at the end of life leave first, as a wind delivery of any mass of star; the death follows on the next step,
         and at once if two deliveries in a row found no gas */
        double t = single_star_table_age(t_end, logM, logZ), la = single_star_log_table_age(t), dM = (t > 0) ? single_star_wind_owed(i, s, logM, logZ, la) : 0;
        if(dM > 1.e-6 && SingleStars.no_deposit_count[s] < 2) {single_star_deliver_wind(i, s, logM, logZ, la, dM); return 0;}
    }
    SingleStars.M_at_SN_trigger[s] = GALSF_RESOLVEDISM_TRIGGER_MASS(i, s, logM, logZ, 0); /* death: store the mass for every pack of the event (the particle's, or with the stochastic IMF the drawn star's) */
    if(is_wd) {P[i].MassReturn_ThisTimeStep = 1;} else {P[i].SNe_ThisTimeStep = 1;}
    return 1;
}

#ifdef INPUT_READ_STELLA_STARS
/* 1 if single star i of the initial conditions is alive (no event bits) but older than its table death age (t_PMS + lifetime) */
int single_star_ic_past_death(int i)
{
    int s = single_star_slot(P[i].StarIdx);
    double logM, logZ; single_star_logMZ(s, &logM, &logZ);
    return (SingleStars.event_bits[s] == 0 && single_star_age_yr(i) > single_star_death_age_yr(logM, logZ));
}

/* wind state of single star i read from initial conditions that do not hold it (NaN: dataset absent, read_ic.cc): no wind is owed at the
   start. A living star with winds has returned the table's cumulative wind up to its present table age, the same reset as a merger
   product (single_star_mergers.cc), so its first delivery is the table's wind from that age on; otherwise none returned (0 = M_drawn).
   A living star with winds and an age > 0 whose ICs give 0 (or less) for either field is put back on its track the same way (Uli,
   2026-12-05): *repaired is set to 1 then. An age-0 star with 0 is on its track already.
   Returns, for a living star with winds whose SingleStarBirthMass was read and kept, |that (0 = M_drawn) - (mass + table wind up to
   its last wind age)| in Msun, for read_ic's warning; else -1. */
double single_star_ic_wind_state(int i, int *repaired)
{
    int s = single_star_slot(P[i].StarIdx);
    double la = 0, M_birth = 0, d = -1;
    int unset_la = isnan(SingleStars.last_wind_log_age[s]), unset_Mb = isnan(SingleStars.M_birth[s]);
    *repaired = 0;
#ifdef GALSF_RESOLVEDISM_WINDS
    if(SingleStars.event_bits[s] == 0) {
        if(single_star_age_yr(i) > 0) { /* present values of 0 or below: off the track */
            if(!unset_la && SingleStars.last_wind_log_age[s] <= 0) {unset_la = 1; *repaired = 1;}
            if(!unset_Mb && SingleStars.M_birth[s] <= 0) {unset_Mb = 1; *repaired = 1;}
        }
        double logM, logZ; single_star_logMZ(s, &logM, &logZ);
        double t = single_star_table_age(DMIN(single_star_age_yr(i), single_star_death_age_yr(logM, logZ)), logM, logZ);
        la = (t > 0) ? single_star_log_table_age(t) : 0;
        double la_now = unset_la ? la : SingleStars.last_wind_log_age[s];
        M_birth = P[i].Mass * UNIT_MASS_IN_SOLAR + ((la_now > 0) ? single_star_wind_cumulative(logM, logZ, la_now) : 0);
        if(!unset_Mb) {d = fabs(((SingleStars.M_birth[s] > 0) ? SingleStars.M_birth[s] : SingleStars.M_drawn[s]) - M_birth);}
    }
#endif
    if(unset_la) {SingleStars.last_wind_log_age[s] = la;}
    if(unset_Mb) {SingleStars.M_birth[s] = M_birth;}
    return d;
}
#endif

#if defined(GALSF_ISMDUSTCHEM_MODEL) && (NUM_LIVE_ELEMENT_SPECIES >= 10)
/* dust condensed in the event's ejecta (Choban+22 efficiencies), in the species of
   GALSF_ISMDUSTCHEM_MODEL: SN carbon 0.15 of C, silicate 3.5e-4 and iron 1e-3 of the key element; Type Ia iron 5e-3;
   AGB deaths and slow winds (< 100 km/s) by C/O: carbon = C not in CO, else silicate 0.8 with the O not in CO */
static void single_star_dust_yields(const struct single_star_event *ev, double *yields)
{
#if defined(GALSF_ISMDUSTCHEM_HU_MODEL) && !defined(GALSF_ISMDUSTCHEM_HU_SN_EJECTA_CONDENSATION)
    if(ev->kind == SSE_SN || ev->kind == SSE_IA) {return;} /* Hu+23: no supernova dust */
#endif
    double y[NUM_ISMDUSTCHEM_ELEMENTS], species[NUM_ISMDUSTCHEM_SPECIES] = {0}, dust[NUM_ISMDUSTCHEM_ELEMENTS] = {0}, f_sil = 0, f_c = 0, f_fe = 0, carb = -1;
    for(int k = 0; k < NUM_ISMDUSTCHEM_ELEMENTS; k++) {y[k] = yields[k];} /* FIRE slots, fractions of the ejecta */
    if(ev->kind == SSE_SN) {f_c = 0.15; f_sil = 3.5e-4; f_fe = 1.e-3;}
    else if(ev->kind == SSE_IA) {f_fe = 5.e-3;}
    else if(ev->kind == SSE_AGB || ev->v_kms < 100.) {
        if(y[2] / 12. > y[4] / 16.) {carb = DMAX(y[2] - 0.75 * y[4], 0);}
        else {f_sil = 0.8; y[4] = DMAX(y[4] - 4. / 3. * y[2], 0) / 0.8;}
    }
    for(int k = 0; k < NUM_ISMDUSTCHEM_SPECIES; k++) {
        int s = All.ISMDustChem_TrackedSpeciesIDTable[k], key; double n_key, m_key, w, rho_bulk;
        if(s == All.ISMDustChem_Carb_Index && carb >= 0) {species[k] = carb; continue;}
        double f = (s == All.ISMDustChem_Sil_Index) ? f_sil : (s == All.ISMDustChem_Carb_Index) ? f_c : (s == All.ISMDustChem_FreeIron_Index) ? f_fe : 0;
        if(f <= 0) {continue;}
        ISMDustChem_get_species_key_elem(s, y, &key, &n_key, &m_key);
        if(key < 0) {continue;}
        ISMDustChem_get_species_properties(s, &w, &rho_bulk);
        species[k] = f * y[key] * w / (n_key * m_key);
    }
    ISMDustChem_get_elem_yields_from_species_yields(dust, species);
    for(int k = 0; k < NUM_ISMDUSTCHEM_ELEMENTS; k++) {yields[ISMDUSTCHEM_DUST_METAL_OFFSET_IN_METALLICITY + k] = dust[k];}
    for(int k = 0; k < NUM_ISMDUSTCHEM_SOURCES; k++) {yields[ISMDUSTCHEM_DUST_SOURCE_OFFSET_IN_METALLICITY + k] = 0;}
    yields[ISMDUSTCHEM_DUST_SOURCE_OFFSET_IN_METALLICITY + ((ev->kind == SSE_IA) ? 1 : (ev->kind == SSE_SN) ? 2 : 3)] = dust[0]; /* 1 Type Ia, 2 SN, 3 AGB */
    for(int k = 0; k < NUM_ISMDUSTCHEM_SPECIES; k++) {yields[ISMDUSTCHEM_DUST_SPECIES_OFFSET_IN_METALLICITY + k] = species[k];}
}
#endif

#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
/* origin-label slots 4.. of star i's ejecta, per unit ejecta mass, from the labels the star inherited from its birth gas (its own
   Metallicity label slots, mass-weighted over its donor cells) and the ejecta's metal fraction yields[0]: birth metals come back
   unprocessed up to the birth Z and keep their fresh-yield labels; metals above it are fresh yields of this channel (ch: 0 SN,
   1 AGB, 2 winds, 3 Type Ia); all ejecta have been inside this star once, and the star's own recycled fractions move up one
   generation */
static void single_star_origin_ejecta_slots(int i, int ch, double *yields)
{
    const MyFloat *star = &P[i].Metallicity[GALSF_RESOLVEDISM_METAL_ORIGIN_OFFSET];
    double *e = &yields[GALSF_RESOLVEDISM_METAL_ORIGIN_OFFSET];
    const double z_birth = P[i].Metallicity[0], z_ej = yields[0]; /* a star's metallicity is its birth gas's */
    const double ret = DMIN(z_ej, z_birth), fresh = DMAX(z_ej - ret, 0), s = (z_birth > 0) ? ret / z_birth : 0;
    for(int c = 0; c < 4; c++) {e[4 + c] = s * star[4 + c] + ((c == ch) ? fresh : 0);}
    e[8] = 1;
    for(int g = 1; g < STELLA_RECYCLING_GENERATIONS; g++) {e[8 + g] = star[8 + g - 1];}
}
#endif

#ifdef GALSF_RESOLVEDISM_SN_SPAWN
static int ssfb_making_ejecta_cell = 0;
/* a supernova with too little gas in the kernel: the ejecta become a new cell, not a deposit */
static int single_star_sn_needs_ejecta_cell(int i, const struct single_star_event *ev)
{
    return !ssfb_making_ejecta_cell && ev->kind == SSE_SN && ev->E > 0 && ev->Mej > 0
        && P[i].Area_weighted_sum[AREA_WEIGHTED_SUM_KERNEL_GAS] * UNIT_MASS_IN_SOLAR < (double)(GALSF_RESOLVEDISM_SN_SPAWN) * ev->Mej;
}
#endif

/* single-star branch of particle2in_addFB_fromstars: the event's ejecta mass, ejecta speed and yields */
void single_star_particle2in(struct addFB_evaluate_data_in_ *in, int i, int fb_loop_iteration)
{
    in->Msne = 0; in->SNe_v_ejecta = 0;
    int kind = single_star_kind_this_step(i);
    if(kind == SSE_NONE || fb_loop_iteration != ((kind == SSE_SN || kind == SSE_IA) ? 0 : 1)) {return;}
    struct single_star_event ev; single_star_event_of(i, kind, &ev);
    if(ev.Mej <= 0) {return;}
#ifdef GALSF_RESOLVEDISM_SN_SPAWN
    if(single_star_sn_needs_ejecta_cell(i, &ev)) {return;}
#endif
    in->Msne = ev.Mej / UNIT_MASS_IN_SOLAR;
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
    if(in->Msne > P[i].Mass) { /* the carrier gives at most what it has: counted, the ledger books what left it */
        SingleStarStochasticClamps++;
        printf("SINGLE_STAR STOCHASTIC_IMF CLAMP: ID=%llu ejecta %g Msun > carrier %g Msun (rank clamps %lld)\n", (unsigned long long)P[i].ID, ev.Mej, P[i].Mass * UNIT_MASS_IN_SOLAR, SingleStarStochasticClamps);
        in->Msne = P[i].Mass;
    }
#endif
    in->SNe_v_ejecta = (ev.E > 0) ? sqrt(2. * (ev.E / UNIT_ENERGY_IN_CGS) / in->Msne) : ev.v_kms / UNIT_VEL_IN_KMS;
#ifdef METALS
    double z = 0; for(int k = ELEM_C; k < STBL_NELEM; k++) {z += ev.y[k];}
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {in->yields[k] = 0;} /* other slots (tracers) are only diluted */
    in->yields[0] = z / ev.Mej;
#if (NUM_LIVE_ELEMENT_SPECIES >= 10)
    for(int k = 1; k <= 10; k++) {in->yields[k] = ev.y[single_star_fire_slot_elem[k]] / ev.Mej;}
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    for(int k = 0; k < STELLAR_EXTRA_NELEM; k++) {in->yields[METALS_EXTRA_PASSIVE_SPECIES_OFFSET + k] = ev.y[stellar_extra_slot_elem[k]] / ev.Mej;}
#endif
#ifdef GALSF_RESOLVEDISM_METAL_ORIGIN_TRACERS
    in->yields[GALSF_RESOLVEDISM_METAL_ORIGIN_OFFSET + kind - SSE_SN] = in->yields[0]; /* the event's metals in its source slot: SN, AGB, winds, Type Ia */
#endif
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
    single_star_origin_ejecta_slots(i, kind - SSE_SN, in->yields);
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (NUM_LIVE_ELEMENT_SPECIES >= 10)
    single_star_dust_yields(&ev, in->yields);
#endif
#endif
}

/* the ejecta mass [code] of star i's event this step, 0 if none: the feedback loop's weighting pass needs it */
double single_star_ejecta_mass_this_step(int i)
{
    int kind = (P[i].StarIdx > 0) ? single_star_kind_this_step(i) : SSE_NONE;
    if(kind == SSE_NONE) {return 0;}
    struct single_star_event ev; single_star_event_of(i, kind, &ev);
    return DMAX(ev.Mej, 0) / UNIT_MASS_IN_SOLAR;
}

#ifdef GALSF_RESOLVEDISM_IA_COMPANION_SHARE
/* Type Ia (stella_dev 579e0bf93, STL-180): the event is the table's M_Ch of Ia matter, the white dwarf's M_WD plus M_Ch - M_WD of
   receiver gas turned into Ia composition in place, spread with the ejecta's own weights; returns M_Ch - M_WD [code mass] */
double single_star_ia_convert_mass(int i, int fb_loop_iteration)
{
    if(fb_loop_iteration != 0 || single_star_kind_this_step(i) != SSE_IA) {return 0;}
    int s = single_star_slot(P[i].StarIdx);
    double logM, logZ; single_star_logMZ(s, &logM, &logZ);
    struct single_star_event ev; single_star_event_of(i, SSE_IA, &ev);
    double M_ch = 0; for(int k = 0; k < STBL_NELEM; k++) {M_ch += stellar_type_ia_yield(logZ, k);}
    double dM = DMAX(M_ch - ev.Mej, 0) / UNIT_MASS_IN_SOLAR, M_kernel = P[i].Area_weighted_sum[AREA_WEIGHTED_SUM_KERNEL_GAS];
    if(dM <= 0 || M_kernel <= 0) {return 0;}
    if(dM > M_kernel) {printf("SINGLE_STAR TYPE_IA: ID=%llu kernel gas %g Msun < companion share %g Msun: receivers clamp at their mass\n", (unsigned long long)P[i].ID, M_kernel * UNIT_MASS_IN_SOLAR, dM * UNIT_MASS_IN_SOLAR);}
    return dM;
}

/* cumulative Ia conversion per metal slot (this rank): what the in-place conversion added minus removed, also inside the feedback
   deposits; ledger row MZ_ia_conversion closes MZ_fb_to_gas = MZ_single_star_ejecta + MZ_ia_conversion */
static long double SingleStarIaConv[NUM_METAL_SPECIES];
static long long SingleStarIaConvClamped;
void single_star_ia_conversion_book(const double *dmz, int n_clamped)
{
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {SingleStarIaConv[k] += dmz[k];}
    SingleStarIaConvClamped += n_clamped;
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
    ledger_add(LEDGER_MZ_IA_CONVERSION, dmz[0]);
#endif
}
/* at every snapshot, collective: rank 0 appends time, clamped receivers and the cumulative per-slot conversion [Msun] to
   ia_conversion_slots.txt (counts since this start) */
void single_star_ia_conversion_output(void)
{
    long double loc[NUM_METAL_SPECIES + 1], glob[NUM_METAL_SPECIES + 1];
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {loc[k] = SingleStarIaConv[k];}
    loc[NUM_METAL_SPECIES] = (long double) SingleStarIaConvClamped;
    MPI_Reduce(loc, glob, NUM_METAL_SPECIES + 1, MPI_LONG_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask != 0) {return;}
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%sia_conversion_slots.txt", All.OutputDir);
    FILE *fd = fopen(buf, "a"); if(!fd) {return;}
    if(ftell(fd) == 0) {fprintf(fd, "# time n_clamped_receivers then per metal slot the cumulative Ia conversion (added - removed) [Msun]\n");}
    fprintf(fd, "%.17g %lld", All.Time, (long long) glob[NUM_METAL_SPECIES]);
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {fprintf(fd, " %.17Lg", glob[k] * (long double) UNIT_MASS_IN_SOLAR);}
    fprintf(fd, "\n"); fclose(fd);
}
#endif

#ifdef TEST_GAS_ENERGY_LEDGER_OUTPUT
/* Metallicity slot holding table element k (-1: H, which has no slot) */
int ledger_met_slot(int k)
{
    for(int s = 1; s <= 10; s++) {if(single_star_fire_slot_elem[s] == k) {return s;}}
    for(int e = 0; e < STELLAR_EXTRA_NELEM; e++) {if(stellar_extra_slot_elem[e] == k) {return METALS_EXTRA_PASSIVE_SPECIES_OFFSET + e;}}
    return -1;
}
#endif

/* event log rows, gathered and written by rank 0 in the step of the event:
   time ID kind remnant_type M_drawn M_trigger M_ejecta M_remnant E[erg] M_Z_ejecta mass_residual no_deposit_steps */
#define SSFB_LOG_COLS 12
static std::vector<double> ssfb_rows;
static FILE *FdSingleStarEvents = NULL;
static std::vector<double> ssfb_mass_before; /* star masses before the loop, by position in the active list */
static int ssfb_log_rows_any = 1; /* from the feedback loop's source reduction: some rank may write an event row */

/* local, before the feedback loop: a death or Type Ia among the active stars, or rows not yet written */
int single_star_feedback_log_rows_local(void)
{
    if(!ssfb_rows.empty()) {return 1;}
    for(int i : ActiveParticleList) {
        if(P[i].Type <= 1 || P[i].StarIdx <= 0) {continue;}
        int kind = single_star_kind_this_step(i);
        if(kind != SSE_NONE && kind != SSE_WIND) {return 1;}
    }
    return 0;
}
void single_star_feedback_set_log_rows(int any) {ssfb_log_rows_any = any;}

/* collective, from the feedback loop's active steps only (one integer reduction); gathers only if a row exists */
static void single_star_events_flush(void)
{
    int n = (int) ssfb_rows.size(), n_any = 0, tot = 0;
    MPI_Allreduce(&n, &n_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(n_any == 0) {return;}
    std::vector<int> counts(NTask), displs(NTask);
    MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {for(int t = 0; t < NTask; t++) {displs[t] = tot; tot += counts[t];}}
    std::vector<double> all(DMAX(tot, 1));
    MPI_Gatherv(ssfb_rows.data(), n, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    ssfb_rows.clear();
    if(ThisTask != 0 || tot == 0) {return;}
    if(!FdSingleStarEvents) {
        char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
        snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s%s", All.OutputDir, "single_star_events.txt");
        FdSingleStarEvents = fopen(buf, (RestartFlag == 0) ? "w" : "a");
        if(FdSingleStarEvents && RestartFlag == 0) {fprintf(FdSingleStarEvents, "# time ID kind(1=SN,2=AGB,3=wind,4=Ia) remnant_type M_drawn[Msun] M_trigger[Msun] M_ejecta[Msun] M_remnant[Msun] E[erg] M_Z_ejecta[Msun] mass_residual[Msun] no_deposit_steps\n");}
    }
    if(!FdSingleStarEvents) {return;}
    for(int r = 0; r < tot / SSFB_LOG_COLS; r++) {
        const double *x = &all[SSFB_LOG_COLS * r];
        fprintf(FdSingleStarEvents, "%.16g %llu %d %d %.17g %.17g %.17g %.17g %.6e %.17g %.6e %d\n", x[0], (unsigned long long)x[1], (int)x[2], (int)x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], (int)x[11]);
    }
    fflush(FdSingleStarEvents);
}

#ifdef GALSF_RESOLVEDISM_EVENT_LOGS
/* the log row of star i's event; removed = mass the loop took [Msun]; status as in SNinfo.txt */
static void single_star_log(int i, int s, const struct single_star_event *ev, double removed, int status)
{
    struct single_star_log_row r; memset(&r, 0, sizeof(r));
    double logM, logZ, z = 0; single_star_logMZ(s, &logM, &logZ);
    for(int k = ELEM_C; k < STBL_NELEM; k++) {z += ev->y[k];}
    r.t = All.Time; for(int k = 0; k < 3; k++) {r.x[k] = P[i].Pos[k];}
    r.u = SingleStars.u_ambient[s]; r.rho = P[i].DensityAroundParticle; r.mstar = SingleStars.M_drawn[s]; r.id = P[i].ID; r.timebin = P[i].TimeBin; r.status = status;
    if(ev->kind == SSE_WIND) { /* a delivery: dM, its momentum and metals */
        r.file = 2; r.mej = removed; r.E = removed * SOLAR_MASS_CGS * ev->v_kms * 1.e5; r.zej = (ev->Mej > 0) ? z * removed / ev->Mej : 0;
        single_star_event_log_push(&r);
        return;
    }
    if(status != 2) {r.mej = ev->Mej; r.zej = z; r.C = ev->y[ELEM_C]; r.O = ev->y[ELEM_O]; r.Si = ev->y[ELEM_Si]; r.Fe = ev->y[ELEM_Fe]; r.E = ev->E;}
    r.age = single_star_age_yr(i); r.file = (ev->kind == SSE_AGB) ? 1 : 0;
    { /* gas around the star at this step, birth density, birth density held at the birth comoving value */
        const double nH_per_rho = HYDROGEN_MASSFRAC * UNIT_DENSITY_IN_CGS / PROTONMASS_CGS;
        r.nH = P[i].DensityAroundParticle * All.cf_a3inv * nH_per_rho;
        r.T = SingleStars.u_ambient[s] * UNIT_SPECEGY_IN_CGS * (GAMMA_DEFAULT - 1.) * 1.22 * PROTONMASS_CGS / BOLTZMANN_CGS; /* neutral, mu = 1.22 */
        r.h_pc = P[i].KernelRadius * All.cf_atime * UNIT_LENGTH_IN_PC; r.nngb = P[i].NumNgb;
        r.nH_birth = SingleStars.rho_birth[s] * nH_per_rho;
        const double af = (All.ComovingIntegrationOn && P[i].StellarAge > 0) ? P[i].StellarAge / All.Time : 1.;
        r.nH_stale = r.nH_birth * af * af * af;
    }
    r.remnant = (ev->kind == SSE_IA) ? 7 : ev->remnant_type;
    r.life = (ev->kind == SSE_IA) ? 0 : single_star_death_age_yr(logM, logZ);
    single_star_event_log_push(&r);
}
#endif

/* class of the star's event this step, in the order the classes are applied where events share receivers:
   1 AGB death, 2 wind, 3 supernova or Type Ia; 0 = no single-star event */
int single_star_event_class(int i)
{
    if(P[i].Type <= 1 || P[i].StarIdx <= 0) {return 0;}
    int kind = single_star_kind_this_step(i);
    return (kind == SSE_AGB) ? 1 : (kind == SSE_WIND) ? 2 : (kind == SSE_SN || kind == SSE_IA) ? 3 : 0;
}

/* one event of the step, as every rank sees it when rounds are needed */
struct ssfb_round_event {unsigned long long key[3]; double pos[3], h, t_since; int cls, task, slot, round;};

/* THE order of events that share receivers: the class (AGB deaths, winds, supernovae and Type Ia), then the earlier
   death first (the time since the star passed the end of its table life; 0 for winds and Type Ia, which have no
   time inside the step), then the star's identity (ID, child number, generation) */
static bool ssfb_event_before(const ssfb_round_event &a, const ssfb_round_event &b)
{
    if(a.cls != b.cls) {return a.cls < b.cls;}
    if(a.t_since != b.t_since) {return a.t_since > b.t_since;}
    for(int k = 0; k < 3; k++) {if(a.key[k] != b.key[k]) {return a.key[k] < b.key[k];}}
    return false;
}

/* whether two events can deposit into the same cell: their kernels intersect, each taken at the size the
   no-gas retries can grow it to (1.4^3) */
static int ssfb_events_share_receivers(const ssfb_round_event &a, const ssfb_round_event &b)
{
#if defined(GALSF_FB_MECHANICAL_MASS_KERNEL_WEIGHTS) || defined(GALSF_FB_MECHANICAL_HEALPIX_WEIGHTS) /* receivers lie in the source's own kernel */
    double dx = a.pos[0] - b.pos[0], dy = a.pos[1] - b.pos[1], dz = a.pos[2] - b.pos[2], reach = 1.4 * 1.4 * 1.4 * (a.h + b.h);
    NEAREST_XYZ(dx,dy,dz,1);
    return (dx*dx + dy*dy + dz*dz < reach * reach);
#else
    (void) a; (void) b; return 1; /* face-area weights also reach cells whose own kernel holds the source */
#endif
}

/* The rounds of this step's events (all ranks; called only on a step with a death and another event): events that
   share receivers are applied one after the other in the order of ssfb_event_before, each on the gas the earlier ones
   left; winds do not wait for winds; events with disjoint receivers share a round. round_of[a] is the round of
   list[a]; returns the number of rounds. Memory: the step's events, on every rank, for the duration of the call. */
int single_star_feedback_rounds(const int *list, int n, int *round_of)
{
    std::vector<ssfb_round_event> mine;
    for(int a = 0; a < n; a++) {
        int i = list[a], cls = single_star_event_class(i); round_of[a] = 0;
        if(cls == 0) {continue;}
        ssfb_round_event e; memset(&e, 0, sizeof(e));
        e.key[0] = (unsigned long long)P[i].ID; e.key[1] = (unsigned long long)P[i].ID_child_number; e.key[2] = (unsigned long long)P[i].ID_generation;
        for(int k = 0; k < 3; k++) {e.pos[k] = P[i].Pos[k];}
        e.h = P[i].KernelRadius; e.cls = cls; e.task = ThisTask; e.slot = a;
        if(single_star_kind_this_step(i) != SSE_IA && cls != 2) {
            double logM, logZ; single_star_logMZ(single_star_slot(P[i].StarIdx), &logM, &logZ);
            e.t_since = DMAX(single_star_age_yr(i) - single_star_death_age_yr(logM, logZ), 0);
        }
        mine.push_back(e);
    }
    std::vector<int> counts(NTask), offsets(NTask);
    int n_mine = (int)(mine.size() * sizeof(ssfb_round_event)), n_all = 0;
    MPI_Allgather(&n_mine, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(int t = 0; t < NTask; t++) {offsets[t] = n_all; n_all += counts[t];}
    std::vector<ssfb_round_event> all(n_all / sizeof(ssfb_round_event) + 1);
    MPI_Allgatherv(mine.data(), n_mine, MPI_BYTE, all.data(), counts.data(), offsets.data(), MPI_BYTE, MPI_COMM_WORLD);
    all.resize(n_all / sizeof(ssfb_round_event));
    std::sort(all.begin(), all.end(), ssfb_event_before);
    std::vector<int> deaths; int n_rounds = 1; /* deaths so far in the order; a wind is compared with these only */
    for(size_t e = 0; e < all.size(); e++) {
        int r = 0;
        if(all[e].cls == 2) {for(int d : deaths) {if(ssfb_events_share_receivers(all[e], all[d])) {r = IMAX(r, all[d].round + 1);}}}
        else {for(size_t f = 0; f < e; f++) {if(ssfb_events_share_receivers(all[e], all[f])) {r = IMAX(r, all[f].round + 1);}}
              deaths.push_back((int)e);}
        all[e].round = r; n_rounds = IMAX(n_rounds, r + 1);
        if(all[e].task == ThisTask) {round_of[all[e].slot] = r;}
    }
    return n_rounds;
}

/* before the feedback loop: the masses of the sources */
void single_star_feedback_prepare(const int *list, int n)
{
    ssfb_mass_before.resize(n > 0 ? n : 1);
    for(int a = 0; a < n; a++) {ssfb_mass_before[a] = P[list[a]].Mass;}
}

/* the stars of the list whose event this step coupled nothing so far (the list given to single_star_feedback_prepare) */
int single_star_feedback_uncoupled(const int *list, int n, int *out)
{
    int m = 0;
    for(int a = 0; a < n; a++) {
        int i = list[a];
        if(P[i].StarIdx <= 0) {continue;}
        int kind = single_star_kind_this_step(i);
        if(kind == SSE_NONE) {continue;}
        struct single_star_event ev; single_star_event_of(i, kind, &ev);
#ifdef GALSF_RESOLVEDISM_SN_SPAWN
        if(single_star_sn_needs_ejecta_cell(i, &ev)) {continue;} /* its ejecta become a new cell: no kernel growth */
#endif
        if(ev.Mej > 0 && P[i].Mass >= ssfb_mass_before[a]) {out[m++] = i;}
    }
    return m;
}

/* after the feedback loop (all ranks): a death that coupled leaves exactly the table remnant; a wind that coupled
   advances the last delivery age; an event that found no neighbour weight stays pending */
void single_star_feedback_finalize(const int *list, int n)
{
    for(int a = 0; a < n; a++) {
        int i = list[a];
        if(P[i].StarIdx <= 0) {continue;}
        int kind = single_star_kind_this_step(i);
        if(kind == SSE_NONE) {continue;}
        int s = single_star_slot(P[i].StarIdx);
        struct single_star_event ev; single_star_event_of(i, kind, &ev);
#ifdef GALSF_RESOLVEDISM_SN_SPAWN
        if(single_star_sn_needs_ejecta_cell(i, &ev)) { /* waits for the merge/split point: SN_DONE with M_at_SN_trigger kept */
            SingleStars.event_bits[s] |= SINGLE_STAR_EVENT_SN_DONE; P[i].SNe_ThisTimeStep = 0;
            continue;
        }
#endif
        double removed = (ssfb_mass_before[a] - P[i].Mass) * UNIT_MASS_IN_SOLAR;
        if(ev.Mej > 0 && removed <= 0) { /* nothing coupled: try again next step */
#ifdef GALSF_RESOLVEDISM_EVENT_LOGS
            if(kind != SSE_WIND) {single_star_log(i, s, &ev, 0, 2);}
#endif
            if(SingleStars.no_deposit_count[s] < UINT16_MAX) {SingleStars.no_deposit_count[s]++;}
            continue;
        }
        double z = 0; for(int k = ELEM_C; k < STBL_NELEM; k++) {z += ev.y[k];}
#ifdef GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION
        single_star_book_birth_clip(i, kind, ev.birth_clip);
#endif
#ifdef TEST_SINGLE_STARS_PRINT_INVARIANT_CHECKS
        if(ev.Mej > 0) { /* a booked event left the star; trace of its table ejecta and the slot yields it sent */
            GALSF_RESOLVEDISM_CHECK("fb_booked_deposited", removed >= (1 - 1.0e-6) * ev.Mej, "kind=%d ID=%llu M_ejecta=%g removed=%g", kind, (unsigned long long)P[i].ID, ev.Mej, removed);
            GALSF_RESOLVEDISM_CHECK_RAN("fb_booked_deposited", 1);
            struct addFB_evaluate_data_in_ tr; memset(&tr, 0, sizeof(tr)); single_star_particle2in(&tr, i, (kind == SSE_SN || kind == SSE_IA) ? 0 : 1);
            const char *ch[5] = {"", "SN", "AGB", "wind", "Ia"};
            printf("SINGLE_STAR_YIELDS ch=%s ID=%llu t=%.17g table", ch[kind], (unsigned long long)P[i].ID, All.Time);
            for(int k = 0; k < STBL_NELEM; k++) {printf(" %.17g", ev.y[k]);}
#ifdef METALS
            printf(" slots"); for(int k = 0; k < NUM_METAL_SPECIES; k++) {printf(" %.17g", (double)tr.yields[k] * ev.Mej);}
#endif
            printf("\n"); fflush(stdout);
        }
#endif
#ifdef TEST_GAS_ENERGY_LEDGER_OUTPUT
        if(ev.Mej > 0) { /* offered, at the star */
            double off = 1. / UNIT_MASS_IN_SOLAR;
            for(int k = 0; k < LEDGER_NEL; k++) {LedgerOffered[k] += ev.y[k] * off;}
            LedgerOffered[LEDGER_NEL] += ev.Mej * off; LedgerOffered[LEDGER_NEL+1] += ev.E / UNIT_ENERGY_IN_CGS;
            if(ev.E > 0) {LedgerNSN++;}
        }
#endif
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
        {double dm = ssfb_mass_before[a] - P[i].Mass; /* taken from the star by the loop [code] */
         ledger_add(LEDGER_M_EJECTA, dm); ledger_add(LEDGER_E_EJECTA, (ev.E > 0) ? dm * (ev.E / UNIT_ENERGY_IN_CGS) / (ev.Mej / UNIT_MASS_IN_SOLAR) : 0.5 * dm * pow(ev.v_kms / UNIT_VEL_IN_KMS, 2)); /* 1/2 dm v_ej^2, v_ej as the loop's */ ledger_add(LEDGER_MZ_EJECTA, (ev.Mej > 0) ? dm * z / ev.Mej : 0); ledger_add(LEDGER_MZ_STARS_LOST, dm * P[i].Metallicity[0]);
#ifdef LEDGER_SLOTS
         for(int k = 0; k < NUM_METAL_SPECIES; k++) {ledger_add_slot(LEDGER_SLOT_FROM_STARS, k, dm * P[i].Metallicity[k]);}
#endif
#if defined(COSMIC_RAY_FLUID) && defined(MECHFB_CR_INJECTION)
         {double e = (ev.E > 0) ? dm * (ev.E / UNIT_ENERGY_IN_CGS) / (ev.Mej / UNIT_MASS_IN_SOLAR) : 0.5 * dm * pow(ev.v_kms / UNIT_VEL_IN_KMS, 2);
          if(ev.E > 0 || ev.v_kms > 1000.) {ledger_add(LEDGER_E_CR_OFFERED, All.CosmicRay_SNeFraction * e);}}
#endif
         ESTEP_BOOK((kind == SSE_IA) ? EBK_FB_IA : (kind == SSE_AGB) ? EBK_FB_AGB : (kind == SSE_WIND) ? EBK_FB_WIND : (ev.E > 0) ? EBK_FB_SN : EBK_FB_FAILED, (ev.E > 0) ? dm * (ev.E / UNIT_ENERGY_IN_CGS) / (ev.Mej / UNIT_MASS_IN_SOLAR) : 0.5 * dm * pow(ev.v_kms / UNIT_VEL_IN_KMS, 2)); /* energy trace: what the event gives, at the star, booked by kind as stella_dev (fb_sn, fb_ia, fb_failed, fb_wind, fb_agb; all in the fb_mech stage) */
         if(kind != SSE_WIND) {double dr = P[i].Mass - GALSF_RESOLVEDISM_MASS_AFTER_DEATH(i, ev); ledger_add(LEDGER_M_REMNANT_RESET, dr); ledger_add(LEDGER_MZ_STARS_LOST, dr * P[i].Metallicity[0]);
#ifdef LEDGER_SLOTS
             for(int k = 0; k < NUM_METAL_SPECIES; k++) {ledger_add_slot(LEDGER_SLOT_FROM_STARS, k, dr * P[i].Metallicity[k]);}
#endif
         }}
#endif
        double residual = (kind == SSE_WIND) ? removed - ev.Mej : P[i].Mass * UNIT_MASS_IN_SOLAR - ev.M_rem;
        double row[SSFB_LOG_COLS] = {All.Time, (double)P[i].ID, (double)kind, (double)ev.remnant_type, SingleStars.M_drawn[s],
                                     (kind == SSE_WIND) ? ssfb_mass_before[a] * UNIT_MASS_IN_SOLAR : ev.M_trigger, ev.Mej, (kind == SSE_WIND) ? P[i].Mass * UNIT_MASS_IN_SOLAR : ev.M_rem,
                                     (ev.Mej > 0) ? ev.E : 0., z, residual, (double)SingleStars.no_deposit_count[s]};
        SingleStars.no_deposit_count[s] = 0;
#ifdef GALSF_RESOLVEDISM_EVENT_LOGS
        single_star_log(i, s, &ev, removed, (kind == SSE_SN && ev.E <= 0) ? 1 : 0);
#endif
        if(kind == SSE_WIND) {
            SingleStars.last_wind_log_age[s] = ev.log_age_to;
            continue; /* winds are frequent: not logged per step */
        }
        ssfb_rows.insert(ssfb_rows.end(), row, row + SSFB_LOG_COLS);
        ESTEP_BOOK(EBK_FB_REMNANT_KIN, 0.5 * (GALSF_RESOLVEDISM_MASS_AFTER_DEATH(i, ev) - P[i].Mass) * P[i].Vel.norm_sq() * All.cf_a2inv); /* kinetic energy of the mass the remnant reset removes */
        P[i].Mass = GALSF_RESOLVEDISM_MASS_AFTER_DEATH(i, ev); /* exactly the table remnant (0: PISN, Type Ia removes the particle); stochastic IMF: the carrier's rest */
#ifdef TEST_SINGLE_STARS_PRINT_INVARIANT_CHECKS
        if(ev.M_trigger - ev.M_rem > 1.0e-6) {GALSF_RESOLVEDISM_CHECK("fb_booked_deposited", P[i].Mass * UNIT_MASS_IN_SOLAR < ev.M_trigger * (1 - 1.0e-6), "kind=%d ID=%llu M_trigger=%g M_now=%g", kind, (unsigned long long)P[i].ID, ev.M_trigger, P[i].Mass * UNIT_MASS_IN_SOLAR);}
#endif
        SingleStars.event_bits[s] |= (kind == SSE_AGB) ? SINGLE_STAR_EVENT_AGB_DONE : SINGLE_STAR_EVENT_SN_DONE;
#ifdef KETJU_PN_REMNANT_TAG
        SingleStars.remnant_tag[s] = (int8_t)(ev.remnant_type + 1); /* compact remnants take PN terms in KETJU */
#endif
#ifdef SNE_BROADCAST_TIMESTEP
        if(ev.E > 0) { /* broadcast at the fastest speed the coupled gas can reach: the ejecta's, or a mean gas cell given all of E */
            double E = ev.E / UNIT_ENERGY_IN_CGS, v = sqrt(2. * E / (ev.Mej / UNIT_MASS_IN_SOLAR));
            if(All.MeanGasParticleMass > 0) {v = DMIN(v, sqrt(2. * E / All.MeanGasParticleMass));}
            sne_broadcast_record(i, v);
        }
#endif
        SingleStars.M_at_SN_trigger[s] = 0;
#ifdef GALSF_RESOLVEDISM_BH_PROMOTION
        if(kind != SSE_AGB && (ev.remnant_type == REM_PPISN || ev.remnant_type == REM_FSN || ev.remnant_type == REM_DBH) && P[i].Mass > 0) { /* black hole: a sink from here on */
            P[i].Type = 5; P[i].Sink_Mass = P[i].Mass; P[i].Sink_Formation_Mass = P[i].Mass; P[i].Sink_Mdot = 0;
            P[i].Sink_TimeBinGasNeighbor = 0; P[i].SwallowID = 0; P[i].IndexMapToTempStruc = -1;
            P[i].KernelRadius = All.ForceSoftening[5]; TreeReconstructFlag = 1;
#ifdef KETJU_SINKS
            P[i].SinkSubType = 1;
#endif
        }
#endif
        P[i].SNe_ThisTimeStep = 0; P[i].MassReturn_ThisTimeStep = 0;
    }
#ifdef ISRF_AND_CR_RATE_SCALE_WITH_RECENT_SFR
    for(int a = 0; a < n; a++) {recent_sfr_young_mass_add(P[list[a]].StellarAge, ((P[list[a]].Type == 4) ? (double) P[list[a]].Mass : 0) - ssfb_mass_before[a]);} /* winds and deaths; a star turned sink leaves */
#endif
#ifdef GALSF_RESOLVEDISM_SN_SPAWN
    if(ssfb_making_ejecta_cell) {return;} /* one rank alone: the row goes out with single_star_ejecta_cells_flush */
#endif
    if(ssfb_log_rows_any) {single_star_events_flush();}
}

#ifdef GALSF_RESOLVEDISM_SN_SPAWN
int single_star_ejecta_cell_pending(int i)
{
    if(P[i].StarIdx <= 0) {return 0;}
    int s = single_star_slot(P[i].StarIdx);
    return (SingleStars.event_bits[s] & SINGLE_STAR_EVENT_SN_DONE) && SingleStars.M_at_SN_trigger[s] > 0;
}

/* the pending event of star i, as the loop would have packed it: ejecta [code], energy [code], yields */
void single_star_ejecta_cell_payload(int i, struct addFB_evaluate_data_in_ *in, double *E_code)
{
    int s = single_star_slot(P[i].StarIdx);
    SingleStars.event_bits[s] &= ~SINGLE_STAR_EVENT_SN_DONE; P[i].SNe_ThisTimeStep = 1;
    struct single_star_event ev; single_star_event_of(i, SSE_SN, &ev);
    ssfb_making_ejecta_cell = 1;
    single_star_particle2in(in, i, 0);
    *E_code = ev.E / UNIT_ENERGY_IN_CGS;
}

/* the cell exists: the mass leaves the star, and the event closes as one that coupled */
void single_star_ejecta_cell_done(int i, double M_ejecta)
{
    single_star_feedback_prepare(&i, 1);
    P[i].Mass -= M_ejecta;
    single_star_feedback_finalize(&i, 1);
    ssfb_making_ejecta_cell = 0;
}

void single_star_ejecta_cells_flush(void) {single_star_events_flush();}
#endif

#endif
