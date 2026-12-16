/* Copyright (c) 2026 Ulrich Steinwandel
 * Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <gsl/gsl_rng.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "resolvedism_star_age.h"
#include "resolvedism_sf_draw.h"
#include "resolvedism_selfcheck.h"
#include "resolvedism_fb_shared.h"
#include "resolvedism_rng.h"
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
#include "resolvedism_popIII.h"
#endif
#include "../mesh/kernel.h"

/* LYRA-style single-star IMF sampling (Gutcke+ 2021).
 *
 * Each star formation event draws a stellar mass from the Kroupa IMF,
 * then collects that mass from an accretion region around the parent
 * gas cell.  Every gas cell within the accretion radius loses the same
 * fraction f_acc = M_star / M_enclosed of its mass.  No cell loses more
 * than 50%.  The star inherits CoM velocity and mass-weighted metallicity
 * from all donor cells.
 *
 * The accretion radius and f_acc are pre-computed from the local gas
 * density (known from the density loop), so only a single code_block_xchange
 * pass is needed per iteration.  Iteration is rare — only when the
 * density estimate was too far off (massive stars in patchy ISM).
 *
 * Runtime parameter IMFSampleMinMass controls the IMF lower bound:
 *   0.08 → full IMF  [0.08, 350] Msun
 *   4.0  → truncated  [4.0, 350] Msun  (LYRA-style)
 */

#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF

#if (N_STELLAR_MASS < 5)
#error "GALSF_RESOLVEDISM_SAMPLE_IMF requires N_STELLAR_MASS >= 5 (indices 0-4 used)"
#endif

static const double M_max = 350.;

/* Public function: draw a single stellar mass from the mass-weighted Kroupa IMF via rejection sampling.
 * The mass-weighting is cancelled by the LYRA probability P = M_cell/M_star * pfac,
 * giving the correct number-weighted Kroupa distribution for formed stars.
 * Lower bound from All.IMFSampleMinMass (default 0.08), upper bound 350 Msun. All uniforms come from the per-event stream rng. */
double draw_one_mass_from_kroupa_IMF(unsigned long long *rng)
{
    double M_min = All.IMFSampleMinMass;
    if(M_min < 0.08) M_min = 0.08;
    if(M_min > M_max) M_min = M_max * 0.99; /* safety */
    return kroupa_draw_mass_weighted([rng]() {return resolvedism_rng_uniform(rng);}, M_min, M_max);
}

#ifdef INPUT_READ_STELLA_STARS
/* A Stella star read from the IC on a regular start: check its fields and set the state finalize_sampled_star sets at birth,
 * for a star of the given age (winds as galaxy_sf/stella_star_mergers.cc); the mass is not touched. */
void resolvedism_init_ic_star(int i)
{
    char msg[300];
    if(P[i].sampled != 0 && P[i].sampled != 1) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: star ID %llu has IMFSampledFlag %d", (unsigned long long)P[i].ID, P[i].sampled); terminate(msg);}
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    if(P[i].sampled == 0 && STELLA_OWNS_STAR(P[i])) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: star ID %llu has a Stella StarModel but IMFSampledFlag 0", (unsigned long long)P[i].ID); terminate(msg);}
    if(P[i].sampled == 1 && P[i].StarModel == STAR_MODEL_FIRE_SSP) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: star ID %llu has IMFSampledFlag 1 but StarModel FIRE_SSP", (unsigned long long)P[i].ID); terminate(msg);}
#endif
    if(P[i].sampled == 0) {
        if(P[i].MstarSampleIMF[0] > 0) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: star ID %llu has a drawn mass but IMFSampledFlag 0", (unsigned long long)P[i].ID); terminate(msg);}
        return; /* not a Stella star: today's treatment */
    }
    if(IC_StellaStarBlocksAbsent) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: Stella star ID %llu but the IC lacks PartType4 block(s) %d (1 StellarFormationTime, 2 SampleIMFStellarMasses, 4 BirthMetallicity)", (unsigned long long)P[i].ID, IC_StellaStarBlocksAbsent); terminate(msg);}
    if(All.ComovingIntegrationOn && !(P[i].FormationTime > 0)) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: Stella star ID %llu has scale factor of formation %g", (unsigned long long)P[i].ID, (double)P[i].FormationTime); terminate(msg);}
    if(P[i].FormationTime > All.TimeBegin) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: Stella star ID %llu forms after TimeBegin", (unsigned long long)P[i].ID); terminate(msg);}
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
#ifndef GALSF_RESOLVEDISM_POPIII_STARS
    if(!(P[i].BirthMetallicity > 0)) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: Stella star ID %llu has no BirthMetallicity in the IC", (unsigned long long)P[i].ID); terminate(msg);}
#endif
#endif
    const double M = P[i].MstarSampleIMF[0]; /* drawn mass [Msun]; <= 0: remnant */
#ifdef GALSF_RESOLVEDISM_TYPE_IA
    if(M > 0 && P[i].M_drawn_Ia > 0) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: living star ID %llu carries MDrawnIa %g: only a WD remnant may", (unsigned long long)P[i].ID, (double)P[i].M_drawn_Ia); terminate(msg);}
#endif
#ifdef KETJU_PN_REMNANT_TAG
    if(M <= 0) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: remnant ID %llu in the IC: RemnantType is not read", (unsigned long long)P[i].ID); terminate(msg);}
#endif
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
    if(M > 0 && !(resolvedism_star_age_yr(i) < get_star_lifetime(M, log10(M), log10(DMAX(P[i].BirthMetallicity, 1e-10))))) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: star ID %llu (%g Msun) is past its lifetime at the start: dead on arrival", (unsigned long long)P[i].ID, M); terminate(msg);}
#endif
    P[i].MstarSampleIMF[1] = P[i].MstarSampleIMF[2] = P[i].MstarSampleIMF[3] = 0; /* parent index, f_acc, formation temperature: star-formation scratch, 0 after finalize_sampled_star */
#ifdef GALSF_RESOLVEDISM_WINDS
    P[i].WindMassAccum = 0; P[i].WindMomentumAccum = 0;
    P[i].M_current_old = (M > 0) ? M : P[i].Mass * UNIT_MASS_IN_SOLAR; /* set as finalize_sampled_star does; not read by the wind step */
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
    if(M > 0) {
        const double logM = log10(M), logZ = log10(DMAX(P[i].BirthMetallicity, 1e-10));
        const double lage = log10(DMAX(resolvedism_star_age_yr(i) - stellar_t_PMS(logM, logZ), 100.0));
#if (N_STELLAR_MASS >= 5)
        if(!(P[i].MstarSampleIMF[4] > 0)) { /* birth mass = current + the wind already lost: pending wind = cum(age) - (birth - M) = 0 now */
            double cum = 0; for(int kk = 0; kk < STBL_NELEM; kk++) {cum += stellar_elem_ej_wind_cumulative(logM, logZ, lage, kk);}
            P[i].MstarSampleIMF[4] = P[i].Mass + cum / UNIT_MASS_IN_SOLAR;
            printf("INPUT_READ_STELLA_STARS: star ID %llu birth mass not in the IC: %.9g Msun = current + cumulative wind %.9g Msun at table age 10^%.6f yr\n", (unsigned long long)P[i].ID, P[i].MstarSampleIMF[4] * UNIT_MASS_IN_SOLAR, cum, lage);
        }
#else
        if(lage > 2.0) {snprintf(msg, sizeof(msg), "INPUT_READ_STELLA_STARS: aged star ID %llu with winds needs its birth mass (N_STELLAR_MASS >= 5)", (unsigned long long)P[i].ID); terminate(msg);}
#endif
#ifdef GALSF_RESOLVEDISM_SNAPSHOT_KEEPS_LAST_WIND_AGE
        if(!(P[i].last_wind_log_age > 0)) /* not in the IC */
#endif
        {P[i].last_wind_log_age = lage;}
    }
#endif
#endif
#ifdef GALSF_RESOLVEDISM_FB
    P[i].M_at_SN_trigger = -1;
    P[i].FB_Deposited = 0; P[i].FB_NoDepositCount = 0;
    for(int k = 0; k < 3; k++) {P[i].FB_RecoilAccum[k] = 0; P[i].FB_VecSum[k] = 0;}
    P[i].FB_QnormSum = 0;
#endif
}
#endif

/* Public function: finalize a newly sampled star — set up luminosity, winds, Ia fields.
 * Called from assign_stellar_masses() after the accretion walk sets Mass and Vel.
 * Assumes P[i].Mass and P[i].MstarSampleIMF[0] are already set to the correct values. */
void finalize_sampled_star(int i, double M_drawn)
{
    P[i].sampled = 1;

    if(!isfinite(P[i].Mass) || P[i].Mass <= 0)
        printf("NAN_CHECK_IMF: Task=%d ID=%llu Mass=%.6e after IMF sampling\n",
            ThisTask, (unsigned long long)P[i].ID, P[i].Mass);

#ifdef GALSF_RESOLVEDISM_WINDS
    P[i].WindMassAccum = 0;
    P[i].WindMomentumAccum = 0;
    P[i].M_current_old = M_drawn; /* initial mass = ZAMS mass */
    P[i].last_wind_log_age = 0.0; /* 0 = no wind deposit yet (the cumulative table is NOT zero at its first age: the first deposit takes cum(now) - 0) */
#endif
#ifdef GALSF_RESOLVEDISM_TYPE_IA
    P[i].M_drawn_Ia = 0; /* set when star dies as WD */
#endif
#ifdef GALSF_RESOLVEDISM_FB
    P[i].FB_Deposited = 0;
    P[i].FB_NoDepositCount = 0;
    {int k_; for(k_ = 0; k_ < 3; k_++) {P[i].FB_RecoilAccum[k_] = 0; P[i].FB_VecSum[k_] = 0;}}
    P[i].FB_QnormSum = 0;
#endif

    /* Clear temporary storage */
    P[i].MstarSampleIMF[1] = P[i].MstarSampleIMF[2] = P[i].MstarSampleIMF[3] = P[i].MstarSampleIMF[4] = 0;
#if (N_STELLAR_MASS >= 5)
    P[i].MstarSampleIMF[4] = P[i].Mass; /* birth mass after IMF accretion [code]: wind closure reference */
#endif

    /* Compute luminosity from the single drawn star */
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    P[i].UV_luminosity = 0;
    P[i].PE_luminosity = 0;
    P[i].LW_luminosity = 0;
#ifdef GALSF_RESOLVEDISM_PHOTOION
    P[i].Lyman_photons_per_sec = 0;
#endif
    if(M_drawn > All.IMFSampleStellarMassCut) {
        double star_age_yr = resolvedism_star_age_yr(i);
        if(star_age_yr < get_lifetime(M_drawn, P[i].BirthMetallicity)) {
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
            double logM = log10(M_drawn);
            double logZ = log10(DMAX(P[i].BirthMetallicity, 1e-10));
            double table_age = star_age_yr - stellar_t_PMS(logM, logZ);
            if(table_age > 0) {
                double log_age = log10(DMAX(table_age, 100.0));
#if defined(RADTRANSFER)
                /* M1 RT: FUV = 8-13.6 eV (PE bin), NUV = 3.4-8 eV, OPT = 0.4-3.4 eV */
                P[i].UV_luminosity  = pow(10., stellar_log_L_FUV_M1(logM, logZ, log_age));
#else
                /* Tree-ray: FUV = 6-13.6 eV (PE heating + LW), NUV = 3.4-8 eV, OPT = 0.4-3.4 eV */
                P[i].UV_luminosity  = pow(10., stellar_log_L_FUV_total(logM, logZ, log_age));
                P[i].PE_luminosity  = pow(10., stellar_log_L_FUV_M1(logM, logZ, log_age));
#endif
                P[i].LW_luminosity  = pow(10., stellar_log_L_LW(logM, logZ, log_age));
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
                P[i].NUV_luminosity = pow(10., stellar_log_L_NUV(logM, logZ, log_age));
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
                P[i].OPT_luminosity = pow(10., stellar_log_L_OPT_NIR(logM, logZ, log_age));
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION
                P[i].Lyman_photons_per_sec = pow(10., stellar_log_Q_ion(logM, logZ, log_age));
#endif
            } /* else PMS: luminosities stay at zero (initialized above) */
#else
            P[i].UV_luminosity = pow(10., get_logL_pe(M_drawn));
            P[i].PE_luminosity = P[i].UV_luminosity;
            P[i].LW_luminosity = P[i].UV_luminosity;
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            P[i].NUV_luminosity = 0;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            P[i].OPT_luminosity = 0;
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION
            P[i].Lyman_photons_per_sec = pow(10., get_logS_ly(M_drawn));
#endif
#endif
        }
    }
    /* Sanity check luminosities */
    if(!isfinite(P[i].UV_luminosity) || P[i].UV_luminosity < 0)
        printf("NAN_CHECK_LUM: Task=%d ID=%llu UV_lum=%.6e M=%.2f\n",
            ThisTask, (unsigned long long)P[i].ID, P[i].UV_luminosity, M_drawn);
    if(!isfinite(P[i].LW_luminosity) || P[i].LW_luminosity < 0)
        printf("NAN_CHECK_LUM: Task=%d ID=%llu LW_lum=%.6e M=%.2f\n",
            ThisTask, (unsigned long long)P[i].ID, P[i].LW_luminosity, M_drawn);
#ifdef GALSF_RESOLVEDISM_PHOTOION
    if(!isfinite(P[i].Lyman_photons_per_sec) || P[i].Lyman_photons_per_sec < 0)
        printf("NAN_CHECK_LUM: Task=%d ID=%llu Q_ion=%.6e M=%.2f\n",
            ThisTask, (unsigned long long)P[i].ID, P[i].Lyman_photons_per_sec, M_drawn);
#endif
#endif
}


#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
/* Per-step recompute of FUV/LW (and NUV/OPT) band luminosities for LIVING stars.
 *
 * BUGFIX 2026-06-29: these were set only ONCE, in finalize_sampled_star at formation,
 * where the star age ~0 < t_PMS so the "PMS" branch leaves them at 0. They were never
 * updated as the star reached the main sequence, so every star kept UV_luminosity =
 * LW_luminosity = 0 for its whole life -> tree-walk FUV = 0 -> G0 collapsed to the
 * uniform floor in every cell. Here we re-evaluate them from the stellar tables at the
 * star's CURRENT age, every step. (Lyman_photons_per_sec is recomputed separately each
 * step in resolvedism_photoionize(), so it is intentionally NOT touched here.)
 * Body mirrors the band-luminosity logic in finalize_sampled_star(). */
void recompute_resolvedism_fuv_luminosities(void)
{
    int i;
    for(int ia : ActiveParticleList) {if(STELLA_OWNS_STAR(P[ia])) {TreeMomentsStaleFlag = 1; break;}} /* node luminosities follow per-step stellar lums */
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
    /* TestFUVZero=1: silence ALL stellar radiation (UV/LW/NUV/OPT + Lyman) for
     * quiescent-medium experiments (e.g. clean KO15 terminal-momentum ladder:
     * progenitor FUV photoheating drives a ~10 km/s box-wide flow otherwise).
     * Keeps the tree-column/chemistry stack fully compiled and valid —
     * dropping the H2/CO columns from a net-17 build is an invalid config (CALC_PHOTO
     * aborts). Test-tag only; no effect in production builds. */
    /* TestFixedQion>0: clean StarBench PI ionization-front test. PIN the ionizing
     * photon rate to a CONSTANT (Q [phot/s], no aging drift) and zero every
     * non-ionizing band, so the source is a pure fixed-Q ioniser directly
     * comparable to the Spitzer/Hosokawa-Inutsuka D-type solution. Checked BEFORE
     * TestFUVZero so it takes precedence. (Tier-2 variable-Q test: leave this =0.) */
    if(All.TestFixedQion > 0) {
        for(int i : ActiveParticleList) {
            if(!STELLA_OWNS_STAR(P[i])) continue;
            P[i].UV_luminosity = 0; P[i].PE_luminosity = 0; P[i].LW_luminosity = 0;
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            P[i].NUV_luminosity = 0;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            P[i].OPT_luminosity = 0;
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION
            P[i].Lyman_photons_per_sec = All.TestFixedQion;
#endif
#ifdef TREE_RAY_PI
            P[i].Ion_luminosity = All.TestFixedQion * Resolvedism_Eion_eff_eV * 1.60218e-12; /* table-driven <hnu> (was 27.2) */
#endif
        }
        return;
    }
    /* TestFixedLbol>0: clean RADIATION-PRESSURE test. PIN the bolometric luminosity
     * to a CONSTANT L [erg/s] (no aging drift), split into the UV/NUV/OPT bands with
     * a fixed representative hot-star spectrum (FUV 0.5, NUV 0.2, OPT 0.3; LW = 0.3
     * of FUV), and zero the ionizing rate so radp is isolated from PI. Gives a pure
     * constant-L radiation source directly comparable to the momentum-driven
     * radiation-pressure shell (Draine 2011 / Krumholz-Matzner). Checked before
     * TestFUVZero so it takes precedence. (Variable-L test: leave this =0.) */
    if(All.TestFixedLbol > 0) {
        double L = All.TestFixedLbol;
        for(int i : ActiveParticleList) {
            if(!STELLA_OWNS_STAR(P[i])) continue;
            P[i].UV_luminosity = 0.5 * L; P[i].PE_luminosity = P[i].UV_luminosity; P[i].LW_luminosity = 0.15 * L;
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            P[i].NUV_luminosity = 0.2 * L;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            P[i].OPT_luminosity = 0.3 * L;
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION
            P[i].Lyman_photons_per_sec = 0;
#endif
#ifdef TREE_RAY_PI
            P[i].Ion_luminosity = 0;
#endif
        }
        return;
    }
    if(All.TestFUVZero) {
        for(int i : ActiveParticleList) {
            if(!STELLA_OWNS_STAR(P[i])) continue;
            P[i].UV_luminosity = 0; P[i].PE_luminosity = 0; P[i].LW_luminosity = 0;
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            P[i].NUV_luminosity = 0;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            P[i].OPT_luminosity = 0;
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION
            P[i].Lyman_photons_per_sec = 0;
#endif
#ifdef TREE_RAY_PI
            P[i].Ion_luminosity = 0;
#endif
        }
        return;
    }
#endif
#ifdef STELLA_SELFCHECK
    int n_selfcheck_life = 0;
#endif
    for(int i : ActiveParticleList)
    {
        if(!STELLA_OWNS_STAR(P[i])) continue;
        if(P[i].sampled != 1) continue;             /* only finalized stars */
        double M_drawn = P[i].MstarSampleIMF[0];     /* ZAMS mass (table index) */

        P[i].UV_luminosity = 0;
        P[i].PE_luminosity = 0;
        P[i].LW_luminosity = 0;
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
        P[i].NUV_luminosity = 0;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
        P[i].OPT_luminosity = 0;
#endif
#ifdef TREE_RAY_PI
        P[i].Ion_luminosity = 0;
#endif
        if(M_drawn <= All.IMFSampleStellarMassCut) continue;
        double star_age_yr = resolvedism_star_age_yr(i);
#if defined(STELLA_SELFCHECK) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM_FB)
        { /* radiation and death must use the same lifetime */
            double lM_ = log10(DMAX(M_drawn, 0.09)), lZ_ = log10(DMAX(P[i].BirthMetallicity, 1e-10));
            double t_rad = get_lifetime(M_drawn, P[i].BirthMetallicity), t_die = get_star_lifetime(M_drawn, lM_, lZ_);
            STELLA_CHECK("lifetime_consistent", fabs(t_rad - t_die) <= 1.0e-9 * t_die, "ID=%llu M=%g t_rad=%g t_die=%g", (unsigned long long)P[i].ID, M_drawn, t_rad, t_die);
            n_selfcheck_life++;
        }
#endif
        if(star_age_yr >= get_lifetime(M_drawn, P[i].BirthMetallicity)) continue; /* dead */
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
        double logM = log10(M_drawn);
        double logZ = log10(DMAX(P[i].BirthMetallicity, 1e-10));
        double table_age = star_age_yr - stellar_t_PMS(logM, logZ);
        if(table_age > 0) {
            double log_age = log10(DMAX(table_age, 100.0));
#if defined(RADTRANSFER)
            P[i].UV_luminosity = pow(10., stellar_log_L_FUV_M1(logM, logZ, log_age));
#else
            P[i].UV_luminosity = pow(10., stellar_log_L_FUV_total(logM, logZ, log_age));
            P[i].PE_luminosity = pow(10., stellar_log_L_FUV_M1(logM, logZ, log_age));
#endif
            P[i].LW_luminosity = pow(10., stellar_log_L_LW(logM, logZ, log_age));
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            P[i].NUV_luminosity = pow(10., stellar_log_L_NUV(logM, logZ, log_age));
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            P[i].OPT_luminosity = pow(10., stellar_log_L_OPT_NIR(logM, logZ, log_age));
#endif
#ifdef TREE_RAY_PI
            /* ionizing ENERGY luminosity for the TreeRay PI band: Q_ion [photons/s]
             * x the TABLE-DRIVEN population <hnu> (Resolvedism_Eion_eff_eV; was a
             * hard-wired 27.2 eV = 13.6 eV heat/ionization, ~3x the real O-star
             * photoelectron energy). sgchem converts back with the same energy,
             * so the photon count is conserved. */
            P[i].Ion_luminosity = pow(10., stellar_log_Q_ion(logM, logZ, log_age)) * Resolvedism_Eion_eff_eV * 1.60218e-12;
            if(!isfinite(P[i].Ion_luminosity) || P[i].Ion_luminosity < 0) P[i].Ion_luminosity = 0;
#endif
        } /* else PMS: stays 0 */
#else
        P[i].UV_luminosity = pow(10., get_logL_pe(M_drawn));
        P[i].PE_luminosity = P[i].UV_luminosity;
        P[i].LW_luminosity = P[i].UV_luminosity;
#endif
        /* Defensive guard: never let a non-finite/negative luminosity reach the
         * gravity-tree FUV walk (rare transient edge case ~1e-6 of stars). */
        if(!isfinite(P[i].UV_luminosity) || P[i].UV_luminosity < 0) P[i].UV_luminosity = 0;
        if(!isfinite(P[i].PE_luminosity) || P[i].PE_luminosity < 0 || P[i].UV_luminosity == 0) P[i].PE_luminosity = 0;
        if(!isfinite(P[i].LW_luminosity) || P[i].LW_luminosity < 0) P[i].LW_luminosity = 0;
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
        if(!isfinite(P[i].NUV_luminosity) || P[i].NUV_luminosity < 0) P[i].NUV_luminosity = 0;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
        if(!isfinite(P[i].OPT_luminosity) || P[i].OPT_luminosity < 0) P[i].OPT_luminosity = 0;
#endif
    }
#ifdef STELLA_SELFCHECK
    STELLA_CHECK_RAN("lifetime_consistent", n_selfcheck_life);
#endif
}
#endif


#if defined(GALSF_RESOLVEDISM_SAMPLE_IMF) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && (defined(RADTRANSFER) || defined(TREE_RAY_PI))
/* Mean ionizing photon energy of the CURRENT living stellar population, from the
 * stellar tables: E_eff = Sum L_ion_tot / Sum Q_ion (photon-flux weighted), i.e.
 * the spectral hardness the tables actually assign to these stars.
 *
 * BUGFIX 2026-07-29: the M1/TreeRay ionizing band assumed a hard-wired
 * <hnu> = 27.2 eV (upstream rt_chem.cc bookkeeping convention), so the sgchem
 * seam deposited 27.2-13.6 = 13.6 eV of heat PER IONIZATION -- ~3x the real
 * O-star photoelectron energy (~3-5 eV). Every M1/TreeRay-ionized cell
 * equilibrated ~40% hot (14.5 kK measured vs ~10-11 kK expected at 0.1 Zsun).
 * Emission (L_ion from tables) and consumption (Gamma, heating in
 * chem_interface.cc) both read rt_nu_eff_eV[RT_FREQ_BIN_H0], so updating the
 * single global keeps the photon count exactly conserved while fixing the
 * hardness. Multifrequency builds derive per-band energies from the spectrum
 * (rt_chem.cc) and are left untouched. */
double Resolvedism_Eion_eff_eV = 27.2;   /* updated per step; startup fallback = old convention */
void resolvedism_update_ion_photon_energy(void)
{
    int fixedq = 0;
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
    fixedq = (All.TestFixedQion > 0); /* pinned-Q carrier: table hardness from birth, no PMS delay */
#endif
    int i; double sumL = 0, sumQ = 0, glob[2];
    for(i = 0; i < NumPart; i++)
    {
        if(!STELLA_OWNS_STAR(P[i]) || P[i].sampled != 1) continue;
        double M_drawn = P[i].MstarSampleIMF[0];
        if(M_drawn <= DMAX(All.IMFSampleStellarMassCut, 8.0)) continue; /* only ionizing stars matter */
        double star_age_yr = resolvedism_star_age_yr(i);
        if(star_age_yr >= get_lifetime(M_drawn, P[i].BirthMetallicity)) continue;
        double logM = log10(M_drawn);
        double logZ = log10(DMAX(P[i].BirthMetallicity, 1e-10));
        double table_age = star_age_yr - stellar_t_PMS(logM, logZ);
        if(table_age <= 0) {if(!fixedq) continue; table_age = 0;}
        double log_age = log10(DMAX(table_age, 100.0));
        double L = pow(10., stellar_log_L_ion_tot(logM, logZ, log_age));
        double Q = pow(10., stellar_log_Q_ion(logM, logZ, log_age));
        if(isfinite(L) && isfinite(Q) && L > 0 && Q > 0) {sumL += L; sumQ += Q;}
    }
    double loc[2] = {sumL, sumQ};
    MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(glob[1] > 0)
    {
        double E_eV = glob[0] / glob[1] / ELECTRONVOLT_IN_ERGS;
        if(isfinite(E_eV)) {
            if(fixedq && ThisTask == 0 && fabs(E_eV - Resolvedism_Eion_eff_eV) > 1e-3 * E_eV) {printf("FIXEDQ <hnu>_ion = %.3f eV (tables)\n", E_eV);}
            Resolvedism_Eion_eff_eV = DMIN(DMAX(E_eV, 13.6), 100.0);}
    } /* no living ionizing stars: keep previous value (no photons in flight anyway) */
#if defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION) && !defined(RT_PHOTOION_MULTIFREQUENCY)
    rt_nu_eff_eV[RT_FREQ_BIN_H0] = Resolvedism_Eion_eff_eV;
    rt_ion_G_HI[RT_FREQ_BIN_H0] = (rt_nu_eff_eV[RT_FREQ_BIN_H0] - 13.6) * ELECTRONVOLT_IN_ERGS / UNIT_ENERGY_IN_CGS;
#endif
}
#endif


/* =========================================================================== */
/*  Accretion walk via code_block_xchange framework.                           */
/*  Equal-fraction mass removal from all gas cells within R_acc.               */
/*  f_acc and R_acc pre-computed in assign_stellar_masses(), stored on particle */
/*  MstarSampleIMF[2] = f_acc,  KernelRadius = R_acc.                         */
/* =========================================================================== */

/* Global accumulators — allocated in assign_stellar_masses(), indexed by particle index */
static double *IMF_MassAccreted = NULL;
static std::vector<double> IMF_RmaxDonor; /* per particle: farthest donor distance over all removal passes */
static double *IMF_MomAccreted = NULL;   /* [NumPart * 3] */
static std::vector<double> IMF_PosAccreted; /* [NumPart * 3] sum of dM * (donor - star) offsets: centre of mass of the collected gas */
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
static std::vector<double> IMF_OriginAccreted; /* [NumPart * N_METAL_ORIGIN_SLOTS]: labelled mass the donors gave */
#endif
#ifdef METALS
static double *IMF_MetalAccreted = NULL;
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
static double *IMF_ElemAccreted = NULL;  /* [NumPart * NUM_RESOLVEDISM_ELEMENTS] */
#endif
/* Two-pass mode flag: 0 = count enclosed mass only (no removal), 1 = remove mass */
static int IMF_AccretionMode = 0;
/* Per-star donor tracking: accumulates (star_index, donor_ID, dM) entries during
 * the removal pass. Logged to IMFinfo.txt after the accretion walk completes. */
struct imf_donor_log_entry { int star_index; MyIDType donor_ID; double dM; };
static std::vector<imf_donor_log_entry> IMF_DonorLog;
/* what each removal took from a donor, kept on the donor's rank: an undone draw puts it back exactly */
struct imf_star_key { int task, index; }; /* (rank, local index): unique by construction, no reordering between walk and undo */
static bool operator<(const imf_star_key &a, const imf_star_key &b) {return a.task != b.task ? a.task < b.task : a.index < b.index;}
static inline imf_star_key imf_star_key_of(int i) {return {ThisTask, i};}
struct imf_grant {
    int j; imf_star_key star; double dM;
#ifdef MAGNETIC
    double dB[3], dBPred[3], dDtB[3], ddivB;
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
    double dBScale;
#endif
#ifdef DIVBCLEANING_DEDNER
    double dPhi, dPhiPred, dDtPhi, dDtB_PhiCorr[3];
#endif
#endif
};
static std::vector<imf_grant> IMF_Grants;
int IMF_AccretionModeParam = 0; /* parameter IMFAccretionMode: 0 = density-based radius, 10 passes (as before); 1 = accretion radius from the enclosed mass, own cell first, one star per cell and step; 2 = full sampling with the enclosed-mass radius and cell conversion. Outside All: a restart reads it from the parameter file */
#define IMF_BIRTH_OFFSET 0.01 /* distance of a new star from its parent cell, in the cell's kernel radius */
int IMF_CellsConvertedThisCall = 0; /* global count of cells a star took completely in the last call: they are removed by a rearrange */
static std::vector<double> IMF_ParentTake; /* modes 1, 2: code mass the star takes from its own cell (IMF_AccretionMode 2 pass) */
static std::vector<imf_star_key> IMF_Owner; /* mode 1: the one star a gas cell gave to in this call */


#define CORE_FUNCTION_NAME resolvedismIMF_evaluate
#define INPUTFUNCTION_NAME particle2in_resolvedismIMF
#define OUTPUTFUNCTION_NAME out2particle_resolvedismIMF
#define CONDITIONFUNCTION_FOR_EVALUATION if(resolvedismIMF_active_check(i))
#include "../system/code_block_xchange_initialize.h"

struct INPUT_STRUCT_NAME
{
    MyDouble Pos[3], KernelRadius;
    MyDouble f_acc;   /* mass fraction to remove from each neighbor */
    imf_star_key star; /* star key: an undone draw finds its grants on the donors' ranks */
    MyDouble dM_abs; int parent; /* own-cell pass: mass to take, local index of the parent cell */
    int NodeList[NODELISTLENGTH];
}
*DATAIN_NAME, *DATAGET_NAME;

void particle2in_resolvedismIMF(struct INPUT_STRUCT_NAME *in, int i, int loop_iteration)
{
    int k; for(k=0;k<3;k++) {in->Pos[k]=P[i].Pos[k];}
    in->KernelRadius = P[i].KernelRadius;
    if(in->KernelRadius <= 0) in->KernelRadius = All.ForceSoftening[P[i].Type] * 5.0;
    in->f_acc = P[i].MstarSampleIMF[2]; /* set in assign_stellar_masses() pre-processing */
    in->star = imf_star_key_of(i);
    in->dM_abs = IMF_ParentTake.empty() ? 0 : IMF_ParentTake[i]; in->parent = (int)P[i].MstarSampleIMF[1];
}

#define IMF_MAX_DONORS 128
struct imf_donor_entry { MyIDType ID; MyFloat dM; };

struct OUTPUT_STRUCT_NAME
{
    MyFloat mass_accreted;
    MyFloat r_max_donor;   /* farthest cell that gave mass (comoving code length) */
    MyFloat mom_accreted[3];
    MyFloat pos_accreted[3];
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
    double origin_accreted[N_METAL_ORIGIN_SLOTS];
#endif
#ifdef METALS
    MyFloat metal_accreted;
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    MyFloat elem_accreted[NUM_RESOLVEDISM_ELEMENTS];
#endif
    int n_donors;
    struct imf_donor_entry donors[IMF_MAX_DONORS];
}
*DATARESULT_NAME, *DATAOUT_NAME;

void out2particle_resolvedismIMF(struct OUTPUT_STRUCT_NAME *out, int i, int mode, int loop_iteration)
{
    int k;
    /* Always use += : arrays are zeroed before each iteration,
     * mode 0 (local) is always called first, then mode 1 (remote) adds. */
    if(mode == 0) {
        IMF_MassAccreted[i] += out->mass_accreted;
        for(k=0;k<3;k++) {IMF_MomAccreted[i*3+k] += out->mom_accreted[k]; IMF_PosAccreted[i*3+k] += out->pos_accreted[k];}
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
        for(k=0;k<N_METAL_ORIGIN_SLOTS;k++) {IMF_OriginAccreted[(size_t)i*N_METAL_ORIGIN_SLOTS+k] += out->origin_accreted[k];}
#endif
#ifdef METALS
        IMF_MetalAccreted[i] += out->metal_accreted;
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
        for(k=0;k<NUM_RESOLVEDISM_ELEMENTS;k++)
            IMF_ElemAccreted[i*NUM_RESOLVEDISM_ELEMENTS+k] += out->elem_accreted[k];
#endif
        /* donor logging — the mode-0 primary loop is threaded too: shared vector needs the critical section */
        if(IMF_AccretionMode == 1 || IMF_AccretionMode == 2) { /* 2: the own-cell pass (local only), its row names the parent cell */
            #pragma omp critical (imf_donor_log)
            {
                if(out->r_max_donor > IMF_RmaxDonor[i]) {IMF_RmaxDonor[i] = out->r_max_donor;}
                for(int d = 0; d < out->n_donors; d++)
                    IMF_DonorLog.push_back({i, out->donors[d].ID, (double)out->donors[d].dM});
            }
        }
    } else {
        #pragma omp atomic
        IMF_MassAccreted[i] += out->mass_accreted;
        for(k=0;k<3;k++) {
            #pragma omp atomic
            IMF_MomAccreted[i*3+k] += out->mom_accreted[k];
            #pragma omp atomic
            IMF_PosAccreted[i*3+k] += out->pos_accreted[k];
        }
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
        for(k=0;k<N_METAL_ORIGIN_SLOTS;k++) {
            #pragma omp atomic
            IMF_OriginAccreted[(size_t)i*N_METAL_ORIGIN_SLOTS+k] += out->origin_accreted[k];
        }
#endif
#ifdef METALS
        #pragma omp atomic
        IMF_MetalAccreted[i] += out->metal_accreted;
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
        for(k=0;k<NUM_RESOLVEDISM_ELEMENTS;k++) {
            #pragma omp atomic
            IMF_ElemAccreted[i*NUM_RESOLVEDISM_ELEMENTS+k] += out->elem_accreted[k];
        }
#endif
        /* donor logging — mode 1 may be threaded, use critical section */
        if(IMF_AccretionMode == 1) {
            #pragma omp critical (imf_donor_log)
            {
                if(out->r_max_donor > IMF_RmaxDonor[i]) {IMF_RmaxDonor[i] = out->r_max_donor;}
                for(int d = 0; d < out->n_donors; d++)
                    IMF_DonorLog.push_back({i, out->donors[d].ID, (double)out->donors[d].dM});
            }
        }
    }
}

int resolvedismIMF_active_check(int i);
int resolvedismIMF_active_check(int i)
{
    if(!STELLA_OWNS_STAR(P[i])) return 0;
    if(P[i].sampled != 0) return 0;
    if(P[i].MstarSampleIMF[0] <= 0) return 0;
    if(P[i].MstarSampleIMF[2] <= 0) return 0; /* f_acc = 0 means converged or not active */
    return 1;
}


/*!   -- this subroutine writes to shared memory [updating the neighbor values]: need to protect these writes for openmp below */
int resolvedismIMF_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)
{
    int startnode, numngb_inbox, listindex = 0, j, k, n;
    double r2, h2;
    struct INPUT_STRUCT_NAME local;
    struct OUTPUT_STRUCT_NAME out;
    memset(&out, 0, sizeof(struct OUTPUT_STRUCT_NAME));

    if(mode == 0) {particle2in_resolvedismIMF(&local, target, loop_iteration);} else {local = DATAGET_NAME[target];}
    if(local.f_acc <= 0) return 0;
    if(local.KernelRadius <= 0) return 0;
    h2 = local.KernelRadius * local.KernelRadius;

    if(mode == 0) {startnode = All.MaxPart;}
    else {startnode = DATAGET_NAME[target].NodeList[0]; startnode = Nodes[startnode].u.d.nextnode;}

    while(startnode >= 0)
    {
        while(startnode >= 0)
        {
            numngb_inbox = ngb_treefind_variable_threads(local.Pos, local.KernelRadius, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);
            if(numngb_inbox < 0) return -2;

            for(n = 0; n < numngb_inbox; n++)
            {
                j = ngblist[n];
                if(P[j].Type != 0) continue;
#ifdef GALSF_RESOLVEDISM_PHOTOION
                if(CellP[j].Ionized > 0 && IMF_AccretionMode != 2 && IMF_AccretionModeParam != 1) continue; /* ionized cells cannot be donor cells for IMF accretion (mode 1: any gas) */
#endif

                double Mass_j;
                #pragma omp atomic read
                Mass_j = P[j].Mass;
                if(Mass_j <= 0) continue;
                if(IMF_AccretionMode == 2 && (mode != 0 || j != local.parent)) continue; /* own-cell pass: the parent only (same rank as its star) */
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
                if(Mass_j * UNIT_MASS_IN_SOLAR > (GALSF_RESOLVEDISM_HYBRID_M_SSP)) continue; /* SSP-band cells are never Stella donors */
#endif

                double dp[3];
                for(k=0;k<3;k++) {dp[k] = local.Pos[k] - P[j].Pos[k];}
                NEAREST_XYZ(dp[0],dp[1],dp[2],1);
                r2=0; for(k=0;k<3;k++) {r2 += dp[k]*dp[k];}
                if(r2 < 0 || r2 >= h2) continue; /* allow r2==0: parent cell at same position */

                double M_floor = 0.01 * All.MinMassForParticleMerger; /* keep donors far from empty (merged later if below threshold) */
                if(Mass_j <= M_floor && IMF_AccretionMode != 2) continue;
                if(IMF_AccretionMode == 0)
                {
                    /* --- COUNTING PASS: sum available neighbor mass, no removal --- */
                    if(!IMF_Owner.empty() && IMF_Owner[j].task >= 0 && (IMF_Owner[j] < local.star || local.star < IMF_Owner[j])) continue; /* gave to another star in this call */
                    out.mass_accreted += Mass_j - M_floor;
                }
                else
                {
                    /* --- REMOVAL PASS: use correct f_acc --- */
                    /* threads accreting onto different stars can share a donor: read-compute-subtract is one step */
                    double dM = 0, Vel_j[3] = {0, 0, 0};
#ifdef METALS
                    double Z_j = 0;
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
                    double X_j[NUM_RESOLVEDISM_ELEMENTS];
#endif
                    #pragma omp critical (imf_donor_mass)
                    {
                        double Mj = P[j].Mass;
                        if(IMF_AccretionMode == 2) {dM = DMIN((double)local.dM_abs, Mj);}
                        else if(!IMF_Owner.empty() && IMF_Owner[j].task >= 0 && (IMF_Owner[j] < local.star || local.star < IMF_Owner[j])) {dM = 0;}
                        else if(Mj > M_floor) {
                            dM = local.f_acc * (Mj - M_floor);
                            if(dM > 0.5 * Mj) dM = 0.5 * Mj;
                            if(dM > Mj - M_floor) dM = Mj - M_floor;
                        }
                        if(dM > 0) {
                            if(!IMF_Owner.empty()) {IMF_Owner[j] = local.star;}
                            for(k=0;k<3;k++) {Vel_j[k] = P[j].Vel[k];}
#ifdef METALS
                            Z_j = P[j].Metallicity[0];  /* total Z, slot 0 in FIRE-pattern Metallicity[] */
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
                            for(k = 0; k < NUM_RESOLVEDISM_ELEMENTS; k++) {X_j[k] = P[j].Metallicity[MET_OF(k)];}
#endif
                            /* conserved MHD quantities scale with the mass removed (parent side of merge_split.cc:517-525) */
                            double frac = dM / Mj;
                            ESTEP_BOOK(EBK_IMF_TH_LOCKED, -dM * CellP[j].InternalEnergy); ESTEP_BOOK(EBK_IMF_MAG_LOCKED, -frac * estep_cell_mag_energy(j));
                            ESTEP_BOOK(EBK_IMF_KIN, -0.5 * dM * P[j].Vel.norm_sq() * All.cf_a2inv); /* donor kinetic energy carried to the star */
                            imf_grant g; g.j = j; g.star = local.star; g.dM = dM;
#ifdef MAGNETIC
                            for(k=0;k<3;k++) {
                                g.dB[k] = frac * CellP[j].B[k]; CellP[j].B[k] -= g.dB[k];
                                g.dBPred[k] = frac * CellP[j].BPred[k]; CellP[j].BPred[k] -= g.dBPred[k];
                                g.dDtB[k] = frac * CellP[j].DtB[k]; CellP[j].DtB[k] -= g.dDtB[k];
                            }
                            g.ddivB = frac * CellP[j].divB; CellP[j].divB -= g.ddivB;
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
                            g.dBScale = frac * CellP[j].PairFluxBScale; CellP[j].PairFluxBScale -= g.dBScale; /* DtB carries this factor of the pair B flux */
#endif
#ifdef DIVBCLEANING_DEDNER
                            g.dPhi = frac * CellP[j].Phi; CellP[j].Phi -= g.dPhi;
                            g.dPhiPred = frac * CellP[j].PhiPred; CellP[j].PhiPred -= g.dPhiPred;
                            g.dDtPhi = frac * CellP[j].DtPhi; CellP[j].DtPhi -= g.dDtPhi;
                            for(k=0;k<3;k++) {g.dDtB_PhiCorr[k] = frac * CellP[j].DtB_PhiCorr[k]; CellP[j].DtB_PhiCorr[k] -= g.dDtB_PhiCorr[k];}
#endif
#endif
                            IMF_Grants.push_back(g);
#ifdef GALSF_RESOLVEDISM_FB
                            for(int c_ = 0; c_ < N_METAL_ORIGIN_SLOTS; c_++) {
                                #pragma omp atomic
                                CumulOriginFromGas[c_] += dM * CellP[j].MetalMassFrom[c_];} /* origin ledger: labelled metals leave the gas with the mass (stars carry no labels) */
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
                            for(int c_ = 0; c_ < N_METAL_ORIGIN_SLOTS; c_++) {out.origin_accreted[c_] += dM * CellP[j].MetalMassFrom[c_];} /* the star inherits them */
#endif
#endif
                            P[j].Mass -= dM;
                            CellP[j].Mass -= dM;
                            CellP[j].IMFSpawnBlock = 1; /* donors cool down like the spawning cell (sfr_eff.cc) */
                            if(All.SFCooldownFreeFallFraction > 0 && CellP[j].Density > 0 && IMF_AccretionModeParam != 1) { /* mode 1: no cooldown, the SF timestep limit instead */
                                double t_cool = All.SFCooldownFreeFallFraction * sqrt(3.*M_PI / (32.*All.G * CellP[j].Density * All.cf_a3inv));
                                if(t_cool > CellP[j].SFCooldown) {CellP[j].SFCooldown = t_cool;}
                            }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                            CellP[j].MassTrue -= dM;
#endif
                        }
                    }
                    if(dM <= 0) continue;
#ifdef METALS
                    out.metal_accreted += dM * Z_j;
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
                    /* IMF_ElemAccreted is indexed by StellarElement (0..26 = H..Zn); Met[MET_OF(k)] holds its mass fraction */
                    for(k = 0; k < NUM_RESOLVEDISM_ELEMENTS; k++) {out.elem_accreted[k] += dM * X_j[k];}
#endif
#ifdef STELLA_SELFCHECK
                    { static long n_low = 0;   /* donor drained below the accretion floor */
                      if(IMF_AccretionMode != 2 && P[j].Mass < (1 - 1.0e-9) * 0.01 * All.MinMassForParticleMerger && ++n_low <= 50)
                          STELLA_CHECK("donor_mass_floor", 0, "donor ID=%llu M_left=%.3e M_merge=%.3e (code) n_low=%ld", (unsigned long long)P[j].ID, (double)P[j].Mass, All.MinMassForParticleMerger, n_low);
                      STELLA_CHECK_RAN("donor_mass_floor", 1);}
#endif
                    out.mass_accreted += dM;
                    if(r2 > out.r_max_donor * out.r_max_donor) {out.r_max_donor = sqrt(r2);}
                    for(k=0;k<3;k++) {out.mom_accreted[k] += dM * Vel_j[k]; out.pos_accreted[k] -= dM * dp[k];}
                    /* record donor for mass tracing */
                    if(out.n_donors < IMF_MAX_DONORS) {
                        out.donors[out.n_donors].ID = P[j].ID;
                        out.donors[out.n_donors].dM = dM;
                        out.n_donors++;
                    }
                }
            }
        }
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                startnode = DATAGET_NAME[target].NodeList[listindex];
                if(startnode >= 0) {startnode = Nodes[startnode].u.d.nextnode;}
            }
        }
    }

    if(mode == 0) {out2particle_resolvedismIMF(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;}
    return 0;
}


void assign_stellar_masses_xchange(void)
{
    #include "../system/code_block_xchange_perform_ops_malloc.h"
    #include "../system/code_block_xchange_perform_ops.h"
    #include "../system/code_block_xchange_perform_ops_demalloc.h"
}
#include "../system/code_block_xchange_finalize.h"


/* undo the failed draws: every rank puts back what its cells gave to them (mass, magnetic field); specific energy,
   velocity and composition of a donor are untouched by the removal, so its energy, momentum and metals return with the mass */
static void imf_undo_failed_draws(std::vector<imf_star_key> &failed_mine)
{
    int n_mine = (int)failed_mine.size(), n_tot = 0;
    MPI_Allreduce(&n_mine, &n_tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(n_tot == 0) return;
    std::vector<int> counts(NTask), displs(NTask);
    int nb = n_mine * (int)sizeof(imf_star_key), tot = 0;
    MPI_Allgather(&nb, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(int t = 0; t < NTask; t++) {displs[t] = tot; tot += counts[t];}
    std::vector<imf_star_key> failed(tot / sizeof(imf_star_key));
    MPI_Allgatherv(failed_mine.data(), nb, MPI_BYTE, failed.data(), counts.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD);
    std::sort(failed.begin(), failed.end());
    for(const imf_grant &g : IMF_Grants) {
        if(!std::binary_search(failed.begin(), failed.end(), g.star)) continue;
        int j = g.j, k;
        ESTEP_BOOK(EBK_IMF_MAG_LOCKED, -estep_cell_mag_energy(j)); /* undo returns what the grant took (booked at removal) */
        ESTEP_BOOK(EBK_IMF_TH_LOCKED, g.dM * CellP[j].InternalEnergy); ESTEP_BOOK(EBK_IMF_KIN, 0.5 * g.dM * P[j].Vel.norm_sq() * All.cf_a2inv);
        P[j].Mass += g.dM; CellP[j].Mass += g.dM;
#ifdef GALSF_RESOLVEDISM_FB
        for(int c_ = 0; c_ < N_METAL_ORIGIN_SLOTS; c_++) {CumulOriginFromGas[c_] -= g.dM * CellP[j].MetalMassFrom[c_];} /* origin ledger: the returned mass takes the cell's labels */
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        CellP[j].MassTrue += g.dM;
#endif
#ifdef MAGNETIC
        for(k = 0; k < 3; k++) {CellP[j].B[k] += g.dB[k]; CellP[j].BPred[k] += g.dBPred[k]; CellP[j].DtB[k] += g.dDtB[k];}
        CellP[j].divB += g.ddivB;
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        CellP[j].PairFluxBScale += g.dBScale;
#endif
#ifdef DIVBCLEANING_DEDNER
        CellP[j].Phi += g.dPhi; CellP[j].PhiPred += g.dPhiPred; CellP[j].DtPhi += g.dDtPhi;
        for(k = 0; k < 3; k++) {CellP[j].DtB_PhiCorr[k] += g.dDtB_PhiCorr[k];}
#endif
#endif
        ESTEP_BOOK(EBK_IMF_MAG_LOCKED, estep_cell_mag_energy(j));
        (void)k;
    }
    TreeMomentsStaleFlag = 1;
}

#ifdef TEST_IMF_FAILED_DRAW_RESTORE_CHECK
/* test only, every call: each gas cell ends with its mass less what it gave to kept stars, its field less the matching share,
   its specific energy and velocity unchanged; the grants keyed to a star add up to the mass the star collected; star keys are
   unique; every donor is blocked and cooled down; gas plus new stars keep their mass and momentum */
struct imf_cell_state {double M, u, v[3], B[3];};
struct imf_check_star {imf_star_key k; double m_acc; int kept, index, parent;};
static std::vector<imf_cell_state> IMF_CheckState;
static std::vector<imf_check_star> IMF_CheckStars;
static double IMF_CheckStarMom0[4]; /* new stars before the walk: mass, momentum */
static void imf_check_save(void)
{
    IMF_CheckState.assign(N_gas, imf_cell_state()); IMF_CheckStars.clear();
    for(int j = 0; j < N_gas; j++) {
        if(P[j].Type != 0) continue;
        imf_cell_state &c = IMF_CheckState[j]; c.M = P[j].Mass; c.u = CellP[j].InternalEnergy;
        for(int k = 0; k < 3; k++) {c.v[k] = P[j].Vel[k]; c.B[k] = 0;}
#ifdef MAGNETIC
        for(int k = 0; k < 3; k++) {c.B[k] = CellP[j].B[k];}
#endif
    }
    for(int k = 0; k < 4; k++) {IMF_CheckStarMom0[k] = 0;}
    for(int i = 0; i < NumPart; i++) {
        if(!STELLA_OWNS_STAR(P[i]) || P[i].sampled != 0 || P[i].MstarSampleIMF[0] <= 0) continue;
        IMF_CheckStarMom0[0] += P[i].Mass; for(int k = 0; k < 3; k++) {IMF_CheckStarMom0[1+k] += P[i].Mass * P[i].Vel[k];}
    }
}
static void imf_check_record(int i, double m_acc, int kept, int parent) {IMF_CheckStars.push_back({imf_star_key_of(i), m_acc, kept, i, parent});}
static void imf_check_compare(void)
{
    struct rec {imf_star_key k; double m; int kept;};
    std::vector<rec> mine;
    for(const imf_check_star &s : IMF_CheckStars) {mine.push_back({s.k, s.m_acc, s.kept});}
    std::vector<int> counts(NTask), displs(NTask);
    int nb = (int)(mine.size() * sizeof(rec)), tot_b = 0;
    MPI_Allgather(&nb, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(int t = 0; t < NTask; t++) {displs[t] = tot_b; tot_b += counts[t];}
    std::vector<rec> all(tot_b / sizeof(rec));
    MPI_Allgatherv(mine.data(), nb, MPI_BYTE, all.data(), counts.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD);
    std::sort(all.begin(), all.end(), [](const rec &a, const rec &b) {return a.k < b.k;});
    long n_dup = 0, n_kept = 0;
    for(size_t x = 0; x < all.size(); x++) {n_kept += all[x].kept; if(x > 0 && !(all[x-1].k < all[x].k)) {n_dup++;}}
    /* grants: per-star sums, and what each cell gave to kept stars */
    std::vector<double> gsum(all.size(), 0.0), dMk(N_gas, 0.0), dBk(3 * (size_t)N_gas, 0.0);
    double cnt[5] = {0, 0, 0, 0, 0}; /* orphan grants, donors, donors not blocked, donors not cooled down, max spawns per parent */
    for(const imf_grant &g : IMF_Grants) {
        auto it = std::lower_bound(all.begin(), all.end(), g.star, [](const rec &a, const imf_star_key &b) {return a.k < b;});
        if(it == all.end() || g.star < it->k) {cnt[0]++; continue;}
        gsum[it - all.begin()] += g.dM;
        if(it->kept) {
            dMk[g.j] += g.dM;
#ifdef MAGNETIC
            for(int k = 0; k < 3; k++) {dBk[3 * (size_t)g.j + k] += g.dB[k];}
#endif
        }
        cnt[1]++;
        if(!CellP[g.j].IMFSpawnBlock) {cnt[2]++;}
        if(All.SFCooldownFreeFallFraction > 0 && CellP[g.j].Density > 0) {
            double t_ff = sqrt(3.*M_PI / (32.*All.G * CellP[g.j].Density * All.cf_a3inv));
            if(CellP[g.j].SFCooldown < (1 - 1e-12) * All.SFCooldownFreeFallFraction * t_ff) {cnt[3]++;}
        }
    }
    {std::vector<int> par; for(const imf_check_star &s : IMF_CheckStars) {par.push_back(s.parent);}
     std::sort(par.begin(), par.end());
     for(size_t a = 0, b = 0; a < par.size(); a = b) {while(b < par.size() && par[b] == par[a]) {b++;} cnt[4] = DMAX(cnt[4], (double)(b - a));}}
    MPI_Allreduce(MPI_IN_PLACE, gsum.data(), (int)gsum.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double gs_max = 0;
    for(size_t x = 0; x < all.size(); x++) {gs_max = DMAX(gs_max, fabs(gsum[x] - all[x].m) / DMAX(all[x].m, MIN_REAL_NUMBER));}
    /* cells */
    double dmax[5] = {0, 0, 0, 0, 0}, tot[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}; /* dM, du, dv, dB, |B|max; M, p before; M, p after; sum m|v| */
    for(int j = 0; j < N_gas && j < (int)IMF_CheckState.size(); j++) {
        if(P[j].Type != 0) continue;
        const imf_cell_state &c = IMF_CheckState[j];
        double B1[3] = {0, 0, 0}, Bn = sqrt(c.B[0]*c.B[0] + c.B[1]*c.B[1] + c.B[2]*c.B[2]);
#ifdef MAGNETIC
        for(int k = 0; k < 3; k++) {B1[k] = CellP[j].B[k];}
#endif
        dmax[0] = DMAX(dmax[0], fabs(P[j].Mass - (c.M - dMk[j])) / c.M);
        dmax[1] = DMAX(dmax[1], fabs(CellP[j].InternalEnergy - c.u) / DMAX(c.u, MIN_REAL_NUMBER));
        for(int k = 0; k < 3; k++) {
            dmax[2] = DMAX(dmax[2], fabs(P[j].Vel[k] - c.v[k]));
            dmax[3] = DMAX(dmax[3], fabs(B1[k] - (c.B[k] - dBk[3 * (size_t)j + k])) / DMAX(Bn, MIN_REAL_NUMBER));
            tot[1+k] += c.M * c.v[k]; tot[5+k] += P[j].Mass * P[j].Vel[k]; tot[8] += c.M * fabs(c.v[k]);
        }
        dmax[4] = DMAX(dmax[4], Bn);
        tot[0] += c.M; tot[4] += P[j].Mass;
    }
    for(int k = 0; k < 4; k++) {tot[k] += IMF_CheckStarMom0[k];}
    for(const imf_check_star &s : IMF_CheckStars) {
        tot[4] += P[s.index].Mass;
        for(int k = 0; k < 3; k++) {tot[5+k] += P[s.index].Mass * P[s.index].Vel[k]; tot[8] += P[s.index].Mass * fabs(P[s.index].Vel[k]);}
    }
    double gmax[5], gtot[9], gmaxper;
    MPI_Allreduce(dmax, gmax, 5, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(tot, gtot, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&cnt[4], &gmaxper, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, cnt, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        double dp = sqrt(pow(gtot[5]-gtot[1],2) + pow(gtot[6]-gtot[2],2) + pow(gtot[7]-gtot[3],2));
        printf("IMF UNDO CHECK: stars=%d kept=%ld failed=%ld dup_keys=%ld orphan_grants=%.0f max_per_parent=%.0f cell_dM=%.3e cell_du=%.3e cell_dv=%.3e "
               "cell_dB=%.3e B_max=%.3e grant_sum=%.3e tot_dM=%.3e tot_dp=%.3e donors=%.0f not_blocked=%.0f not_cooled=%.0f\n",
               (int)all.size(), n_kept, (long)all.size() - n_kept, n_dup, cnt[0], gmaxper, gmax[0], gmax[1], gmax[2], gmax[3], gmax[4], gs_max,
               (gtot[4]-gtot[0])/gtot[0], dp / DMAX(gtot[8], MIN_REAL_NUMBER), cnt[1], cnt[2], cnt[3]);
    }
}
#endif

/* IMFAccretionMode 1 and 2: the star's own cell first, then gas within the radius that encloses 2-2.5 times the mass still
   missing. No maximum radius, no density in the radius, no pass limit
   that rejects a star.
   1 (own cell first, one star per cell): a star lighter than its cell is taken from that cell alone; a heavier one takes the whole cell (the cell is
     removed) and the rest from the neighbours; a cell gives to one star per call; ionised cells give too.
   2 (Stella, full IMF sampling): a star lighter than its cell takes an equal share from the cell's neighbourhood (at least
     the parent's kernel radius), as mode 0; a heavier one takes the whole cell and the rest from the neighbours.
   Returns the number of neighbour rounds; *incomplete_total_out = stars still more than 1% short (undone by the caller). */
static int imf_accrete_enclosed_mass(int *incomplete_total_out)
{
    const int mode1 = (IMF_AccretionModeParam == 1);
    std::vector<int> stars;
    for(int i = 0; i < NumPart; i++) {if(STELLA_OWNS_STAR(P[i]) && P[i].sampled == 0 && P[i].MstarSampleIMF[0] > 0) {stars.push_back(i);}}
    const int ns = (int)stars.size();
    std::vector<double> h0(ns), R(ns), Rlo(ns, 0.0), Rhi(ns, -1.0), Mhi(ns, 0.0), Menc(ns, 0.0), enc;
    std::vector<char> settled(ns, 1), active(ns, 0), dead(ns, 0), nsame(ns, 0); std::vector<double> eprev(ns, -1.0);
    auto count_pass = [&]() {
        enc.assign(NumPart, 0.0); double *save = IMF_MassAccreted; IMF_MassAccreted = enc.data();
        IMF_AccretionMode = 0; assign_stellar_masses_xchange(); IMF_MassAccreted = save; IMF_AccretionMode = 1;};
    auto removal_pass = [&](int amode) {
        std::vector<double> pm(NumPart, 0.0); double *save = IMF_MassAccreted; IMF_MassAccreted = pm.data();
        IMF_AccretionMode = amode; assign_stellar_masses_xchange(); IMF_MassAccreted = save; IMF_AccretionMode = 1;
        for(int i = 0; i < NumPart; i++) {IMF_MassAccreted[i] += pm[i];}};
    if(mode1) {IMF_Owner.assign(N_gas, imf_star_key{-1, -1});} else {IMF_Owner.clear();}

    /* the star's own cell */
    IMF_ParentTake.assign(NumPart, 0.0);
    std::vector<std::pair<int, double> > left; /* (parent, mass left) for parents with more than one star in this call */
    long conv[2] = {0, 0}, conv_tot[2];
    for(int s = 0; s < ns; s++) {
        int i = stars[s], p = (int)P[i].MstarSampleIMF[1];
        h0[s] = P[i].KernelRadius; if(h0[s] <= 0) {h0[s] = All.ForceSoftening[P[i].Type] * 5.0;}
        double Ms = P[i].MstarSampleIMF[0] / UNIT_MASS_IN_SOLAR, avail = P[p].Mass, take = 0;
        size_t q; for(q = 0; q < left.size(); q++) {if(left[q].first == p) {avail = left[q].second; break;}}
        if(Ms >= avail) {take = avail; if(avail > 0) {conv[0]++;}} else if(mode1) {take = Ms;}
        if(q < left.size()) {left[q].second = avail - take;} else {left.push_back(std::make_pair(p, avail - take));}
        IMF_ParentTake[i] = take; P[i].KernelRadius = 0.01 * h0[s]; P[i].MstarSampleIMF[2] = (take > 0) ? 1.0 : 0.0;
        if(take > 0) {conv[1]++;}
    }
    MPI_Allreduce(conv, conv_tot, 2, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(conv_tot[1] > 0) {removal_pass(2);}
    IMF_CellsConvertedThisCall = (int)conv_tot[0];
    if(ThisTask == 0 && conv_tot[1] > 0) {printf("RESOLVEDISM IMF: mode %d, %ld stars took mass from their own cell, %ld cells converted completely\n", IMF_AccretionModeParam, conv_tot[1], conv_tot[0]);}

    /* the neighbours */
    int outer, passes_max = 0;
    for(outer = 0; outer < 30; outer++) {
        int need = 0, need_tot = 0;
        for(int s = 0; s < ns; s++) {
            int i = stars[s]; double Ms = P[i].MstarSampleIMF[0] / UNIT_MASS_IN_SOLAR;
            active[s] = (!dead[s] && Ms - IMF_MassAccreted[i] > 0.01 * Ms); settled[s] = !active[s];
            if(active[s]) {need++; if(outer == 0) {R[s] = h0[s];} Rlo[s] = 0; Rhi[s] = -1; Mhi[s] = 0; nsame[s] = 0; eprev[s] = -1;}
        }
        MPI_Allreduce(&need, &need_tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if(need_tot == 0) {break;}
        int pass;
        for(pass = 0; pass < 200; pass++) {
            int uns = 0, uns_tot = 0;
            for(int s = 0; s < ns; s++) {
                int i = stars[s];
                if(!settled[s]) {P[i].KernelRadius = R[s]; P[i].MstarSampleIMF[2] = 1.0; uns++;} else {P[i].MstarSampleIMF[2] = 0;}
            }
            MPI_Allreduce(&uns, &uns_tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            if(uns_tot == 0) {break;}
            count_pass();
            for(int s = 0; s < ns; s++) {
                if(settled[s]) {continue;}
                int i = stars[s]; double rem = P[i].MstarSampleIMF[0] / UNIT_MASS_IN_SOLAR - IMF_MassAccreted[i], e = enc[i];
                if(e >= 2.0 * rem) {
                    if(e <= 2.5 * rem || (!mode1 && R[s] <= h0[s] * (1 + 1e-12))) {Menc[s] = e; settled[s] = 1; continue;}
                    Rhi[s] = R[s]; Mhi[s] = e;
                    if(Rlo[s] > 0 && Rhi[s] - Rlo[s] < 1e-3 * Rhi[s]) {Menc[s] = e; settled[s] = 1; continue;} /* one cell holds more than 2.5 times the need: take less than half of it */
                    R[s] = (Rlo[s] > 0) ? 0.5 * (Rlo[s] + Rhi[s]) : R[s] / 1.26;
                } else {
                    Rlo[s] = R[s];
                    if(Rhi[s] > 0) {
                        if(Rhi[s] - Rlo[s] < 1e-3 * Rhi[s]) {R[s] = Rhi[s]; Menc[s] = Mhi[s]; settled[s] = 1; continue;}
                        R[s] = 0.5 * (Rlo[s] + Rhi[s]);
                    } else { /* 8 doublings (256 times the radius) without any more gas: no free gas left for this star */
                        if(e <= eprev[s] * (1 + 1e-12)) {nsame[s]++;} else {nsame[s] = 0;} eprev[s] = e;
                        R[s] *= 2.0; if(nsame[s] >= 8 || R[s] > 1e15 * h0[s]) {dead[s] = 1; settled[s] = 1;}}
                }
            }
        }
        if(pass > passes_max) {passes_max = pass;}
        for(int s = 0; s < ns; s++) {
            int i = stars[s];
            if(!settled[s]) {if(Rhi[s] > 0) {R[s] = Rhi[s]; Menc[s] = Mhi[s];} else {dead[s] = 1;} settled[s] = 1;}
            if(active[s] && !dead[s] && Menc[s] > 0) {
                double f = (P[i].MstarSampleIMF[0] / UNIT_MASS_IN_SOLAR - IMF_MassAccreted[i]) / Menc[s]; if(f > 0.5) {f = 0.5;}
                P[i].KernelRadius = R[s]; P[i].MstarSampleIMF[2] = f;
            } else {P[i].MstarSampleIMF[2] = 0;}
        }
        removal_pass(1);
    }
    int inc = 0, inc_tot = 0, pm_tot = 0;
    for(int s = 0; s < ns; s++) {int i = stars[s]; double Ms = P[i].MstarSampleIMF[0] / UNIT_MASS_IN_SOLAR; if(Ms - IMF_MassAccreted[i] > 0.01 * Ms) {inc++;} P[i].MstarSampleIMF[2] = 0;}
    MPI_Allreduce(&inc, &inc_tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&passes_max, &pm_tot, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(ThisTask == 0 && (outer > 1 || pm_tot > 3)) {printf("RESOLVEDISM IMF: mode %d, %d neighbour rounds, up to %d radius passes\n", IMF_AccretionModeParam, outer, pm_tot);}
    IMF_ParentTake.clear(); IMF_Owner.clear();
    *incomplete_total_out = inc_tot;
    return outer;
}

/* =========================================================================== */
/*  Top-level routine: pre-compute f_acc, run accretion walk, finalize stars    */
/* =========================================================================== */
void assign_stellar_masses(void)
{
    int i, k;

    /* Count unsampled stars (spawned by sfr_eff.cc with sampled=0) */
    int nstars_local = 0;
#ifdef STELLA_SELFCHECK
    int n_selfcheck_tree = 0;
#endif
    for(i = 0; i < NumPart; i++)
        if(STELLA_OWNS_STAR(P[i]) && P[i].sampled == 0 && P[i].MstarSampleIMF[0] > 0) nstars_local++;

    int nstars_total;
    IMF_CellsConvertedThisCall = 0;
    MPI_Allreduce(&nstars_local, &nstars_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(nstars_total == 0) return;

    if(ThisTask == 0) printf("RESOLVEDISM IMF: accreting mass for %d new stars\n", nstars_total);
#ifdef TEST_IMF_FAILED_DRAW_RESTORE_CHECK
    imf_check_save();
#endif
    PRINT_STATUS(" ..IMF accretion walk for single stars");
    IMF_DonorLog.clear(); IMF_Grants.clear();

    /* Allocate accumulators (persist across iterations, zeroed each pass) */
    IMF_MassAccreted = (double *) mymalloc("IMF_MassAccreted", NumPart * sizeof(double));
    IMF_RmaxDonor.assign(NumPart, 0.0); IMF_PosAccreted.assign((size_t)NumPart * 3, 0.0);
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
    IMF_OriginAccreted.assign((size_t)NumPart * N_METAL_ORIGIN_SLOTS, 0.0);
#endif
    IMF_MomAccreted = (double *) mymalloc("IMF_MomAccreted", NumPart * 3 * sizeof(double));
#ifdef METALS
    IMF_MetalAccreted = (double *) mymalloc("IMF_MetalAccreted", NumPart * sizeof(double));
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    IMF_ElemAccreted = (double *) mymalloc("IMF_ElemAccreted", NumPart * NUM_RESOLVEDISM_ELEMENTS * sizeof(double));
#endif

    /* Zero accumulators before first pass */
    memset(IMF_MassAccreted, 0, NumPart * sizeof(double));
    memset(IMF_MomAccreted, 0, NumPart * 3 * sizeof(double));
#ifdef METALS
    memset(IMF_MetalAccreted, 0, NumPart * sizeof(double));
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    memset(IMF_ElemAccreted, 0, NumPart * NUM_RESOLVEDISM_ELEMENTS * sizeof(double));
#endif

    int iter = 0, max_iter = 10;
    int incomplete_total = 0;

    if(IMF_AccretionModeParam > 0) {iter = imf_accrete_enclosed_mass(&incomplete_total); max_iter = 30;} else
    do {
        /* --- Set R_acc for this iteration --- */
        for(i = 0; i < NumPart; i++) {
            if(!STELLA_OWNS_STAR(P[i]) || P[i].sampled != 0 || P[i].MstarSampleIMF[0] <= 0) continue;

            double M_star_code = P[i].MstarSampleIMF[0] / UNIT_MASS_IN_SOLAR;
            double rho = P[i].FormationDensity / All.cf_a3inv; /* convert physical back to comoving for volume estimate */
            if(rho <= 0) rho = 1e-30;

            double h_parent = P[i].KernelRadius;
            if(h_parent <= 0) h_parent = All.ForceSoftening[P[i].Type] * 5.0;

            /* On iterations after the first, check if this star is already converged */
            if(iter > 0) {
                double deficit = M_star_code - IMF_MassAccreted[i];
                if(deficit <= 0.01 * M_star_code) {
                    P[i].MstarSampleIMF[2] = 0; /* converged — skip */
                    continue;
                }
                /* Expand radius for another attempt */
                h_parent *= 1.5;
            }

            /* Estimate R_acc from density: want M_enclosed >= 2 * M_star */
            double M_remaining = (iter > 0) ? (M_star_code - IMF_MassAccreted[i]) : M_star_code;
            double M_kernel = (4.0/3.0) * M_PI * h_parent * h_parent * h_parent * rho;
            double R_acc = h_parent;
            if(2.0 * M_remaining > M_kernel && M_kernel > 0) {
                R_acc = h_parent * pow(2.0 * M_remaining / M_kernel, 1.0/3.0);
            }

            P[i].KernelRadius = R_acc;
            P[i].MstarSampleIMF[2] = 1.0; /* dummy positive value so active_check passes */
        }

        /* --- PASS 1: Count actual enclosed mass --- */
        IMF_AccretionMode = 0;
        /* Use a temporary accumulator for enclosed mass (reuse MassAccreted buffer but save/restore) */
        double *IMF_MassEnclosed = (double *) mymalloc("IMF_MassEnclosed", NumPart * sizeof(double));
        memset(IMF_MassEnclosed, 0, NumPart * sizeof(double));
        /* Temporarily swap the accumulator pointer */
        double *save_MassAccreted = IMF_MassAccreted;
        IMF_MassAccreted = IMF_MassEnclosed;
        assign_stellar_masses_xchange();
        IMF_MassAccreted = save_MassAccreted; /* restore */

        /* --- Compute correct f_acc from actual enclosed mass --- */
        for(i = 0; i < NumPart; i++) {
            if(!STELLA_OWNS_STAR(P[i]) || P[i].sampled != 0 || P[i].MstarSampleIMF[0] <= 0) continue;
            if(P[i].MstarSampleIMF[2] <= 0) continue; /* already converged */

            double M_star_code = P[i].MstarSampleIMF[0] / UNIT_MASS_IN_SOLAR;
            double M_remaining = (iter > 0) ? (M_star_code - save_MassAccreted[i]) : M_star_code;
            double M_enclosed = IMF_MassEnclosed[i];

            double f_acc;
            if(M_enclosed > 0) {
                f_acc = M_remaining / M_enclosed;
            } else {
                f_acc = 0; /* no neighbors found */
            }
            /* Cap at 0.5 per cell */
            if(f_acc > 0.5) f_acc = 0.5;
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
            if(P[i].PopIIIStar && M_enclosed < 2.0 * M_remaining) {f_acc = 0;} /* Pop III: take mass only once the whole remainder is enclosed */
#endif

            P[i].MstarSampleIMF[2] = f_acc;

        }
        myfree(IMF_MassEnclosed);

        /* --- PASS 2: Remove mass with correct f_acc --- */
        IMF_AccretionMode = 1;
        /* Zero the per-pass portion of accumulators (MassAccreted keeps running total across iterations) */
        /* We need a temporary to capture THIS pass's accreted mass */
        double *IMF_PassMass = (double *) mymalloc("IMF_PassMass", NumPart * sizeof(double));
        memset(IMF_PassMass, 0, NumPart * sizeof(double));
        /* BUGFIX 2026-06-30: do NOT zero Mom/Metal/Elem accumulators per pass.
         * Accretion is iterative (radius expands over up to 10 passes). These are
         * accreted ONLY in the removal pass (mode 1) and must accumulate across all
         * passes, just like the mass running-total below (IMF_MassAccreted += PassMass).
         * Previously memset here every pass -> multi-pass stars kept only the LAST
         * pass's metals/momentum, divided by the FULL accreted mass -> near-pure-H
         * stars with BirthMetallicity=0 (68% of stars), corrupting every
         * metallicity-dependent lookup (lifetimes, luminosities, yields, remnants).
         * They are zeroed once before the do-loop, so accumulation is correct. */
        double *save2 = IMF_MassAccreted;
        IMF_MassAccreted = IMF_PassMass;
        assign_stellar_masses_xchange();
        IMF_MassAccreted = save2;
        /* Add this pass's accreted mass to running total */
        for(i = 0; i < NumPart; i++) IMF_MassAccreted[i] += IMF_PassMass[i];
        myfree(IMF_PassMass);

        /* Check for incomplete accretion */
        int incomplete_local = 0;
        for(i = 0; i < NumPart; i++) {
            if(!STELLA_OWNS_STAR(P[i]) || P[i].sampled != 0 || P[i].MstarSampleIMF[0] <= 0) continue;
            double M_star_code = P[i].MstarSampleIMF[0] / UNIT_MASS_IN_SOLAR;
            double deficit = M_star_code - IMF_MassAccreted[i];
            if(deficit > 0.01 * M_star_code) incomplete_local++;
        }
        MPI_Allreduce(&incomplete_local, &incomplete_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        iter++;

        if(ThisTask == 0 && incomplete_total > 0)
            printf("IMF accretion pass %d: %d stars with >1%% mass deficit, iterating\n", iter, incomplete_total);
    } while(incomplete_total > 0 && iter < max_iter);

    if(ThisTask == 0 && iter >= max_iter && incomplete_total > 0)
        printf("WARNING: IMF accretion did not converge after %d passes, %d stars incomplete\n", max_iter, incomplete_total);

    /* === Post-processing: set star mass, CoM velocity, metallicity, then finalize === */
    /* Allocate local IMF logging buffers */
    double *imf_x = (double *)mymalloc("imf_x", DMAX(nstars_local,1) * sizeof(double));
    double *imf_y = (double *)mymalloc("imf_y", DMAX(nstars_local,1) * sizeof(double));
    double *imf_z = (double *)mymalloc("imf_z", DMAX(nstars_local,1) * sizeof(double));
    double *imf_mdrawn = (double *)mymalloc("imf_mdrawn", DMAX(nstars_local,1) * sizeof(double));
    double *imf_macc = (double *)mymalloc("imf_macc", DMAX(nstars_local,1) * sizeof(double));
    double *imf_racc = (double *)mymalloc("imf_racc", DMAX(nstars_local,1) * sizeof(double));
    double *imf_zbirth = (double *)mymalloc("imf_zbirth", DMAX(nstars_local,1) * sizeof(double));
    double *imf_nH = (double *)mymalloc("imf_nH", DMAX(nstars_local,1) * sizeof(double));
    double *imf_T = (double *)mymalloc("imf_T", DMAX(nstars_local,1) * sizeof(double));
    long long *imf_id = (long long *)mymalloc("imf_id", DMAX(nstars_local,1) * sizeof(long long));
    std::vector<double> imf_rdon(DMAX(nstars_local,1), 0.0); /* farthest donor distance [physical kpc] */
    int nimf = 0;
    int n_failed_draws = 0; double m_failed_drawn = 0; /* draws undone this call */
    std::vector<imf_star_key> failed_mine; std::vector<int> failed_index;
    int birth_parent = -1, birth_sibling = 0; /* which star of its parent cell in this call, from 0 (the stars of one cell are spawned in a row) */

    for(i = 0; i < NumPart; i++)
    {
        if(!STELLA_OWNS_STAR(P[i]) || P[i].sampled != 0 || P[i].MstarSampleIMF[0] <= 0) continue;
        birth_sibling = ((int)P[i].MstarSampleIMF[1] == birth_parent) ? birth_sibling + 1 : 0; birth_parent = (int)P[i].MstarSampleIMF[1];
        int birth_placed = 0; double birth_dist = 0;

        double M_drawn = P[i].MstarSampleIMF[0]; /* solar masses */
        double mass_acc = IMF_MassAccreted[i];
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
        if(P[i].PopIIIStar && M_drawn / UNIT_MASS_IN_SOLAR - mass_acc > 0.01 * M_drawn / UNIT_MASS_IN_SOLAR) {
            printf("POPIII SF: ID=%llu M_drawn=%.2f gathered %.3f Msun only: returned to the donors, no star\n", (unsigned long long)P[i].ID, M_drawn, mass_acc * UNIT_MASS_IN_SOLAR);
            failed_mine.push_back(imf_star_key_of(i)); failed_index.push_back(i);
            int iparent = (int)P[i].MstarSampleIMF[1];
#ifdef TEST_IMF_FAILED_DRAW_RESTORE_CHECK
            imf_check_record(i, mass_acc, 0, iparent);
#endif
            P[i].Mass = 0; P[i].MstarSampleIMF[0] = 0; P[i].MstarSampleIMF[1] = 0; P[i].MstarSampleIMF[2] = 0; P[i].sampled = 1; TreeMomentsStaleFlag = 1;
            force_add_element_to_tree(iparent, i); /* zero-mass placeholder until the next rearrange removes it */
            continue;
        }
#endif

        int draw_failed = (M_drawn / UNIT_MASS_IN_SOLAR - mass_acc > 0.01 * M_drawn / UNIT_MASS_IN_SOLAR); /* >1% short after the passes */
#ifdef TEST_IMF_FAIL_EVERY_DRAW_BEFORE_TIME
        if(All.Time < (TEST_IMF_FAIL_EVERY_DRAW_BEFORE_TIME)) {draw_failed = 1;} /* test: the draw fails whatever it collected */
#endif
        if(draw_failed) { /* failed draw, undone on the donors below */
            printf("RESOLVEDISM IMF FAILED DRAW: ID=%llu M_drawn=%.4f collected=%.4e Msun\n", (unsigned long long)P[i].ID, M_drawn, mass_acc * UNIT_MASS_IN_SOLAR);
            failed_mine.push_back(imf_star_key_of(i)); failed_index.push_back(i);
            int iparent = (int)P[i].MstarSampleIMF[1];
#ifdef TEST_IMF_FAILED_DRAW_RESTORE_CHECK
            imf_check_record(i, mass_acc, 0, iparent);
#endif
            P[i].Mass = 0; P[i].MstarSampleIMF[0] = 0; P[i].MstarSampleIMF[1] = 0; P[i].MstarSampleIMF[2] = 0; P[i].sampled = 1; TreeMomentsStaleFlag = 1;
            force_add_element_to_tree(iparent, i); /* zero-mass placeholder until the next rearrange removes it */
            n_failed_draws++; m_failed_drawn += M_drawn;
            continue;
        }

        /* Star mass = actual mass accreted (exact conservation) */
        P[i].Mass = mass_acc; TreeMomentsStaleFlag = 1;

        /* CoM velocity from all donor cells */
        if(mass_acc > 0) {
            for(k=0;k<3;k++) P[i].Vel[k] = IMF_MomAccreted[i*3+k] / mass_acc;
            if(IMF_AccretionModeParam == 1) {for(k=0;k<3;k++) {P[i].Pos[k] += IMF_PosAccreted[i*3+k] / mass_acc;}} /* mode 1: the star sits at the centre of mass of its gas (before the tree insertion below) */
            force_raise_motion_bound(i);
        }
        { /* no star stays on its surviving parent cell or on an earlier star of that cell: set off by IMF_BIRTH_OFFSET kernel radii (at least what the tree resolves, as for split cells), the star only */
            int ip = (int)P[i].MstarSampleIMF[1];
            if(P[ip].Mass > 0 || birth_sibling > 0) {
                unsigned long long rs = resolvedism_rng_mix64(resolvedism_rng_seed(i, RESOLVEDISM_RNG_DRAW_BIRTH_OFFSET) ^ (unsigned long long)birth_sibling); /* the sibling number: identities repeat after 31 spawns of one cell */
                double c = 2. * resolvedism_rng_uniform(&rs) - 1., s = sqrt(DMAX(0., 1. - c * c)), phi = 2. * M_PI * resolvedism_rng_uniform(&rs);
                birth_dist = DMAX(IMF_BIRTH_OFFSET * P[ip].KernelRadius, 2. * EPSILON_FOR_TREERND_SUBNODE_SPLITTING * DMAX(ForceSoftening_KernelRadius(ip), ForceSoftening_KernelRadius(i)));
                P[i].Pos[0] += birth_dist * s * cos(phi); P[i].Pos[1] += birth_dist * s * sin(phi); P[i].Pos[2] += birth_dist * c;
                birth_placed = 1;
            }
            (void) birth_placed; (void) birth_dist;
        }
        ESTEP_BOOK(EBK_IMF_KIN, 0.5 * P[i].Mass * P[i].Vel.norm_sq() * All.cf_a2inv); /* star kinetic energy: minus the donors' = inelastic loss */

        /* Mass-weighted metallicity */
#ifdef METALS
        P[i].Metallicity[0] = (mass_acc > 0) ? IMF_MetalAccreted[i] / mass_acc : 0;
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
        /* 28-slot layout: Met[0]=total Z, Met[1]=H, Met[2]=He, Met[3..27]=metals.
         * IMF_ElemAccreted[] is in 27-element table order (H=0..Zn=26); write each
         * into Met[MET_OF(k)] and compute Met[0] from metal sum. */
        if(mass_acc > 0) {
            double Z_sum = 0;
            for(k = 0; k < NUM_RESOLVEDISM_ELEMENTS; k++) {
                P[i].Metallicity[MET_OF(k)] = IMF_ElemAccreted[i*NUM_RESOLVEDISM_ELEMENTS+k] / mass_acc;
                if(k >= ELEM_C) Z_sum += P[i].Metallicity[MET_OF(k)];
            }
            P[i].Metallicity[0] = Z_sum;
            /* Force Σ Met[1..27] = 1 bit-exact via H from conservation. */
            double X_H_new = 1.0 - P[i].Metallicity[0] - P[i].Metallicity[MET_OF(ELEM_He)];
            if(X_H_new < 0) X_H_new = 0;
            P[i].Metallicity[MET_OF(ELEM_H)] = (MyFloat)X_H_new;
        } else {
            for(k = 0; k < NUM_METAL_SPECIES; k++) P[i].Metallicity[k] = 0;
        }
#endif
        P[i].BirthMetallicity = P[i].Metallicity[0];  /* total Z, slot 0 in both layouts */
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
        for(k = 0; k < N_METAL_ORIGIN_SLOTS; k++) {P[i].BirthMetalMassFrom[k] = (mass_acc > 0) ? IMF_OriginAccreted[(size_t)i*N_METAL_ORIGIN_SLOTS+k] / mass_acc : 0;} /* mass-weighted over the donor cells */
#endif
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
        if(P[i].PopIIIStar) { /* accreted above Z_crit: keeps its mass, labelled Pop II */
            if(!popIII_gas_is_pristine(P[i].BirthMetallicity, All.PopIII_Zcrit_solar * All.SolarAbundances[0])) {P[i].PopIIIStar = 0;}
            printf("POPIII STAR: ID=%llu M_drawn=%.2f M_acc=%.3f Z_birth=%.3e popIII=%d\n", (unsigned long long)P[i].ID, M_drawn, mass_acc * UNIT_MASS_IN_SOLAR, P[i].BirthMetallicity, (int)P[i].PopIIIStar);
        }
#endif

        /* Log SF + IMF accretion info */
        imf_x[nimf] = P[i].Pos[0];
        imf_y[nimf] = P[i].Pos[1];
        imf_z[nimf] = P[i].Pos[2];
        imf_mdrawn[nimf] = M_drawn;
        imf_macc[nimf] = mass_acc * UNIT_MASS_IN_SOLAR;
        imf_racc[nimf] = P[i].KernelRadius;
        imf_rdon[nimf] = IMF_RmaxDonor[i] * All.cf_atime * UNIT_LENGTH_IN_KPC;
        imf_zbirth[nimf] = P[i].BirthMetallicity;
        imf_id[nimf] = (long long)P[i].ID;
        imf_nH[nimf] = P[i].FormationDensity * UNIT_DENSITY_IN_CGS * HYDROGEN_MASSFRAC / PROTONMASS_CGS; /* already physical at formation */
        imf_T[nimf] = P[i].MstarSampleIMF[3]; /* CellP.Temp stored at spawn time */
        nimf++;

        int iparent = (int)P[i].MstarSampleIMF[1]; /* read before finalize clears the temporary slots */
#ifdef TEST_IMF_FAILED_DRAW_RESTORE_CHECK
        imf_check_record(i, mass_acc, 1, iparent);
#endif
#ifdef STELLA_WRITE_STAR_BIRTH_RECORDS
        stella_birth_record_add(i, iparent, M_drawn);
#endif
        finalize_sampled_star(i, M_drawn);
        force_add_element_to_tree(iparent, i); /* deferred tree insertion beside the parent cell */
#ifdef STELLA_SELFCHECK
        { /* star linked into its parent's node, the placement distance off a surviving parent; the parent itself may have drifted out of its build-time leaf */
            int no = Father[i], same = (no >= All.MaxPart && no == Father[iparent]); double dmax = 0, d2 = 0;
            for(k = 0; k < 3; k++) {d2 += (P[i].Pos[k] - P[iparent].Pos[k]) * (P[i].Pos[k] - P[iparent].Pos[k]);}
            for(k = 0; k < 3 && same; k++) {dmax = DMAX(dmax, fabs(P[i].Pos[k] - Nodes[no].center[k]) / (0.5 * Nodes[no].len));}
            if(birth_placed && P[iparent].Mass > 0 && !(d2 > 0 && sqrt(d2) <= (1 + 1.0e-9) * birth_dist)) {same = 0;} /* mode 1: a surviving parent gave all of the star's gas, the centre of mass is its position */
            if(!birth_placed && P[iparent].Mass > 0) {same = 0;}
            STELLA_CHECK("tree_insert", same, "ID=%llu parent=%d node=%d parent_node=%d dist_over_halflen=%g dist_to_parent=%g placed=%d", (unsigned long long)P[i].ID, iparent, no, Father[iparent], dmax, sqrt(d2), birth_placed);
            n_selfcheck_tree++;
        }
#endif
    }

#ifdef STELLA_SELFCHECK
    STELLA_CHECK_RAN("tree_insert", n_selfcheck_tree);
#endif
    imf_undo_failed_draws(failed_mine); /* collective */
    if(!failed_index.empty()) { /* IMFinfo lists kept stars only */
        std::sort(failed_index.begin(), failed_index.end());
        IMF_DonorLog.erase(std::remove_if(IMF_DonorLog.begin(), IMF_DonorLog.end(), [&](const imf_donor_log_entry &e) {return std::binary_search(failed_index.begin(), failed_index.end(), e.star_index);}), IMF_DonorLog.end());
    }
    /* Gather SF info and write to SFinfo.txt on rank 0 */
    {
        int nimf_total = 0;
        MPI_Allreduce(&nimf, &nimf_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#ifdef SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR
        if(nimf_total > 0) {All.StarFormationHasSetIn = 1;} /* stars kept after their draw (a failed draw is gone again): from the total, so on every task alike */
#endif
#ifdef TEST_IMF_FAILED_DRAW_RESTORE_CHECK
        imf_check_compare();
#endif
        double fl_loc[2] = {(double)n_failed_draws, m_failed_drawn}, fl_glob[2];
        MPI_Allreduce(fl_loc, fl_glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(ThisTask == 0 && fl_glob[0] > 0) {printf("RESOLVEDISM IMF: %d failed draws (drawn %.3f Msun) returned to their parent cells\n", (int)fl_glob[0], fl_glob[1]);}
        if(nimf_total > 0)
        {
            int *recvcounts = NULL, *displs = NULL;
            double *all_x=NULL, *all_y=NULL, *all_z=NULL, *all_mdrawn=NULL, *all_macc=NULL;
            double *all_racc=NULL, *all_zbirth=NULL, *all_nH=NULL, *all_T=NULL;
            long long *all_id = NULL;
            if(ThisTask == 0) {
                recvcounts = (int *)mymalloc("recvcounts_imf", NTask * sizeof(int));
                displs = (int *)mymalloc("displs_imf", NTask * sizeof(int));
            }
            MPI_Gather(&nimf, 1, MPI_INT, recvcounts, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if(ThisTask == 0) {
                displs[0] = 0;
                for(i = 1; i < NTask; i++) {displs[i] = displs[i-1] + recvcounts[i-1];}
                all_x = (double *)mymalloc("aimf_x", nimf_total * sizeof(double));
                all_y = (double *)mymalloc("aimf_y", nimf_total * sizeof(double));
                all_z = (double *)mymalloc("aimf_z", nimf_total * sizeof(double));
                all_mdrawn = (double *)mymalloc("aimf_md", nimf_total * sizeof(double));
                all_macc = (double *)mymalloc("aimf_ma", nimf_total * sizeof(double));
                all_racc = (double *)mymalloc("aimf_ra", nimf_total * sizeof(double));
                all_zbirth = (double *)mymalloc("aimf_zb", nimf_total * sizeof(double));
                all_nH = (double *)mymalloc("aimf_nH", nimf_total * sizeof(double));
                all_T = (double *)mymalloc("aimf_T", nimf_total * sizeof(double));
                all_id = (long long *)mymalloc("aimf_id", nimf_total * sizeof(long long));
            }
            MPI_Gatherv(imf_x, nimf, MPI_DOUBLE, all_x, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(imf_y, nimf, MPI_DOUBLE, all_y, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(imf_z, nimf, MPI_DOUBLE, all_z, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(imf_mdrawn, nimf, MPI_DOUBLE, all_mdrawn, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(imf_macc, nimf, MPI_DOUBLE, all_macc, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(imf_racc, nimf, MPI_DOUBLE, all_racc, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            std::vector<double> all_rdon(ThisTask == 0 ? DMAX(nimf_total,1) : 1, 0.0);
            MPI_Gatherv(imf_rdon.data(), nimf, MPI_DOUBLE, all_rdon.data(), recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(imf_zbirth, nimf, MPI_DOUBLE, all_zbirth, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(imf_nH, nimf, MPI_DOUBLE, all_nH, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(imf_T, nimf, MPI_DOUBLE, all_T, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(imf_id, nimf, MPI_LONG_LONG, all_id, recvcounts, displs, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
            if(ThisTask == 0) {
                double worst_err = 0; int worst_idx = 0;
                for(i = 0; i < nimf_total; i++) {
                    fprintf(FdSFinfo, "%12.6f %9.4f %9.4f %9.4f %10lld %8.4f %8.4f %10.6f %10.4e %10.2f %10.2e %10.6f\n",
                        All.Time, all_x[i], all_y[i], all_z[i], all_id[i],
                        all_mdrawn[i], all_macc[i], all_racc[i], all_zbirth[i], all_T[i], all_nH[i], all_rdon[i]);
                    double err = (all_mdrawn[i] > 0) ? fabs(all_macc[i] - all_mdrawn[i]) / all_mdrawn[i] : 0;
                    if(err > worst_err) {worst_err = err; worst_idx = i;}
                }
                fflush(FdSFinfo);
                printf("RESOLVEDISM IMF: drew %d stars, max deviation: ID=%lld M_drawn=%.4f M_acc=%.4f (err=%.2f%%)\n",
                    nimf_total, all_id[worst_idx], all_mdrawn[worst_idx], all_macc[worst_idx], worst_err*100);
                myfree(all_id); myfree(all_T); myfree(all_nH); myfree(all_zbirth); myfree(all_racc);
                myfree(all_macc); myfree(all_mdrawn); myfree(all_z); myfree(all_y); myfree(all_x);
                myfree(displs); myfree(recvcounts);
            }
        }
    }

    /* Write donor log to IMFinfo.txt: one line per (star, donor) pair */
    {
        /* Convert star_index to star_ID and donor dM to solar masses */
        int ndonors_local = (int)IMF_DonorLog.size();
        long long *donor_star_id = (long long *)mymalloc("d_sid", DMAX(ndonors_local,1) * sizeof(long long));
        long long *donor_gas_id = (long long *)mymalloc("d_gid", DMAX(ndonors_local,1) * sizeof(long long));
        double *donor_dM = (double *)mymalloc("d_dM", DMAX(ndonors_local,1) * sizeof(double));
        for(int d = 0; d < ndonors_local; d++) {
            donor_star_id[d] = (long long)P[IMF_DonorLog[d].star_index].ID;
            donor_gas_id[d] = (long long)IMF_DonorLog[d].donor_ID;
            donor_dM[d] = IMF_DonorLog[d].dM * UNIT_MASS_IN_SOLAR;
        }

        int ndonors_total = 0;
        MPI_Allreduce(&ndonors_local, &ndonors_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if(ndonors_total > 0) {
            int *rcounts = NULL, *rdispls = NULL;
            long long *all_star_id = NULL, *all_gas_id = NULL;
            double *all_dM = NULL;
            if(ThisTask == 0) {
                rcounts = (int *)mymalloc("d_rc", NTask * sizeof(int));
                rdispls = (int *)mymalloc("d_rd", NTask * sizeof(int));
            }
            MPI_Gather(&ndonors_local, 1, MPI_INT, rcounts, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if(ThisTask == 0) {
                rdispls[0] = 0;
                for(i = 1; i < NTask; i++) rdispls[i] = rdispls[i-1] + rcounts[i-1];
                all_star_id = (long long *)mymalloc("d_as", ndonors_total * sizeof(long long));
                all_gas_id = (long long *)mymalloc("d_ag", ndonors_total * sizeof(long long));
                all_dM = (double *)mymalloc("d_am", ndonors_total * sizeof(double));
            }
            MPI_Gatherv(donor_star_id, ndonors_local, MPI_LONG_LONG, all_star_id, rcounts, rdispls, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
            MPI_Gatherv(donor_gas_id, ndonors_local, MPI_LONG_LONG, all_gas_id, rcounts, rdispls, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
            MPI_Gatherv(donor_dM, ndonors_local, MPI_DOUBLE, all_dM, rcounts, rdispls, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            if(ThisTask == 0) {
                for(i = 0; i < ndonors_total; i++)
                    fprintf(FdIMFinfo, "%12.6f %12lld %12lld %12.6e\n", All.Time, all_star_id[i], all_gas_id[i], all_dM[i]);
                fflush(FdIMFinfo);
                myfree(all_dM); myfree(all_gas_id); myfree(all_star_id);
                myfree(rdispls); myfree(rcounts);
            }
        }
        myfree(donor_dM); myfree(donor_gas_id); myfree(donor_star_id);
        IMF_DonorLog.clear();
    }

    /* Free IMF logging buffers (LIFO) */
    myfree(imf_id); myfree(imf_T); myfree(imf_nH); myfree(imf_zbirth); myfree(imf_racc);
    myfree(imf_macc); myfree(imf_mdrawn); myfree(imf_z); myfree(imf_y); myfree(imf_x);

    /* Free accumulators (LIFO order for mymalloc) */
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    myfree(IMF_ElemAccreted); IMF_ElemAccreted = NULL;
#endif
#ifdef METALS
    myfree(IMF_MetalAccreted); IMF_MetalAccreted = NULL;
#endif
    myfree(IMF_MomAccreted); IMF_MomAccreted = NULL;
    myfree(IMF_MassAccreted); IMF_MassAccreted = NULL;
    std::vector<double>().swap(IMF_RmaxDonor); std::vector<double>().swap(IMF_PosAccreted);

    if(ThisTask == 0 && iter > 1) printf("RESOLVEDISM IMF: accretion required %d passes\n", iter);
}


#endif /* GALSF_RESOLVEDISM_SAMPLE_IMF */
