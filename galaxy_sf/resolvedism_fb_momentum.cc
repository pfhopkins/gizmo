/* Copyright (c) 2026 Ulrich Steinwandel
 * Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "resolvedism_star_age.h"
#if defined(GALSF_RESOLVEDISM_FB_HEALPIX) || defined(GALSF_RESOLVEDISM_RADPRESSURE_TREERAD)
#include "../gravity/healpix_utils.h"
#endif
#include "../mesh/kernel.h"
#include "resolvedism_fb_shared.h"
#include "resolvedism_selfcheck.h"

/* Resolved-ISM momentum feedback injection: winds, AGB, and radiation pressure.
 * Injects momentum kicks + ejecta mass + metal yields + dust (AGB only).
 * Uses ngb_treefind_pairs_threads, but deposits only into cells with r < h_star (a gather in the star's kernel; STL-406).
 *
 * Called from resolvedism_inject_fb_energy() BEFORE the thermal pass.
 * Pass 0: wind + AGB ejecta (mass + metals + momentum)
 * Pass 1: radiation pressure (momentum only, no mass) */

#ifdef GALSF_RESOLVEDISM_FB

#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
double FB_TestWindPabs = 0, FB_TestWindPvec[3] = {0, 0, 0}, FB_TestWindMcoupled = 0, FB_TestWindZcoupled = 0; /* test: wind momentum/mass delivered by the walk (code units) */
double FB_TestRadpPabs = 0, FB_TestRadpPvec[3] = {0, 0, 0}; /* test: star-side radp momentum delivered by the walk (code units) */
#endif

#define FB_QNORM_MIN 1.0e-6 /* Σ|q| below this: neighbours collinear, no isotropic split exists */

struct kernel_resolvedismFB_momentum {double dp[3], r, wk, dwk, hinv, hinv3, hinv4;};

#define CORE_FUNCTION_NAME resolvedismFB_momentum_evaluate
#define INPUTFUNCTION_NAME particle2in_resolvedismFB_momentum
#define OUTPUTFUNCTION_NAME out2particle_resolvedismFB_momentum
#define CONDITIONFUNCTION_FOR_EVALUATION if(resolvedismFB_momentum_active_check(i,loop_iteration))
#include "../system/code_block_xchange_initialize.h"
#include "../declarations/resolvedism_dgr.h"

#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_NUV_VARIABLE)
#ifdef GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT
/* NUV below 6 eV [erg/s]: the 6-8 eV part of NUV (3.4-8 eV) is already in UV_luminosity (6-13.6 eV) */
static inline double resolvedism_L_NUV_below_6eV(int i) {return DMAX(0., (double)P[i].NUV_luminosity - ((double)P[i].UV_luminosity - (double)P[i].PE_luminosity));}
#else
static inline double resolvedism_L_NUV_below_6eV(int i) {return P[i].NUV_luminosity;} /* 3.4-8 eV */
#endif
#endif

struct INPUT_STRUCT_NAME
{
    MyDouble Pos[3], KernelRadius, Mej;
    /* Bit-exact normalizer measured by the weighting pre-pass; see resolvedism_fb_thermal.cc */
    MyDouble FB_Area_weighted_sum_in;
    MyDouble FB_VecSum_in[3];
    MyDouble FB_QnormSum_in;
    MyDouble StarVel[3];
    MyDouble WindMomentum;
#ifdef COSMIC_RAY_FLUID
    MyDouble WindCREnergy; /* CR energy of a fast wind (FIRE-3: f_CR of the ejecta KE above 1000 km/s) */
#endif
    MyDouble MetalMass;
    MyIDType StarID;
    MyDouble StarMass; /* initial mass in Msun, for diagnostics */
    int fb_channel; /* 1=AGB, 2=wind */
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
    MyFloat StarOrigin[N_METAL_ORIGIN_SLOTS], StarBirthZ; /* the star's inherited origin labels and birth Z */
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    MyDouble ElemYields[NUM_RESOLVEDISM_ELEMENTS];
#endif
#ifdef STELLA_FIRE_YIELD_SLOTS
    MyDouble FireYields[STELLA_FIRE_YIELD_SLOTS];
#endif
#ifdef GALSF_RESOLVEDISM_DUST
    MyDouble DustYields[NUM_RESOLVEDISM_DUST];
#endif
    int NodeList[NODELISTLENGTH];
#ifdef GALSF_RESOLVEDISM_FB_HEALPIX
    MyFloat HpxCount[12];
#endif
}
*DATAIN_NAME, *DATAGET_NAME;

#ifdef GALSF_RESOLVEDISM_RADPRESSURE
/* Star-side radiation-pressure momentum for star i, CODE units (0 if ineligible).
 * Single source of truth: called by particle2in (walk payload) AND once per local
 * star by the channel-3 ledger in resolvedism_fb.cc. LEDGER FIX 2026-07-28:
 * accumulating inside particle2in over-reported by (1+N_export_entries)x on
 * multi-rank runs (same export-repack class as the fb_thermal Mej fix). */
double resolvedism_radp_starside_dp_code(int i)
{
    if(P[i].Mass <= 0) return 0;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    if(P[i].DensityAroundParticle <= 0) return 0;
#endif
    double Mstar, logM, logZ;
    if(!get_star_info(i, &Mstar, &logM, &logZ)) return 0;
    {
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
        /* throttled gate-trace: which return fires? (FBDBG_RP, parsed by test suite) */
        static int rp_dbg_count = 0; int rp_dbg = (P[i].ID <= 8 && rp_dbg_count < 40); if(rp_dbg) rp_dbg_count++;
        #define RP_TRACE(reason, val) do { if(rp_dbg) {printf("FBDBG_RP_GATE star=%llu gate=%s val=%.6e\n", (unsigned long long)P[i].ID, reason, (double)(val)); fflush(stdout);} } while(0)
#else
        #define RP_TRACE(reason, val) do {} while(0)
#endif
        double star_age_yr = resolvedism_star_age_yr(i);
        if(star_age_yr <= 0) {RP_TRACE("age<=0", star_age_yr); return 0;}
        double lifetime_yr = get_star_lifetime(Mstar, logM, logZ);
        if(star_age_yr >= lifetime_yr) {RP_TRACE("dead", star_age_yr); return 0;}
        double table_age = get_star_table_age(star_age_yr, logM, logZ);
        if(table_age <= 0) {RP_TRACE("pms", table_age); return 0;} /* PMS: no radiation pressure */

        double log_age = log10(DMAX(table_age, 100.0));
        double log_Lbol = stellar_log_L_bol(logM, logZ, log_age);
        double Lbol_cgs = pow(10.0, log_Lbol);
        if(Lbol_cgs <= 0) {RP_TRACE("Lbol<=0", Lbol_cgs); return 0;}

        double dt = GET_PARTICLE_FEEDBACK_TIMESTEP_IN_PHYSICAL(i);
        if(dt <= 0) {RP_TRACE("dt<=0", dt); return 0;}
        double dt_cgs = dt * UNIT_TIME_IN_CGS;

#ifdef GALSF_RESOLVEDISM_DUST
        double DGR = P[i].DGR_around / RESOLVEDISM_DGR_MW_ABS; /* kernel-avg dust around the star, MW units */
#else
        /* D_REF UNIFICATION (2026-07-28): was flat All.DGRnormalized (=MW-like)
         * regardless of Z -> at 0.1 Zsun the star-side f_abs was ~10x too dusty
         * vs the chemistry/tree convention. Mirror sgchem: dust-to-metal
         * efficiency x local Z / Zsun, capped at the certified 10x-solar domain. */
#ifdef SGCHEM
        double DGR = All.DGRnormalized;
#if defined(METALS)
        DGR = resolvedism_DGR_solar_from_Z(P[i].Metallicity[0]); /* the star's Z, the gas law */
#endif
#else
        double DGR = 1.0; /* no SGCHEM: dust-to-metal ratio fixed at solar */
#ifdef METALS
        DGR = P[i].Metallicity[0] / All.SolarAbundances[0];
#endif
#endif
#endif
        if(DGR > 10.0) {DGR = 10.0;} if(DGR < 0) {DGR = 0;}

        double rho_phys = P[i].DensityAroundParticle * All.cf_a3inv;
        double h_phys = P[i].KernelRadius * All.cf_atime;
        double NH = rho_phys * UNIT_DENSITY_IN_NHCGS * h_phys * UNIT_LENGTH_IN_CGS;

        /* RADP CORRECTNESS PASS (2026-07-08, Uli review): band-resolved direct term,
         * CONSISTENT WITH THE TREE-COLUMN LIMIT — the same band split and dust
         * cross-sections the tree attenuation uses (sigma_FUV/NUV/OPT =
         * 2.0/1.3/0.5e-21 cm^2/H x DGR), so the momentum coupling and the
         * radiation-field attenuation see identical per-band optical depths.
         * (Old form: f_abs(sigma_UV) x L_BOL — UV opacity on bolometric light
         * over-coupled the un-absorbed optical/NIR remainder of L_bol.) */
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
        double L_FUV = P[i].UV_luminosity; /* erg/s (tables store cgs band luminosities) */
        double L_NUV = 0, L_OPT = 0;
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
        L_NUV = resolvedism_L_NUV_below_6eV(i);
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
        L_OPT = P[i].OPT_luminosity;
#endif
#else
        double L_FUV = pow(10., stellar_log_L_FUV_total(logM, logZ, log_age)); /* no stored band lums without G0_VARIABLE */
#ifdef GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT
        double L_FUV_8_13p6 = pow(10., stellar_log_L_FUV_M1(logM, logZ, log_age));
        double L_NUV = DMAX(0., pow(10., stellar_log_L_NUV(logM, logZ, log_age)) - (L_FUV - L_FUV_8_13p6)); /* 3.4-6 eV: disjoint from L_FUV */
        double L_OPT = pow(10., stellar_log_L_OPT_NIR(logM, logZ, log_age));
#else
        double L_NUV = pow(10., stellar_log_L_NUV(logM, logZ, log_age)), L_OPT = pow(10., stellar_log_L_OPT_NIR(logM, logZ, log_age));
#endif
#endif
        double f_FUV = 1.0 - exp(-(2.0e-21 * DGR) * NH);
        double f_NUV = 1.0 - exp(-(1.3e-21 * DGR) * NH);
        double f_OPT = 1.0 - exp(-(0.5e-21 * DGR) * NH);
        double L_abs_cgs = f_FUV * L_FUV + f_NUV * L_NUV + f_OPT * L_OPT; /* absorbed lum, erg/s */
        if(L_abs_cgs <= 0 || Lbol_cgs <= 0) {RP_TRACE("L_abs", L_abs_cgs); return 0;}
        if(L_abs_cgs > Lbol_cgs) L_abs_cgs = Lbol_cgs; /* budget guard */

#ifdef GALSF_RESOLVEDISM_RADPRESSURE_TREERAD
        /* DIRECT (UV/NUV/OPT) single-scattering radp is computed PER GAS CELL from
         * the tree attenuated per-pixel fluxes in resolvedism_radpressure_treerad()
         * (LEBRON-style, deposited locally in the absorbing cell). Zero the star-side
         * direct term here so radp is not double-counted; ONLY the IR-trapping boost
         * below (local-Sigma approximation) is retained in the star-side path. */
        double dp_cgs = 0.0;
        RP_TRACE("FIRING.dp_cgs_treerad_direct_offloaded", dp_cgs);
#else
        double dp_cgs = L_abs_cgs * dt_cgs / C_LIGHT_CGS; /* direct: single-scattering on ABSORBED light */
        RP_TRACE("FIRING.dp_cgs", dp_cgs);
#endif
        double Sigma_cgs = rho_phys * UNIT_DENSITY_IN_CGS * h_phys * UNIT_LENGTH_IN_CGS;
        double kappa_IR = 5.0 * DGR;   /* cm^2/g; constant kappa_IR = stated model choice (no T_dust dependence) */
        double tau_IR = kappa_IR * Sigma_cgs;
        /* IR-trapped boost acts on the REPROCESSED (absorbed) luminosity only —
         * the old tau_IR * L_BOL form boosted light that was never absorbed. */
        if(tau_IR > 0) dp_cgs += tau_IR * L_abs_cgs * dt_cgs / C_LIGHT_CGS;

        return dp_cgs / (UNIT_MASS_IN_CGS * All.UnitVelocity_in_cm_per_s);
    }
}
#endif

void particle2in_resolvedismFB_momentum(struct INPUT_STRUCT_NAME *in, int i, int loop_iteration)
{
    int k; for(k=0;k<3;k++) {in->Pos[k]=P[i].Pos[k];}
    in->KernelRadius = P[i].KernelRadius;
    in->Mej = 0; in->MetalMass = 0; in->WindMomentum = 0;
#ifdef COSMIC_RAY_FLUID
    in->WindCREnergy = 0;
#endif
    /* Load measured AWS from prior weighting pass (or 0 if this IS the weighting pass). */
    int load_ = (loop_iteration >= 0 || loop_iteration <= -3); /* -3/-4: wind/AGB normalisation passes, -5: radp */
    in->FB_Area_weighted_sum_in = load_ ? (MyDouble)P[i].FB_Area_weighted_sum : 0;
    for(k=0;k<3;k++) {in->FB_VecSum_in[k] = load_ ? P[i].FB_VecSum[k] : 0;}
    in->FB_QnormSum_in = load_ ? P[i].FB_QnormSum : 0;
    for(k=0;k<3;k++) {in->StarVel[k] = P[i].Vel[k];}
#ifdef GALSF_RESOLVEDISM_FB_HEALPIX
    {int hp_; for(hp_=0;hp_<12;hp_++) {in->HpxCount[hp_] = P[i].FB_HpxCount[hp_];}}
#endif
    in->StarID = P[i].ID;
    in->StarMass = P[i].MstarSampleIMF[0];
    in->fb_channel = DMAX(STELLA_FB_EVENT(P[i]) - 1, 0);
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
    for(k=0;k<N_METAL_ORIGIN_SLOTS;k++) {in->StarOrigin[k] = P[i].BirthMetalMassFrom[k];} in->StarBirthZ = P[i].BirthMetallicity;
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    for(k=0; k<NUM_RESOLVEDISM_ELEMENTS; k++) in->ElemYields[k] = 0;
#endif
#ifdef STELLA_FIRE_YIELD_SLOTS
    for(k=0; k<STELLA_FIRE_YIELD_SLOTS; k++) in->FireYields[k] = 0;
#endif
#ifdef GALSF_RESOLVEDISM_DUST
    for(k=0; k<NUM_RESOLVEDISM_DUST; k++) in->DustYields[k] = 0;
#endif
    if(P[i].Mass <= 0) return;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    if(P[i].DensityAroundParticle <= 0) return;
#endif

    double Mstar, logM, logZ;
    if(!get_star_info(i, &Mstar, &logM, &logZ)) return;

#ifdef GALSF_RESOLVEDISM_RADPRESSURE
    /* ---- Radiation pressure (loop_iteration == 1; -2 and -5 are its weighting and Σ|q| passes and need the budget too) ---- */
    if(loop_iteration == 1 || loop_iteration == -2 || loop_iteration == -5) {
        in->WindMomentum = resolvedism_radp_starside_dp_code(i);
        return;
    }
#endif

    /* ---- Pass 0: AGB and wind injection ---- */
    if(STELLA_FB_EVENT(P[i]) != 2 && STELLA_FB_EVENT(P[i]) != 3) return;

    /* ---- Wind injection (STELLA_FB_EVENT == 3) ---- */
    /* Per-element ejecta from telescoping cumulative table:
     *   delta_k = elem_ej_wind_cumulative(now, k) - elem_ej_wind_cumulative(prev, k)
     * sums exactly to the table's total wind ejecta over the star's life.
     * Momentum still uses WindMomentumAccum (v_wind × dM integrated externally). */
#ifdef GALSF_RESOLVEDISM_WINDS
    if(STELLA_FB_EVENT(P[i]) == 3) {
        /* Mass-conservation principle: gas-injected = star-removed = P[i].WindMassAccum,
         * which was set in the accumulator (fb.cc) to (cum_table - cum_injected_so_far).
         * The star loses what the walk deposits (M_coupled in out2particle), which sums
         * to WindMassAccum with the weighting pass's sum wk = 1. Per-element composition comes from table delta,
         * rescaled so Σ ElemYields == WindMassAccum exactly. */
        double dM_wind_solar = P[i].WindMassAccum;
        double dp_cgs = P[i].WindMomentumAccum * SOLAR_MASS_CGS * 1.0e5;
        in->WindMomentum = dp_cgs / (UNIT_MASS_IN_CGS * All.UnitVelocity_in_cm_per_s);

        double star_age_yr = resolvedism_star_age_yr(i);
        double table_age = get_star_table_age(star_age_yr, logM, logZ);
        double log_age_now  = log10(DMAX(table_age, 100.0));
        double log_age_prev = P[i].last_wind_log_age;

        /* Per-element delta from table (cum_now - cum_prev) gives composition; rescale to dM_wind_solar. */
        double delta_sum = 0;
        double delta_solar[STBL_NELEM];
        for(int k = 0; k < STBL_NELEM; k++) {
            double cum_now  = stellar_elem_ej_wind_cumulative(logM, logZ, log_age_now,  k);
            double cum_prev = (log_age_prev > 0) ? stellar_elem_ej_wind_cumulative(logM, logZ, log_age_prev, k) : 0; /* 0 = no deposit yet: the table is not zero at its first age (and is held below it), so the first deposit carries everything up to now */
            delta_solar[k] = cum_now - cum_prev;
            delta_sum += delta_solar[k];
        }
        /* The table difference gives the composition only where the table sees the mass that is deposited. dM is cum_table - (birth mass -
         * current mass), so it also holds any excess of the star's mass over its birth mass. On a star's first deposits both cumulative
         * values are ~0 and the differences are round-off of either sign (measured in WLM: +-6.6e-24 Msun in C and O, sum 6.5e-27, dM
         * 7.5e-5 Msun); rescaled to dM they became +-0.077 Msun of single elements, which conserves every total and drives cells negative.
         * (1) sum of the differences <= 1e-6 dM: not resolved, the surface composition is used (as for a flat interval).
         * (2) resolved, but single elements negative (interpolation round-off of an element that barely changes): those are set to 0
         *     and the rest keeps the table composition. More than 1e-10 of the sum clipped would mean the lookup is not monotone. */
        if(dM_wind_solar > 0) {
            static long n_unresolved = 0, n_clipped = 0;
            if(!(delta_sum > 1.0e-6 * dM_wind_solar)) {
                double table_sum = delta_sum; delta_sum = 0;
                for(int k = 0; k < STBL_NELEM; k++) {delta_solar[k] = DMAX(stellar_surface_abundance(logM, logZ, log_age_now, k), 0.0); delta_sum += delta_solar[k];}
                n_unresolved++;
                if(n_unresolved <= 20 || n_unresolved % 1000 == 0) {printf("RESOLVEDISM WIND COMPOSITION: unresolved table interval no. %ld on task %d: star %llu M_init=%.3f log_age %.5f -> %.5f dM=%.4e Msun table sum=%.4e, surface composition used\n",
                    n_unresolved, ThisTask, (unsigned long long)P[i].ID, pow(10., logM), log_age_prev, log_age_now, dM_wind_solar, table_sum);}
            } else {
                double clipped = 0; for(int k = 0; k < STBL_NELEM; k++) {if(delta_solar[k] < 0) {clipped -= delta_solar[k]; delta_solar[k] = 0;}}
                if(clipped > 0) {
                    delta_sum += clipped; n_clipped++;
                    if(clipped > 1.0e-10 * delta_sum || n_clipped <= 5 || n_clipped % 1000 == 0) {printf("RESOLVEDISM WIND COMPOSITION: %snegative table differences set to 0, no. %ld on task %d: star %llu log_age %.5f -> %.5f clipped=%.4e of sum=%.4e Msun\n",
                        (clipped > 1.0e-10 * delta_sum) ? "WARNING lookup not monotone, " : "", n_clipped, ThisTask, (unsigned long long)P[i].ID, log_age_prev, log_age_now, clipped, delta_sum);}
                }
            }
        }
        double scale = (delta_sum > 0 && dM_wind_solar > 0) ? dM_wind_solar / delta_sum : 0;
#ifdef GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION
        double m_wind[STBL_NELEM];
        for(int k = 0; k < STBL_NELEM; k++) {m_wind[k] = delta_solar[k] * scale;}
        resolvedism_ejecta_birth_composition(i, logZ, m_wind); /* sum kept; the clip is booked once per event in resolvedism_fb.cc */
#endif

        double metal_mass_solar = 0, sum_m_k = 0;
#ifdef STELLA_FIRE_YIELD_SLOTS
        double y_fire[STBL_NELEM];
#endif
        for(int k = 0; k < STBL_NELEM; k++) {
#ifdef GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION
            double m_k = m_wind[k];
#else
            double m_k = delta_solar[k] * scale;
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
            in->ElemYields[k] = m_k / UNIT_MASS_IN_SOLAR;
#endif
#ifdef STELLA_FIRE_YIELD_SLOTS
            y_fire[k] = m_k / UNIT_MASS_IN_SOLAR;
#endif
            sum_m_k += m_k;
            if(k >= ELEM_C) metal_mass_solar += m_k;
        }
        STELLA_CHECK("wind_composition", dM_wind_solar <= 0 || fabs(sum_m_k / dM_wind_solar - 1) < 1e-9,
                     "star=%llu dM=%.6e sum_elem=%.6e delta_sum=%.3e", (unsigned long long)P[i].ID, dM_wind_solar, sum_m_k, delta_sum);
        STELLA_CHECK_RAN("wind_composition", dM_wind_solar > 0);

#ifdef GALSF_RESOLVEDISM_DUST
        /* DUST FIX #1 (2026-07-05): condense dust in the WIND channel (was zero).
         * C/O-driven condensation (flag 3 == AGB logic) applied to the wind-ejecta
         * composition, gated on wind speed: only slow cool winds condense
         * (v_w < 100 km/s: AGB superwind / RSG).  This resurrects the dominant
         * AGB dust channel in WINDS-on builds, where the superwind AND the at-death
         * envelope force-dump leave via flag 3.  Fast hot winds (MS, WR) do not
         * condense here — WC carbon dust is a documented omission pending lit pass. */
        {
            double v_w_eff = (P[i].WindMassAccum > 0) ? (P[i].WindMomentumAccum / P[i].WindMassAccum) : 1.0e10; /* km/s */
            if(v_w_eff < 100.0) {
                double metal_yields_solar[STBL_NELEM], dust_yields_solar[NUM_RESOLVEDISM_DUST];
                int kk; for(kk = 0; kk < STBL_NELEM; kk++) metal_yields_solar[kk] = in->ElemYields[kk] * UNIT_MASS_IN_SOLAR;
                resolvedism_dust_condensation(3, metal_yields_solar, dust_yields_solar);
                for(kk = 0; kk < NUM_RESOLVEDISM_DUST; kk++) in->DustYields[kk] = dust_yields_solar[kk] / UNIT_MASS_IN_SOLAR;
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                { double dsum=0; for(kk=0;kk<NUM_RESOLVEDISM_DUST;kk++) dsum+=dust_yields_solar[kk];
                  double nC=metal_yields_solar[ELEM_C]/12.0, nO=metal_yields_solar[ELEM_O]/16.0;
                  printf("FBDBG_WINDDUST star=%llu vW=%.2fkm/s dM=%.4e C=%.4e O=%.4e nC/nO=%.3f branch=%s dust:C=%.4e sil=%.4e tot=%.4e\n",
                    (unsigned long long)P[i].ID, v_w_eff, P[i].WindMassAccum,
                    metal_yields_solar[ELEM_C], metal_yields_solar[ELEM_O], (nO>0?nC/nO:99.),
                    (nC>nO?"C-rich":"O-rich"), dust_yields_solar[0], dust_yields_solar[1]+dust_yields_solar[2]+dust_yields_solar[3]+dust_yields_solar[4], dsum); fflush(stdout); }
#endif
            }
        }
#endif
        in->Mej = dM_wind_solar / UNIT_MASS_IN_SOLAR;
        in->MetalMass = metal_mass_solar / UNIT_MASS_IN_SOLAR;
#ifdef COSMIC_RAY_FLUID
        if(in->Mej > 0 && in->WindMomentum > in->Mej * 1000. / UNIT_VEL_IN_KMS) { /* fast wind: f_CR of the ejecta KE into CRs, ejecta speed x sqrt(1-f_CR), as FIRE-3 */
            double v_w = in->WindMomentum / in->Mej;
            in->WindCREnergy = All.CosmicRay_SNeFraction * 0.5 * in->Mej * v_w * v_w;
            in->WindMomentum *= sqrt(1. - All.CosmicRay_SNeFraction);
        }
#endif
#ifdef STELLA_FIRE_YIELD_SLOTS
        in->MetalMass = stella_pack_fire_yields(y_fire, in->FireYields, P[i].ID); /* Z deposit = sum of the packed table metals */
#ifdef STELLA_SELFCHECK
        if(loop_iteration == 0) {stella_fire_yields_log("wind", P[i].ID, y_fire, in->FireYields);}
#endif
#endif
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
        {
            double sum_y_code = 0;
            for(int kk = 0; kk < NUM_RESOLVEDISM_ELEMENTS; kk++) sum_y_code += in->ElemYields[kk];
            double sum_delta = 0;
            for(int kk = 0; kk < STBL_NELEM; kk++) sum_delta += delta_solar[kk];
            printf("FBDBG_WIND_DONOR star=%llu(%.1fMsun) dM_wind=%.6e delta_sum=%.6e scale=%.6e in.Mej=%.6e Msun SumY=%.6e Msun Y[H]=%.6e Y[He]=%.6e Y[C]=%.6e Y[O]=%.6e Y[Fe]=%.6e log_age_prev=%.4f log_age_now=%.4f\n",
                (unsigned long long)P[i].ID, P[i].MstarSampleIMF[0],
                dM_wind_solar, delta_sum, scale,
                in->Mej*UNIT_MASS_IN_SOLAR, sum_y_code*UNIT_MASS_IN_SOLAR,
                in->ElemYields[0]*UNIT_MASS_IN_SOLAR, in->ElemYields[1]*UNIT_MASS_IN_SOLAR,
                in->ElemYields[2]*UNIT_MASS_IN_SOLAR, in->ElemYields[4]*UNIT_MASS_IN_SOLAR,
                in->ElemYields[10]*UNIT_MASS_IN_SOLAR,
                log_age_prev, log_age_now);
            fflush(stdout);
        }
#endif
        return;
    }
#endif

    /* ---- AGB death (STELLA_FB_EVENT == 2) ---- */
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
    int rem_type = stellar_remnant_type(logM, logZ);

    /* same export-repack freeze as the SN thermal path (2026-07-05) */
    double M_particle_solar = (P[i].M_at_SN_trigger > 0) ? (double)P[i].M_at_SN_trigger
                                                         : P[i].Mass * UNIT_MASS_IN_SOLAR;
    double m_k_ej[STBL_NELEM]; /* AGB element ejecta of this star (stellar_death_ejecta) */
    double rem_mass = stellar_death_ejecta(logM, logZ, M_particle_solar, m_k_ej);
    double Mej_solar = 0; for(k = 0; k < STBL_NELEM; k++) {Mej_solar += m_k_ej[k];} /* = M_particle - rem */
#ifdef GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION
    resolvedism_ejecta_birth_composition(i, logZ, m_k_ej); /* sum kept; the clip is booked once per event in resolvedism_fb.cc */
#endif
    in->Mej = Mej_solar / UNIT_MASS_IN_SOLAR;

    /* AGB momentum: planetary nebula ejection at 30 km/s */
    if(rem_type == REM_WD && Mej_solar > 0) {
        in->WindMomentum = Mej_solar * 30.0 * SOLAR_MASS_CGS * 1.0e5 / (UNIT_MASS_IN_CGS * All.UnitVelocity_in_cm_per_s);
    }

    double metal_mass_solar = 0;
#ifdef STELLA_FIRE_YIELD_SLOTS
    double y_fire[STBL_NELEM];
#endif
    for(k = 0; k < STBL_NELEM; k++) {
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
        in->ElemYields[k] = m_k_ej[k] / UNIT_MASS_IN_SOLAR;
#endif
#ifdef STELLA_FIRE_YIELD_SLOTS
        y_fire[k] = m_k_ej[k] / UNIT_MASS_IN_SOLAR;
#endif
        if(k >= ELEM_C) metal_mass_solar += m_k_ej[k];
    }
    in->MetalMass = metal_mass_solar / UNIT_MASS_IN_SOLAR;
#ifdef STELLA_FIRE_YIELD_SLOTS
    in->MetalMass = stella_pack_fire_yields(y_fire, in->FireYields, P[i].ID); /* Z deposit = sum of the packed table metals */
#ifdef STELLA_SELFCHECK
    if(loop_iteration == 0) {stella_fire_yields_log("AGB", P[i].ID, y_fire, in->FireYields);}
#endif
#endif

#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
    {
        double sum_y_code = 0;
        for(int kk = 0; kk < NUM_RESOLVEDISM_ELEMENTS; kk++) sum_y_code += in->ElemYields[kk];
        printf("FBDBG_AGB_DONOR star=%llu(%.1fMsun) rem_type=%d M_pre=%.6e rem=%.6e Mej_solar=%.6e in.Mej=%.6e Msun SumY=%.6e Msun Y[H]=%.6e Y[He]=%.6e Y[C]=%.6e Y[O]=%.6e Y[Fe]=%.6e\n",
            (unsigned long long)P[i].ID, P[i].MstarSampleIMF[0],
            rem_type, M_particle_solar, rem_mass, Mej_solar,
            in->Mej*UNIT_MASS_IN_SOLAR, sum_y_code*UNIT_MASS_IN_SOLAR,
            in->ElemYields[0]*UNIT_MASS_IN_SOLAR, in->ElemYields[1]*UNIT_MASS_IN_SOLAR,
            in->ElemYields[2]*UNIT_MASS_IN_SOLAR, in->ElemYields[4]*UNIT_MASS_IN_SOLAR,
            in->ElemYields[10]*UNIT_MASS_IN_SOLAR);
        fflush(stdout);
    }
#endif

#ifdef GALSF_RESOLVEDISM_DUST
    {
        double metal_yields_solar[STBL_NELEM], dust_yields_solar[NUM_RESOLVEDISM_DUST];
        for(k = 0; k < STBL_NELEM; k++) metal_yields_solar[k] = in->ElemYields[k] * UNIT_MASS_IN_SOLAR;
        resolvedism_dust_condensation(2, metal_yields_solar, dust_yields_solar);
        for(k = 0; k < NUM_RESOLVEDISM_DUST; k++) in->DustYields[k] = dust_yields_solar[k] / UNIT_MASS_IN_SOLAR;
    }
#endif
#endif /* GALSF_RESOLVEDISM_STELLAR_TABLES */
}

struct OUTPUT_STRUCT_NAME
{
    /* Injection-pass accumulators: momentum delivered to neighbors (for star recoil)
     * and total mass deposited (for star mass reduction). */
    MyFloat MomentumInjected[3];
    MyFloat M_coupled;
    MyDouble P_dep, Z_dep; /* delivered sum |dp_j| and metal mass */
    /* Weighting-pass accumulator: Σ_j (Mass_j × kernel.wk) over neighbors walked. */
    MyDouble FB_Area_weighted_sum_accum;
    MyDouble FB_VecSum_accum[3];
    MyDouble FB_Qnorm_accum;
#ifdef GALSF_RESOLVEDISM_FB_HEALPIX
    MyFloat HpxCount[12];
#endif
}
*DATARESULT_NAME, *DATAOUT_NAME;

void out2particle_resolvedismFB_momentum(struct OUTPUT_STRUCT_NAME *out, int i, int mode, int loop_iteration)
{
    if(loop_iteration == -3) {int k_; for(k_=0;k_<3;k_++) {ASSIGN_ADD(P[i].FB_VecSum[k_], out->FB_VecSum_accum[k_], mode);} return;}
    if(loop_iteration == -4 || loop_iteration == -5) {ASSIGN_ADD(P[i].FB_QnormSum, out->FB_Qnorm_accum, mode); return;}
    if(loop_iteration < 0) {
        /* Weighting pass: accumulate measured kernel sum onto the star. */
        P[i].FB_Area_weighted_sum += out->FB_Area_weighted_sum_accum;
        {int k_; for(k_=0;k_<3;k_++) {ASSIGN_ADD(P[i].FB_VecSum[k_], out->FB_VecSum_accum[k_], mode);}}
#ifdef GALSF_RESOLVEDISM_FB_HEALPIX
        {int hp_; for(hp_=0;hp_<12;hp_++) {P[i].FB_HpxCount[hp_] += out->HpxCount[hp_];}}
#endif
        return;
    }
    /* Injection pass: recoil + mass subtraction.  With Σwk=1 from the weighting pre-pass,
     * the TOTAL across all out2particle calls equals the intended Mej / p_ejecta exactly. */
    if(P[i].Mass > 0) {
        int k;
        for(k = 0; k < 3; k++) {
            P[i].FB_RecoilAccum[k] += out->MomentumInjected[k]; /* applied once after the walk by resolvedism_fb_apply_recoil */
        }
#ifdef METALS
        double m_before = P[i].Mass;
#endif
        P[i].FB_DepositedP += out->P_dep;
        P[i].FB_DepositedZ += out->Z_dep;
        P[i].Mass -= out->M_coupled;
        if((P[i].Mass < 0) || (isnan(P[i].Mass))) P[i].Mass = 0;
#ifdef METALS
        #pragma omp critical (metal_ledger_sum)
        CumulMetalEjectedFromStars += (long double)(m_before - P[i].Mass) * P[i].Metallicity[0]; /* metal ledger: star metal mass removed */
#endif
#if defined(METALS) && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
        for(int m_ = 0; m_ < NUM_METAL_SPECIES; m_++) { /* element ledger: removed at the star's own composition */
            #pragma omp atomic
            CumulElemFromStars[m_] += (m_before - P[i].Mass) * P[i].Metallicity[m_];
        }
#endif
    }
}

#ifdef GALSF_RESOLVEDISM_RADPRESSURE
/* mass gate of the radiation pressure walk; density_isactive refreshes the kernel of these stars */
int resolvedism_radp_source_star(int i)
{
    if(!STELLA_OWNS_STAR(P[i]) || P[i].Mass <= 0) return 0;
    double Mstar = 0;
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
    if(P[i].sampled) Mstar = P[i].MstarSampleIMF[0];
#endif
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
    Mstar = P[i].Mstar;
#endif
    return (Mstar >= 2.0);
}
#endif

#ifdef GALSF_RESOLVEDISM_WINDS_CONTINUOUS
extern int FB_WindBatchOnly;
#endif
int resolvedismFB_momentum_active_check(int i, int loop_iteration);
int resolvedismFB_momentum_active_check(int i, int loop_iteration)
{
#ifdef GALSF_RESOLVEDISM_WINDS_CONTINUOUS
    if(FB_WindBatchOnly && STELLA_FB_EVENT(P[i]) != 3) {return 0;}   /* batch pass: winds only */
#endif
    if(!STELLA_OWNS_STAR(P[i])) return 0;
    if(P[i].KernelRadius <= 0) return 0;
    if(P[i].NumNgb <= 0) return 0;

    /* Pair (-1, 0) for wind/AGB; pair (-2, 1) for radpressure (-5 its Σ|q| pass).  STARFORGE pattern:
     * the weighting pre-pass uses the same active_check criterion as its injection. */
    if(loop_iteration == 0 || loop_iteration == -1 || loop_iteration == -3 || loop_iteration == -4) {
        /* per-event serialization (see resolvedism_fb_serialized_pass in resolvedism_fb.cc):
         * when the token is set, only that single event is active. Radpressure pair
         * (-2,1) below is deliberately NOT gated — it stays batched (momentum-only,
         * many low-rate sources; runs with the token released). */
        if(!resolvedism_fb_token_admits(i)) return 0;
        /* AGB (2) and wind (3) */
        if(STELLA_FB_EVENT(P[i]) == 2 || STELLA_FB_EVENT(P[i]) == 3) return 1;
    }
#ifdef GALSF_RESOLVEDISM_RADPRESSURE
    if(loop_iteration == 1 || loop_iteration == -2 || loop_iteration == -5) {return resolvedism_radp_source_star(i);}
#endif
    return 0;
}


int resolvedismFB_momentum_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)
{
    int startnode, numngb_inbox, listindex = 0, j, k, n;
    double u, r2, h2;
    struct kernel_resolvedismFB_momentum kernel;
    struct INPUT_STRUCT_NAME local;
    struct OUTPUT_STRUCT_NAME out;
    memset(&out, 0, sizeof(struct OUTPUT_STRUCT_NAME));

    if(mode == 0) {particle2in_resolvedismFB_momentum(&local, target, loop_iteration);} else {local = DATAGET_NAME[target];}
    if(local.Mej <= 0 && local.WindMomentum <= 0) return 0;
    if(local.KernelRadius <= 0) return 0;
    /* Injection pass needs the AWS measured by the weighting pre-pass. */
    if((loop_iteration >= 0 || loop_iteration <= -3) && local.FB_Area_weighted_sum_in <= 0) return 0;
    h2 = local.KernelRadius * local.KernelRadius;
    kernel_hinv(local.KernelRadius, &kernel.hinv, &kernel.hinv3, &kernel.hinv4);

    if(mode == 0) {startnode = All.MaxPart;}
    else {startnode = DATAGET_NAME[target].NodeList[0]; startnode = Nodes[startnode].u.d.nextnode;}

    while(startnode >= 0)
    {
        while(startnode >= 0)
        {
            numngb_inbox = ngb_treefind_pairs_threads(local.Pos, local.KernelRadius, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);
            if(numngb_inbox < 0) {return -2;}
            for(n = 0; n < numngb_inbox; n++)
            {
                j = ngblist[n];
                if(P[j].Type != 0) {continue;}
                double Mass_j;
                #pragma omp atomic read
                Mass_j = P[j].Mass;
                if(Mass_j <= 0) {continue;}

                for(k=0;k<3;k++) {kernel.dp[k] = local.Pos[k] - P[j].Pos[k];}
                NEAREST_XYZ(kernel.dp[0],kernel.dp[1],kernel.dp[2],1);
                r2=0; for(k=0;k<3;k++) {r2 += kernel.dp[k]*kernel.dp[k];}
                if(r2 <= 0 || r2 >= h2) {continue;}
                kernel.r = sqrt(r2);
                if(kernel.r <= 0) {continue;}
                u = kernel.r * kernel.hinv;
                if(u<1) {kernel_main(u, kernel.hinv3, kernel.hinv4, &kernel.wk, &kernel.dwk, 0);} else {kernel.wk=kernel.dwk=0;}
                if((kernel.wk <= 0)||(isnan(kernel.wk))) {continue;}

                /* wind/AGB passes weight with the cell mass frozen at the weighting pass (batch-consistent) */
                double Mass_w = (loop_iteration == 0 || loop_iteration == -1 || loop_iteration == -3 || loop_iteration == -4) ? (double)CellP[j].FB_WeightMass : Mass_j;
                double rhat[3]; for(k=0;k<3;k++) {rhat[k] = -kernel.dp[k] / kernel.r;}

                /* STARFORGE two-pass pattern: weighting pre-pass (loop_iteration -1/-2) just
                 * measures Σ_j (Mass_j × kernel.wk); injection pass uses that measured sum
                 * as the bit-exact normalizer → Σ wk_j = 1 by construction. */
                if(loop_iteration == -1 || loop_iteration == -2) {
                    out.FB_Area_weighted_sum_accum += Mass_w * kernel.wk;
                    for(k=0;k<3;k++) {out.FB_VecSum_accum[k] += Mass_w * kernel.wk * rhat[k];}
#ifdef GALSF_RESOLVEDISM_FB_HEALPIX
                {double v_hp[3]; long ip_hp; v_hp[0]=-kernel.dp[0]; v_hp[1]=-kernel.dp[1]; v_hp[2]=-kernel.dp[2];
                 vec2pix_ring(1, v_hp, &ip_hp); out.HpxCount[(int)ip_hp] += 1;}
#endif
                    continue;
                }
                /* STARFORGE-style normalizer with MIN_REAL_NUMBER+fabs() guard. */
                double wk = (Mass_w * kernel.wk) / (MIN_REAL_NUMBER + fabs(local.FB_Area_weighted_sum_in));
#ifdef GALSF_RESOLVEDISM_FB_HEALPIX
                /* solid-angle-uniform weight: 1/(N_occupied_pixels * N_gas_in_this_pixel) */
                {double v_hp[3]; long ip_hp; int hp_, nocc_=0;
                 v_hp[0]=-kernel.dp[0]; v_hp[1]=-kernel.dp[1]; v_hp[2]=-kernel.dp[2];
                 vec2pix_ring(1, v_hp, &ip_hp);
                 for(hp_=0;hp_<12;hp_++) {if(local.HpxCount[hp_] > 0) {nocc_++;}}
                 if(nocc_ > 0 && local.HpxCount[(int)ip_hp] > 0) {wk = 1.0/((double)nocc_ * (double)local.HpxCount[(int)ip_hp]);}
                 else {wk = 0;}}
#endif
                if(loop_iteration == -3) {for(k=0;k<3;k++) {out.FB_VecSum_accum[k] += wk * rhat[k];} continue;} /* HEALPIX mean direction */

                /* kick direction: r̂_j minus the weighted mean direction m, so Σ_j wk_j dir_j = 0 */
                double mdir[3], dir_[3];
#ifdef GALSF_RESOLVEDISM_FB_HEALPIX
                for(k=0;k<3;k++) {mdir[k] = (loop_iteration == 1 || loop_iteration == -5) ? 0 : local.FB_VecSum_in[k];}
#else
                for(k=0;k<3;k++) {mdir[k] = local.FB_VecSum_in[k] / (MIN_REAL_NUMBER + fabs(local.FB_Area_weighted_sum_in));}
#endif
                for(k=0;k<3;k++) {dir_[k] = rhat[k] - mdir[k];}
                double qn = wk * sqrt(dir_[0]*dir_[0] + dir_[1]*dir_[1] + dir_[2]*dir_[2]);
                if(loop_iteration == -4 || loop_iteration == -5) {out.FB_Qnorm_accum += qn; continue;}
                if(loop_iteration == 0 || loop_iteration == 1) {
                    /* vector weights q_j = wk_j (r̂_j - m), normalised by Σ|q|: share |q_j|/Σ|q| along q̂_j,
                     * so Σ dp = 0, Σ|dp| = p_ej and Σ ½ dM v_w² = ½ M_ej v_w² exactly */
                    if(local.FB_QnormSum_in > FB_QNORM_MIN) {
                        if(qn > 0) {for(k=0;k<3;k++) {dir_[k] *= wk / qn;}}
                        wk = qn / local.FB_QnormSum_in;
                    } else {for(k=0;k<3;k++) {dir_[k] = rhat[k];}} /* all gas along one ray: radial, star recoils */
                    if(wk <= 0) {continue;}
                }

                /* concurrent wind events can share a receiver: the whole mix (incl. the H closure and kick) is one step */
                #pragma omp critical (fb_mom_receiver)
                {
                #pragma omp atomic read
                Mass_j = P[j].Mass;
                /* ---- Mass + metals injection (wind and AGB ejecta) ---- */
                if(local.Mej > 0) {
                    double dM = wk * local.Mej;
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
                    /* SINGLE SOURCE OF TRUTH for total-Z: the summed METAL part of the
                     * SAME ElemYields[] the per-element blend consumes below.  Using the
                     * donor's independently-packed MetalMass scalar here let any
                     * MetalMass-vs-ΣElemYields mismatch (~0.6% in the wind channel) leak
                     * into ΣEA≠1 through the X_H=1−Z−He force (pisn200, 2026-07-04). */
                    double yield_metals = 0; for(k = 2; k < NUM_RESOLVEDISM_ELEMENTS; k++) {yield_metals += local.ElemYields[k];}
#else
                    double yield_metals = local.MetalMass;
#endif
#if defined(STELLA_FIRE_YIELD_SLOTS) && defined(STELLA_SELFCHECK)
                    double X_fire_old[STELLA_FIRE_YIELD_SLOTS]; for(k = 0; k < STELLA_FIRE_YIELD_SLOTS; k++) {X_fire_old[k] = P[j].Metallicity[k];}
#endif
#ifdef METALS
                    {
                        double Z_old, M_old = Mass_j;
                        #pragma omp atomic read
                        Z_old = P[j].Metallicity[0];   /* total Z in FIRE-pattern layout */
                        double dMZ = wk * yield_metals;
                        double dZ = (dMZ - Z_old * dM) / (M_old + dM);
                        #pragma omp atomic
                        P[j].Metallicity[0] += dZ;
                        #pragma omp critical (metal_ledger_sum)
                        CumulMetalYieldToGas += dMZ; /* metal ledger: yield metals into gas */
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
                        #pragma omp atomic
                        CumulElemToGas[0] += dMZ;
#endif
                    }
                    {
                        int ch = local.fb_channel;
                        double Mnew_j = Mass_j + dM;
                        for(int c = 0; c < 4; c++) {
                            double F_old;
                            #pragma omp atomic read
                            F_old = CellP[j].MetalMassFrom[c];
                            double dMZ_c = (c == ch) ? wk * yield_metals : 0;
                            double dF = (dMZ_c - F_old * dM) / Mnew_j;
                            #pragma omp atomic
                            CellP[j].MetalMassFrom[c] += dF;
                            #pragma omp atomic
                            CumulOriginToGas[c] += dMZ_c; /* origin ledger */
                        }
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
                        stella_origin_deposit_slots(j, Mass_j, dM, 0, local.Mej, yield_metals, ch, local.StarOrigin, local.StarBirthZ);
#endif
                    }
#endif
#ifdef STELLA_FIRE_YIELD_SLOTS
                    stella_blend_fire_slots(j, Mass_j, dM, wk, local.FireYields, 0, local.Mej); /* FIRE layout: no H slot, no closure */
#ifdef STELLA_SELFCHECK
                    stella_fire_receiver_check(j, Mass_j, dM, wk, local.FireYields, X_fire_old, local.StarID, 0, local.Mej);
#endif
#endif
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
                    /* 28-slot layout: write yield Y[k] into Met[MET_OF(k)] via
                     * mass-fraction blend (k=0..26 includes H).  Met[0] (total Z)
                     * is updated separately above.  Σ Met[1..27] stays 1 since
                     * Σ Y[k] = Mej. */
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                    double dbg_sumX_pre = 0;
                    double dbg_sumdMX = 0;
                    for(int kk = 1; kk < NUM_METAL_SPECIES; kk++) dbg_sumX_pre += P[j].Metallicity[kk];
                    for(int kk = 0; kk < NUM_RESOLVEDISM_ELEMENTS; kk++) dbg_sumdMX += wk * local.ElemYields[kk];
#endif
                    for(k = 0; k < NUM_RESOLVEDISM_ELEMENTS; k++) {
                        int m = MET_OF(k);
                        double X_old;
                        #pragma omp atomic read
                        X_old = P[j].Metallicity[m];
                        double dMX = wk * local.ElemYields[k];
                        double dX = (dMX - X_old * dM) / (Mass_j + dM);
                        #pragma omp atomic
                        P[j].Metallicity[m] += dX;
                        #pragma omp atomic
                        CumulElemToGas[m] += dMX; /* element ledger: what the deposit books */
                    }
                    /* Force ΣMet = 1 by construction (see fb_thermal for rationale). */
                    {
                        double Z_now, Y_now;
                        #pragma omp atomic read
                        Z_now = P[j].Metallicity[0];
                        #pragma omp atomic read
                        Y_now = P[j].Metallicity[MET_OF(ELEM_He)];
                        double X_H_new = 1.0 - Z_now - Y_now, X_H_blend, M_book = Mass_j + dM;
                        #pragma omp atomic read
                        X_H_blend = P[j].Metallicity[MET_OF(ELEM_H)];
                        if(X_H_new >= 0) {
                            #pragma omp atomic write
                            P[j].Metallicity[MET_OF(ELEM_H)] = (MyFloat)X_H_new;
                            #pragma omp atomic
                            CumulElemToGas[MET_OF(ELEM_H)] += (X_H_new - X_H_blend) * M_book; /* the closure's change of H, booked (STL-393) */
                        } else {
                            /* metal-dominated pathological case (massive ejecta >> cell
                             * mass): the old X_H=0 clamp left ΣX = He+Σmetals > 1 (the
                             * April ΣEA=1.83 clip bug).  Renormalize all non-H slots AND
                             * total Z so ΣX = 1 with X_H = 0: element ratios and the
                             * slot0 == Σmetals invariant are both preserved. */
                            int mH = MET_OF(ELEM_H), mm;
                            double snorm = 0;
                            for(mm = 1; mm < NUM_METAL_SPECIES; mm++) {
                                if(mm == mH) continue;
                                double xv;
                                #pragma omp atomic read
                                xv = P[j].Metallicity[mm];
                                snorm += xv;
                            }
                            if(snorm > 0) {
                                double inv = 1.0 / snorm;
                                for(mm = 1; mm < NUM_METAL_SPECIES; mm++) {
                                    if(mm == mH) continue;
                                    double xb;
                                    #pragma omp atomic read
                                    xb = P[j].Metallicity[mm];
                                    #pragma omp atomic
                                    P[j].Metallicity[mm] *= inv;
                                    #pragma omp atomic
                                    CumulElemToGas[mm] += xb * (inv - 1) * M_book; /* the renormalisation, booked (STL-393) */
                                }
                                #pragma omp atomic
                                P[j].Metallicity[0] *= inv;
                                #pragma omp atomic
                                CumulElemToGas[0] += Z_now * (inv - 1) * M_book;
                                #pragma omp critical (metal_ledger_sum)
                                CumulMetalYieldToGas += Z_now * (inv - 1) * M_book;
                                #pragma omp atomic write
                                P[j].Metallicity[mH] = 0;
                                #pragma omp atomic
                                CumulElemToGas[mH] -= X_H_blend * M_book;
                            }
                        }
                    }
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                    {
                        double dbg_sumX_post = 0;
                        for(int kk = 1; kk < NUM_METAL_SPECIES; kk++) dbg_sumX_post += P[j].Metallicity[kk];
                        printf("FBDBG_MOM_RECV star=%llu(ch=%d) cell=%llu wk=%.6e Mass_pre=%.6e dM=%.6e SumdMX=%.6e ratio_SumdMX_dM=%.6e SumX_pre=%.9e SumX_post=%.9e\n",
                            (unsigned long long)local.StarID, local.fb_channel,
                            (unsigned long long)P[j].ID, wk, Mass_j, dM, dbg_sumdMX,
                            (dM>0?dbg_sumdMX/dM:0.0), dbg_sumX_pre, dbg_sumX_post);
                        fflush(stdout);
                    }
#endif
#endif
                    #pragma omp atomic
                    P[j].Mass += dM;
                    #pragma omp atomic
                    CellP[j].Mass += dM;
                    /* ENERGY BUGFIX (2026-07-18, ledger-pinpointed): the deposited wind/AGB
                     * parcel is thermally cold — its energy budget is booked ENTIRELY by the
                     * kick + inelastic residual below. Adding dM at the receiver's CURRENT
                     * specific energy silently manufactured dM*u_j of heat per event; with
                     * receivers being the wind's own self-heated cavity (u -> ~0.5 v_w^2)
                     * this compounded to +26-34% of L_w*t at 0.1 Msun cells (adiabatic
                     * ledger: 100% of the creation localized to this deposit bracket).
                     * Dilute u so total thermal energy is conserved by the mass transfer. */
                    {
                        double dil = Mass_j / (Mass_j + dM);
                        #pragma omp atomic
                        CellP[j].InternalEnergy *= dil;
                        #pragma omp atomic
                        CellP[j].InternalEnergyPred *= dil;
                    }
                    /* Accumulate actual deposition for measured-coupling reduction
                     * on the dying star (FIRE pattern); see out2particle. */
                    out.M_coupled += dM;
#ifdef METALS
                    out.Z_dep += wk * yield_metals;
#endif
#if defined(RESOLVED_ISM_FB_AFTER_CLOSING_KICK) && defined(RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB)
                    CellP[j].FBinjFlag = 1; /* deposit after the closing kick: the hydro pass is redone, as for SNe */
#endif
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                    if(loop_iteration == 0 && local.fb_channel == 2) {
                        #pragma omp atomic
                        FB_TestWindZcoupled += wk * yield_metals;
                    }
                    if(loop_iteration == 0 && local.fb_channel == 2) {
                        #pragma omp atomic
                        FB_TestWindMcoupled += dM;
                    }
#endif
#if defined(RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED) || defined(TEST_KICK_FLOOR_DUMP)
                    resolvedism_fb_receiver_deposit_done(j, 0, 3);
#endif
                    P[j].wakeup = -1;
                    NeedToWakeupParticles_local = 1;
                    wakeup_list_note(j);
                }

#ifdef GALSF_RESOLVEDISM_DUST
                /* Inject dust from AGB ejecta (no SN destruction here — that's in the thermal file) */
                if(local.Mej > 0) {
                    double dM = wk * local.Mej;
                    double Mnew_j = Mass_j + dM;
                    for(k = 0; k < NUM_RESOLVEDISM_DUST; k++) {
                        double D_old;
                        #pragma omp atomic read
                        D_old = CellP[j].Dust[k];
                        double dMD = wk * local.DustYields[k];
                        double dD = (dMD - D_old * dM) / Mnew_j;
                        #pragma omp atomic
                        CellP[j].Dust[k] += dD;
                    }
                }
#endif

                /* ---- Momentum kick (wind, AGB, radpressure) ---- */
#ifdef GALSF_RESOLVEDISM_WINDS_THERMAL_ONLY
                /* PURE THERMAL wind mode (bracketing experiment, GRIFFIN fig.3 right
                 * column; 2026-07-05): NO momentum kick — the FULL wind kinetic
                 * luminosity wk * 1/2 Mej v_w^2 is deposited as heat (mass+metals
                 * still deposited as usual). Brackets the physical answer from the
                 * opposite side of momentum-only. Mutually exclusive w/ WINDS_THERMAL. */
                if(local.WindMomentum > 0 && local.Mej > 0) {
                    double dM_w0 = wk * local.Mej;
                    double v_w0  = local.WindMomentum / local.Mej;
                    double dE_full = 0.5 * (wk * local.Mej) * v_w0 * v_w0;
                    double du_full = dE_full / (Mass_j + dM_w0);
                    #pragma omp atomic
                    CellP[j].InternalEnergy += du_full;
                    #pragma omp atomic
                    CellP[j].InternalEnergyPred += du_full;
                    out.P_dep += wk * local.WindMomentum; /* momentum equivalent of the heat */
#if defined(RESOLVED_ISM_FB_AFTER_CLOSING_KICK) && defined(RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB)
                    CellP[j].FBinjFlag = 1; /* deposit after the closing kick: the hydro pass is redone, as for SNe */
#endif
#if defined(RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED) || defined(TEST_KICK_FLOOR_DUMP)
                    resolvedism_fb_receiver_deposit_done(j, 0, 4);
#endif
                    P[j].wakeup = -1;
                    NeedToWakeupParticles_local = 1;
                    wakeup_list_note(j);
                }
#else
                if(local.WindMomentum > 0) {
                    double dp_share = wk * local.WindMomentum;
                    double dM_wind = (local.Mej > 0) ? wk * local.Mej : 0;
                    double dv_mag2 = 0;
                    double v_prekick[3]; /* pre-kick velocity: residual must use it (2026-07-18 fix 3) */
                    for(k = 0; k < 3; k++) {v_prekick[k] = P[j].Vel[k];}
                    for(k = 0; k < 3; k++) {
                        double dp_k = dp_share * dir_[k];
                        /* momentum-CONSERVING kick (2026-07-18 fix 2): the added mass must not
                         * arrive carrying dM*v_j of free momentum; new v = (M v + dp)/(M+dM). */
                        double dv_k = (dp_k * All.cf_atime + dM_wind * (local.StarVel[k] - v_prekick[k])) / (Mass_j + dM_wind); /* ejecta arrives with the star's velocity */
                        #pragma omp atomic
                        P[j].Vel[k] += dv_k;
                        #pragma omp atomic
                        CellP[j].VelPred[k] += dv_k;
                        #pragma omp atomic
                        P[j].dp[k] += dp_k * All.cf_atime;
                        out.MomentumInjected[k] += dp_k;
                        dv_mag2 += dv_k * dv_k;
                    }
                    out.P_dep += dp_share * sqrt(dir_[0]*dir_[0] + dir_[1]*dir_[1] + dir_[2]*dir_[2]);
                    force_note_motion_change(j);
#if defined(RESOLVED_ISM_FB_AFTER_CLOSING_KICK) && defined(RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB)
                    CellP[j].FBinjFlag = 1; /* deposit after the closing kick: the hydro pass is redone, as for SNe */
#endif
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                    if(loop_iteration == 0 && local.fb_channel == 2) {
                        double dpa = 0; for(k = 0; k < 3; k++) {dpa += (dp_share * dir_[k]) * (dp_share * dir_[k]);}
                        #pragma omp atomic
                        FB_TestWindPabs += sqrt(dpa);
                        for(k = 0; k < 3; k++) {
                            #pragma omp atomic
                            FB_TestWindPvec[k] += dp_share * dir_[k];
                        }
                    }
                    if(loop_iteration == 1) {
                        double dpa = 0; for(k = 0; k < 3; k++) {dpa += (dp_share * dir_[k]) * (dp_share * dir_[k]);}
                        #pragma omp atomic
                        FB_TestRadpPabs += sqrt(dpa);
                        for(k = 0; k < 3; k++) {
                            #pragma omp atomic
                            FB_TestRadpPvec[k] += dp_share * dir_[k];
                        }
                    }
#endif
#ifdef GALSF_RESOLVEDISM_WINDS_THERMAL
                    /* GRIFFIN-style inelastic residual (Lahen+23 eq. 3, 2026-07-05):
                     * the momentum kick transfers only ~dM/m of the wind KE to bulk
                     * motion; the remainder physically thermalizes at the (unresolved)
                     * reverse shock. Deposit it as heat. Default OFF: momentum-only is
                     * the deliberate anti-overcooling choice; this flag enables the
                     * energy-conserving variant for A/B testing (wind35 Weaver slope,
                     * cluster pre-SN pressurization). At Z~0.1 Zsun this is ~1% of an
                     * SN for 12-25 Msun stars but 0.2-0.7 SN-equiv for 60-100 Msun. */
                    if(local.Mej > 0 && local.WindMomentum > 0) {
                        double dM_w = wk * local.Mej;
                        double v_w  = local.WindMomentum / local.Mej;  /* wind speed, code units */
                        double dvrel2 = 0; int kk_w;
                        for(kk_w = 0; kk_w < 3; kk_w++) {
                            double vw_k = v_w * dir_[kk_w];  /* wind vector along the deposited momentum */
                            double dvr = vw_k + (local.StarVel[kk_w] - v_prekick[kk_w])/All.cf_atime;   /* PRE-kick velocity (2026-07-18 fix 3): post-kick v under-deposits the residual by x+(1-x)^3 at finite dM/M */
                            dvrel2 += dvr*dvr;
                        }
                        double dE_th = 0.5 * (Mass_j*dM_w/(Mass_j+dM_w)) * dvrel2; /* inelastic residual */
                        double du_th = dE_th / (Mass_j + dM_w);
                        #pragma omp atomic
                        CellP[j].InternalEnergy += du_th;
                        #pragma omp atomic
                        CellP[j].InternalEnergyPred += du_th;
                    }
#endif
                    /* diagnostic: flag extreme kicks (>500 km/s in code velocity units) */
                    {
                        double dv_mag = sqrt(dv_mag2);
                        double vk0, vk1, vk2;
                        #pragma omp atomic read
                        vk0 = P[j].Vel[0];
                        #pragma omp atomic read
                        vk1 = P[j].Vel[1];
                        #pragma omp atomic read
                        vk2 = P[j].Vel[2];
                        double vmag = sqrt(vk0*vk0 + vk1*vk1 + vk2*vk2);
                        if(dv_mag > 500.0 || vmag > 5000.0)
                            printf("WIND_KICK_WARN: Task=%d star=%llu(%.1fMsun) -> cell=%llu dv=%.1f |v|=%.1f Nngb=%.2f rho=%.3e wk=%.4f r=%.4f ch=%d\n",
                                ThisTask, (unsigned long long)local.StarID, local.StarMass,
                                (unsigned long long)P[j].ID, dv_mag, vmag,
                                P[j].NumNgb, CellP[j].Density, wk, kernel.r, local.fb_channel);
                    }
#if defined(RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED) || defined(TEST_KICK_FLOOR_DUMP)
                    resolvedism_fb_receiver_deposit_done(j, sqrt(dv_mag2) / All.cf_atime, 5);
#endif
                    P[j].wakeup = -1;
                    NeedToWakeupParticles_local = 1;
                    wakeup_list_note(j);
                }
#endif /* GALSF_RESOLVEDISM_WINDS_THERMAL_ONLY (kick block ends here) */
#ifdef COSMIC_RAY_FLUID
                if(loop_iteration == 0 && local.WindCREnergy > 0) {resolvedism_inject_cr(wk * local.WindCREnergy, local.WindMomentum / local.Mej, j, rhat);}
#endif

                } /* critical (fb_mom_receiver) */

                /* NaN sanity check */
                {
                    for(k=0;k<3;k++) {
                        double vk;
                        #pragma omp atomic read
                        vk = P[j].Vel[k];
                        if(!isfinite(vk)) {
                            printf("NAN_CHECK_FB_MOMENTUM: Task=%d neighbor ID=%llu Vel[%d]=%.6e after injection from star target=%d\n",
                                ThisTask, (unsigned long long)P[j].ID, k, vk, target);
                        }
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

    if(mode == 0) {out2particle_resolvedismFB_momentum(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;}
    return 0;
}


static void resolvedism_fb_momentum_walk(int fb_loop_iteration)
{
    #include "../system/code_block_xchange_perform_ops_malloc.h"
    loop_iteration = fb_loop_iteration;
    #include "../system/code_block_xchange_perform_ops.h"
    #include "../system/code_block_xchange_perform_ops_demalloc.h"
}

/* -1 (wind/AGB weighting) also runs the normalisation passes: -3 HEALPIX mean direction, -4 Σ|q|; -2 (radp weighting) runs -5 Σ|q| */
void resolvedism_fb_momentum_calc(int fb_loop_iteration)
{
    if(fb_loop_iteration == -1) {for(int i = 0; i < N_gas; i++) {if(P[i].Type == 0) {CellP[i].FB_WeightMass = P[i].Mass;}}}
    resolvedism_fb_momentum_walk(fb_loop_iteration);
    if(fb_loop_iteration == -2) {
        for(int i : ActiveParticleList) {if(P[i].Type == 4) {P[i].FB_QnormSum = 0;}}
        resolvedism_fb_momentum_walk(-5);
        return;
    }
    if(fb_loop_iteration != -1) return;
#ifdef GALSF_RESOLVEDISM_FB_HEALPIX
    for(int i : ActiveParticleList) {if(P[i].Type == 4) {P[i].FB_VecSum[0] = P[i].FB_VecSum[1] = P[i].FB_VecSum[2] = 0;}}
    resolvedism_fb_momentum_walk(-3);
#endif
    for(int i : ActiveParticleList) {if(P[i].Type == 4) {P[i].FB_QnormSum = 0;}}
    resolvedism_fb_momentum_walk(-4);
}

#include "../system/code_block_xchange_finalize.h"

#ifdef GALSF_RESOLVEDISM_RADPRESSURE_TREERAD
/* ============================================================================
 * LEBRON-style DIRECT radiation-pressure force, computed PER GAS CELL from the
 * tree attenuated per-pixel band fluxes (Uli 2026-07-08).
 *
 * Every gas cell already carries CellP[i].{UV,LW,NUV,OPT}_flux[NPIX] (LW dropped with GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT): the flux
 * ARRIVING from each HEALPix pixel direction, stored WITHOUT the 1/4pi (i.e.
 * Sum_sources L_band[erg/s] * inv_r2[code_len^-2], per pixel; see gravtree.cc
 * ~657-664, capped for photon conservation ~714). The absorbed luminosity of a
 * cell in a band/pixel is (identically to the photon-conservation cap at
 * gravtree.cc:690-693):
 *     L_abs = F_band[pfx] * sigma_eff_code / (4pi),
 *     sigma_eff_code = sigma_band_cgs * DGR * N_H(cell) / UNIT_LENGTH_IN_CGS^2 .
 * n_hat(pfx) (pix2vec_ring) points from the cell TOWARD the source, so the photon
 * travels source->cell along -n_hat and the absorbed momentum pushes the cell
 * along -n_hat (radially AWAY from the star). Per band/pixel the momentum is
 * dp = (1/c) dt L_abs; summed over pixels and bands and deposited LOCALLY here.
 *   dp_vec_cgs = -(dt_cgs/c) * Sum_pfx n_hat(pfx) *
 *                   Sum_band sigma_band*DGR*N_H/UNIT_LEN^2 * F_band[pfx] / 4pi .
 * Converted to code momentum exactly like the star-side radp
 * (dp_code = dp_cgs / (UNIT_MASS_IN_CGS * All.UnitVelocity_in_cm_per_s)) and
 * applied as a velocity kick dv = dp_code * cf_atime / Mass.
 *
 * This REPLACES the star-side DIRECT term (that block is #ifdef'd out above);
 * the IR-trapping boost stays in the star-side path. DGR is taken exactly as the
 * momentum path / tree cap use it (DUST -> P[i].DGR_around/RESOLVEDISM_DGR_MW_ABS, else the global
 * normalized DGR). Called once per step from resolvedism_inject_fb_energy(),
 * after the tree walk has finalized the fluxes. ========================== */
void resolvedism_radpressure_treerad(void)
{
    const double sig_uv = 2.0e-21, sig_nuv = 1.3e-21, sig_opt = 0.5e-21; /* cm^2 / H, per band */
    const double inv4pi = 1.0 / (4.0 * M_PI);
    const double area_conv = All.cf_a2inv / (UNIT_LENGTH_IN_CGS * UNIT_LENGTH_IN_CGS); /* cm^2 -> comoving code_len^2, matching the comoving 1/r^2 fluxes */
    const double p_conv = 1.0 / (UNIT_MASS_IN_CGS * All.UnitVelocity_in_cm_per_s); /* cgs p -> code p */
    int i;
    /* ---- Photon-conservation cap for the tree-flux deposit (2026-07-28) ----
     * Each target's pixel rays are independent, so Sum_cells(implied absorbed L)
     * has no constraint to stay <= Sum_stars L (the TREE_RAY sweep has this cap;
     * the tree-flux path did not -- radp_set measured 16x over-deposit at tau=12).
     * Pre-pass: implied absorbed luminosity with the SAME per-pixel dust
     * attenuation as the deposit below; scale all deposits by L_emit/A_abs. */
    double fcons = 1.0;
    {
        double L_emit = 0, A_abs = 0;
        for(i = 0; i < NumPart; i++) {
            if(STELLA_OWNS_STAR(P[i]) && P[i].Mass > 0) {
#ifdef GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT
                L_emit += P[i].UV_luminosity; /* LW (11.2-13.6 eV) is inside UV (6-13.6 eV) */
#else
                L_emit += P[i].UV_luminosity + P[i].LW_luminosity;
#endif
                /* BAND-COMPLETE CAP (2026-07-29): deposit couples NUV/OPT too
                 * (auto-enabled by RADPRESSURE in precompiler_logic.h) -- the
                 * UV-only pre-pass under-counted both sums by exactly 1.3154x. */
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
                L_emit += resolvedism_L_NUV_below_6eV(i); /* NUV_flux carries 3.4-6 eV */
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
                L_emit += P[i].OPT_luminosity;
#endif
            }
        }
        for(i = 0; i < NumPart; i++) /* ALL gas cells: absorbed RATE must be bounded by the emitted rate, not just the active subset */
        {
            if(P[i].Type != 0 || P[i].Mass <= 0) {continue;}
            double NH_cell_pp = P[i].Mass * UNIT_MASS_IN_CGS * HYDROGEN_MASSFRAC / PROTONMASS_CGS;
            double DGR_pp = resolvedism_cell_DGR_solar(i);
            double se_uv_pp = sig_uv * DGR_pp * NH_cell_pp * area_conv;
            int pfx_pp;
            for(pfx_pp = 0; pfx_pp < NPIX; pfx_pp++)
            {
                double att_pp = 1.0; /* matches deposit: no dust-column attenuation (see REVISION note) */
#ifdef GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT
                A_abs += se_uv_pp * att_pp * (double)CellP[i].UV_flux[pfx_pp] * inv4pi;
#else
                A_abs += se_uv_pp * att_pp * ((double)CellP[i].UV_flux[pfx_pp] + (double)CellP[i].LW_flux[pfx_pp]) * inv4pi;
#endif
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
                A_abs += (sig_nuv * DGR_pp * NH_cell_pp * area_conv) * att_pp * (double)CellP[i].NUV_flux[pfx_pp] * inv4pi;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
                A_abs += (sig_opt * DGR_pp * NH_cell_pp * area_conv) * att_pp * (double)CellP[i].OPT_flux[pfx_pp] * inv4pi;
#endif
            }
        }
        double loc[2], glob[2]; loc[0] = L_emit; loc[1] = A_abs;
        MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(glob[1] > glob[0] && glob[1] > 0) {fcons = glob[0] / glob[1];}
        STELLA_CHECK("radp_photon_cap", fcons * glob[1] <= glob[0] * (1 + 1e-9) || glob[1] <= 0, "L_emit=%.6e A_abs_all=%.6e fcons=%.6e", glob[0], glob[1], fcons);
        if(ThisTask == 0) STELLA_CHECK_RAN("radp_photon_cap", glob[1] > 0);
    }
    for(int i : ActiveParticleList)
    {
        if(P[i].Type != 0 || P[i].Mass <= 0) {continue;}
        double dt = get_particle_timestep_in_physical(i);
        if(dt <= 0) {continue;}
        double dt_cgs = dt * UNIT_TIME_IN_CGS;
        /* DGR: use EXACTLY the tree's tr_dgr (gravtree.cc:602, = All.DGRnormalized,
         * documented "DGR: global All.DGRnormalized"). Photon conservation requires
         * the per-cell radp absorption to use the SAME dust cross-section the tree
         * attenuation + the photon-conservation cap (gravtree.cc:690-693) used, so we
         * never absorb more momentum than the flux was attenuated by. NOTE: the
         * star-side radp (line ~109) uses P[i].DGR_around/RESOLVEDISM_DGR_MW_ABS — but DGR_around is a
         * per-STAR kernel field (density.cc:399, DO_DENSITY_AROUND_NONGAS_PARTICLES)
         * and is NOT meaningful on gas cells; using it here would decouple absorption
         * from the tree's attenuation. */
        /* PER-CELL DGR (Uli sign-off 2026-07-28): the cell's own absorption uses its
         * own dust content -- consistent with the tree's dust-weighted column
         * (dust-column leaf weighting) and the conservation cap (gravtree.cc),
         * replacing the global slice-1 approximation documented above. */
        double DGR = resolvedism_cell_DGR_solar(i);
        double NH_cell = P[i].Mass * UNIT_MASS_IN_CGS * HYDROGEN_MASSFRAC / PROTONMASS_CGS; /* # H atoms */
        /* per-band effective absorbing area in code_len^2 (matches the tree cap) */
        double se_uv  = sig_uv  * DGR * NH_cell * area_conv;
        double se_nuv = sig_nuv * DGR * NH_cell * area_conv;
        double se_opt = sig_opt * DGR * NH_cell * area_conv;
        double dp_vec[3] = {0.0, 0.0, 0.0};
        int pfx;
        for(pfx = 0; pfx < NPIX; pfx++)
        {
            /* THICK-LIMIT FIX (2026-07-28, radp_set measurement: deposit 16x physical
             * at tau=12): under the tree path the stored per-pixel fluxes are UNATTENUATED
             * 1/r^2 (the attenuation sweep is TREE_RAY-only; chemistry attenuates
             * target-side from the columns). Attenuate the DEPOSIT here, per pixel,
             * with the DGR-weighted dust column (the dust column carries the DGR
             * inside the path integral) -- stored fluxes stay raw so chemistry does
             * not double-attenuate. */
            /* REVISION (2026-07-29, radp2 control-subtracted measurement): the first
             * fix attenuated deposits with the dust column -- WRONG GEOMETRY: tree
             * columns run cell->box-edge (direction-total), not star->cell, so in the
             * thick regime every deposit was killed (measured ~0 vs L t/c). Proper
             * source-segmented attenuation needs TreeRay (v2). The photon-conservation
             * cap below is the correct minimal fix: it bounds the TOTAL deposited
             * momentum at L t/c (exact in the thick limit) while leaving the thin
             * limit untouched; spatial distribution stays subgrid-approximate. */
            double att_uv = 1.0, att_nuv = 1.0, att_opt = 1.0;
#ifdef GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT
            /* L_abs from this pixel, erg/s; disjoint bands UV 6-13.6 (LW inside), NUV 3.4-6, OPT 0.4-3.4 eV */
            double L_abs = se_uv * att_uv * (double)CellP[i].UV_flux[pfx];
#else
            /* L_abs from this pixel (all bands), erg/s; FUV cross-section also for LW sub-band */
            double L_abs = se_uv * att_uv * ((double)CellP[i].UV_flux[pfx] + (double)CellP[i].LW_flux[pfx]);
#endif
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            L_abs += se_nuv * att_nuv * (double)CellP[i].NUV_flux[pfx];
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            L_abs += se_opt * att_opt * (double)CellP[i].OPT_flux[pfx];
#endif
            L_abs *= inv4pi; /* fluxes stored without 1/4pi; restore it -> erg/s */
            if(!(L_abs > 0)) {continue;}
            double nhat[3]; pix2vec_ring(NSIDE, (long)pfx, nhat);
            double dp_scalar_cgs = fcons * L_abs * dt_cgs / C_LIGHT_CGS; /* g cm/s (fcons: photon-conservation cap) */
            /* push AWAY from the source: photon momentum is along -n_hat(pfx) */
            int k; for(k = 0; k < 3; k++) {dp_vec[k] += -nhat[k] * dp_scalar_cgs;}
        }
        double dpmag_cgs = sqrt(dp_vec[0]*dp_vec[0] + dp_vec[1]*dp_vec[1] + dp_vec[2]*dp_vec[2]);
        if(!(dpmag_cgs > 0)) {continue;}
        int k;
        for(k = 0; k < 3; k++)
        {
            double dp_code = dp_vec[k] * p_conv;
            double dv = dp_code * All.cf_atime / P[i].Mass;
            P[i].Vel[k] += dv;
            CellP[i].VelPred[k] += dv;
        }
        force_raise_motion_bound(i);
#if defined(RESOLVED_ISM_FB_AFTER_CLOSING_KICK) && defined(RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB)
        CellP[i].FBinjFlag = 1; /* deposit after the closing kick: the hydro pass is redone, as for SNe */
#endif
        RadPressure_dp_thisStep += dpmag_cgs; /* channel-3 ledger (FeedbackBudget) */
    }
}
#endif /* GALSF_RESOLVEDISM_RADPRESSURE_TREERAD */

#endif /* GALSF_RESOLVEDISM_FB */
