/* sfr_eval_core.h -- shared host/device SSOT for get_starformation_rate()
 *
 * Keeps host star_formation_parent_routine() (galaxy_sf/sfr_eff.cc) and
 * device gizmo_gpu_sfr_evaluate_active() (core/gpu_drift.cc) bit-identical
 * for all non-effective-EOS, non-Grackle, non-subgrid-wind, non-bit256
 * star formation configurations (including FIRE, STARFORGE, and hybrid
 * SINGLE_STAR_AND_SSP_HYBRID_MODEL).
 */
#ifndef GIZMO_SFR_EVAL_CORE_H
#define GIZMO_SFR_EVAL_CORE_H

#include "../system/eigen_symmetric.h"

#if defined(GALSF) \
    && !defined(GALSF_EFFECTIVE_EQS) \
    && !defined(COOL_GRACKLE) \
    && !defined(GALSF_SUBGRID_WINDS) \
    && !(defined(SINGLE_STAR_SINK_FORMATION) && ((SINGLE_STAR_SINK_FORMATION) & 256))
#define GIZMO_GPU_SFR_EVAL_SUPPORTED 1

GIZMO_GPU_FUNCTION static inline int sfr_core_single_star_eligible(int i, const struct particle_data *pp)
{
#if defined(SINGLE_STAR_SINK_DYNAMICS)
    if(pp[i].Type == 0 || pp[i].Type == 5)
    {
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
        if(pp[i].Type == 5) {return 1;}
        if(pp[i].Type == 0) {return (pp[i].Mass * UNIT_MASS_IN_SOLAR > (SINGLE_STAR_AND_SSP_HYBRID_MODEL)) ? 0 : 1;}
#else
        return 1;
#endif
    }
#else
    (void) i; (void) pp;
#endif
    return 0;
}

GIZMO_GPU_FUNCTION static inline double get_starformation_rate_gpu_core(int i, int mode,
                                                                        struct particle_data *pp,
                                                                        struct gas_cell_data *cell)
{
    double rateOfSF, tsfr;
    int flag = 1, j, k;
    if(pp[i].Mass <= 0 || cell[i].Density <= 0) {flag = 0;}
#ifdef SINK_WIND_SPAWN
    if(pp[i].ID == All.SpawnedWindCellID) {flag = 0;}
#endif
    if(All.ComovingIntegrationOn && cell[i].Density < All.OverDensThresh) {flag = 0;}
    if(cell[i].Density * All.cf_a3inv < All.PhysDensThresh) {flag = 0;}
#if defined(GALSF_SFR_VIRIAL_CRITERION_TIMEAVERAGED) && (GALSF_SFR_VIRIAL_SCALING <= 0)
    if(flag == 0 && mode == 0) {cell[i].AlphaVirial_SF_TimeSmoothed = 0;}
#endif
    tsfr = sqrt(All.PhysDensThresh / (cell[i].Density * All.cf_a3inv)) * All.MaxSfrTimescale;
    rateOfSF = pp[i].Mass / tsfr;
    if(tsfr <= 0 || rateOfSF <= 0 || flag == 0) {return 0;}

#if defined(SINGLE_STAR_SINK_DYNAMICS) && defined(SINGLE_STAR_SINK_FORMATION)
    int cell_can_be_singlestar = sfr_core_single_star_eligible(i, pp);
#endif

    int exceeds_force_softening_threshold = 0;
#if (SINGLE_STAR_SINK_FORMATION & 1024)
    if(DMIN(pp[i].KernelRadius, 2. * pp[i].Get_Particle_Size()) <= DMAX(All.MinKernelRadius, 2. * All.ForceSoftening[0])) {exceeds_force_softening_threshold = 1;}
    if(mode == 0) {if(exceeds_force_softening_threshold) {return 10. * rateOfSF;}}
#endif

    double dv2abs = 0, dv2abs_0 = 0, divv = 0, gradv[9] = {0}, cs_eff = 0, vA = 0, v_fast = 0;
    cs_eff = cell[i].thermal_soundspeed();
    vA = cell[i].Alfven_speed();
    v_fast = sqrt(cs_eff * cs_eff + vA * vA);
    for(j = 0; j < 3; j++) {
        for(k = 0; k < 3; k++) {
            double vt = cell[i].Gradients.Velocity[j][k] * All.cf_a2inv;
            if(All.ComovingIntegrationOn) {if(j == k) {vt += All.cf_hubble_a;}}
            gradv[3 * j + k] = vt;
            dv2abs += vt * vt;
            if(j == k) {divv += vt;}
        }
    }
    dv2abs_0 = dv2abs;
#if defined(SINGLE_STAR_SINK_DYNAMICS) && defined(SINGLE_STAR_SINK_FORMATION) && defined(SINK_OPACITY_LIMIT_THERMODYNAMICS)
    double nHcgs = HYDROGEN_MASSFRAC * (cell[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS);
    if(nHcgs > 1e13) {v_fast = DMIN(v_fast, 0.2 / UNIT_VEL_IN_KMS);}
#endif

#if defined(GALSF_SFR_VIRIAL_SCALING)
    double v_eff_touse = v_fast;
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    v_eff_touse = cs_eff;
#endif
    double k_cs = 1. * v_eff_touse / (pp[i].Get_Particle_Size() * All.cf_atime);
    double alpha_crit = 1.0;
#if defined(SINGLE_STAR_SINK_DYNAMICS) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(cell_can_be_singlestar) {k_cs *= M_PI;}
#endif
#if (GALSF_SFR_VIRIAL_SCALING >= 0)
    if(divv < 0) {dv2abs -= divv * divv / 3.;}
#endif
    double Mach_eff_2 = 0, cs2_contrib = 2. * k_cs * k_cs;
    Mach_eff_2 = dv2abs / cs2_contrib;
    dv2abs += 2. * k_cs * k_cs;
    double alpha_vir = dv2abs / (8. * M_PI * All.G * cell[i].Density * All.cf_a3inv);
#if defined(GALSF_SFR_VIRIAL_CRITERION_TIMEAVERAGED)
    double dtime = get_particle_timestep_in_physical(i, pp);
    double alpha_0 = 1. / (1. + alpha_vir);
    double dtau = DMIN(1., DMAX(0., exp(-(DMIN(DMAX(8. * dtime / tsfr, 0.), 20.)))));
    double alpha_smoothed = DMIN(DMAX(cell[i].AlphaVirial_SF_TimeSmoothed * dtau + alpha_0 * (1. - dtau), 1.e-10), 1.);
    if(mode == 0) {cell[i].AlphaVirial_SF_TimeSmoothed = alpha_smoothed;}
    alpha_vir = 1. / alpha_smoothed - 1.;
#endif
    if(exceeds_force_softening_threshold) {alpha_vir /= 10.;}
#if (GALSF_SFR_VIRIAL_SCALING == -1)
    if((alpha_vir > alpha_crit) && (cell[i].Density * All.cf_a3inv < 100. * All.PhysDensThresh)) {rateOfSF *= 0.0015;}
#endif
#if (GALSF_SFR_VIRIAL_SCALING == 0)
    if(alpha_vir > alpha_crit) {rateOfSF = 0;}
#endif
#if (GALSF_SFR_VIRIAL_SCALING == 1)
    rateOfSF *= exp(-1.4 * DMIN(DMIN(DMAX(sqrt(DMAX(MIN_REAL_NUMBER, alpha_vir)), 1.e-4), 1.e10), 22.));
#endif
#if (GALSF_SFR_VIRIAL_SCALING == 2)
    Mach_eff_2 = DMIN(DMAX(1.e-5, Mach_eff_2 / 3.), 1.e4);
    if(!isfinite(Mach_eff_2)) {Mach_eff_2 = 1.e4;}
    double S_ln = log(1. + Mach_eff_2 / 4.);
    double S_crit = log(alpha_vir * (1. + 2. * Mach_eff_2 * Mach_eff_2 / (1. + Mach_eff_2 * Mach_eff_2)));
    rateOfSF *= 0.5 * exp(3. * S_ln / 8.) * (1. + erf((S_ln - S_crit) / sqrt(2. * S_ln)));
#endif
#if (GALSF_SFR_VIRIAL_SCALING == 3)
    if(alpha_vir > alpha_crit) {rateOfSF *= 0.01;}
#endif
    (void) Mach_eff_2; (void) alpha_crit;
#endif

#if (SINGLE_STAR_SINK_FORMATION & 2)
#if defined(SINGLE_STAR_SINK_DYNAMICS)
    if(divv >= 0) {rateOfSF = 0;}
#else
    if(divv >= 0) {
        double dv_turb_est = sqrt(DMAX(dv2abs_0 - divv * divv / 3., MIN_REAL_NUMBER));
        if(pp[i].Particle_DivVel > 0 && 1. / divv < tsfr && divv > 0.3 * dv_turb_est) {rateOfSF = 0;}
    }
#endif
#endif
    (void) dv2abs_0;

#if (SINGLE_STAR_SINK_FORMATION & 128)
    for(j = 0; j < 3; j++) {
        for(k = 0; k < j; k++) {
            double temp = gradv[3 * j + k];
            gradv[3 * j + k] = 0.5 * (gradv[3 * j + k] + gradv[3 * k + j]);
            gradv[3 * k + j] = 0.5 * (temp + gradv[3 * k + j]);
        }
    }
    {
        double eval1[3] = {0};
        eigen_symmetric_values(gradv, eval1, 3);
        if(exceeds_force_softening_threshold == 0) {
            for(k = 0; k < 3; k++) {if(eval1[k] >= 0) {rateOfSF = 0;}}
        }
    }
#endif

#if (SINGLE_STAR_SINK_FORMATION & 64)
    double cs_touse = cs_eff;
    double MJ_crit = DMAX(DMIN(1.e6, 1. * pp[i].Mass * UNIT_MASS_IN_SOLAR), 100.);
    if(exceeds_force_softening_threshold) {MJ_crit = DMAX(1.e6, 100. * pp[i].Mass * UNIT_MASS_IN_SOLAR);}
#if defined(SINGLE_STAR_SINK_DYNAMICS) && defined(SINGLE_STAR_SINK_FORMATION)
    if(cell_can_be_singlestar) {cs_touse = v_fast; MJ_crit = DMIN(1.e4, DMAX(1.e-3, 100. * pp[i].Mass * UNIT_MASS_IN_SOLAR));}
#endif
    double MJ_solar = 2. * pow(cs_touse * UNIT_VEL_IN_KMS / 0.2, 3) / sqrt(cell[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS / (HYDROGEN_MASSFRAC * 1.0e3));
    if(MJ_solar > MJ_crit) {rateOfSF = 0;}
#endif

#ifdef SINGLE_STAR_AND_SSP_HYBRID_MODEL
    if(cell_can_be_singlestar == 0) {return rateOfSF;}
#endif

#ifdef GALSF_SFR_TIDAL_HILL_CRITERION
    if(exceeds_force_softening_threshold == 0 && rateOfSF > 0) {
        if(pp[i].tidal_tensorps[0][0] + pp[i].tidal_tensorps[1][1] + pp[i].tidal_tensorps[2][2] >= 0) {
            rateOfSF = 0;
        } else {
            double h_i = ForceSoftening_KernelRadius_P(i, pp);
            double fac_self = -All.G * pp[i].Mass * kernel_gravity(0., 1., 1., 1) / (h_i * h_i * h_i);
            double tt[9];
            for(j = 0; j < 3; j++) {
                for(k = 0; k < 3; k++) {
                    tt[3 * j + k] = pp[i].tidal_tensorps[j][k];
                    if(j == k) {tt[3 * j + k] += fac_self;}
                }
            }
            double eval_tt[3] = {0};
            eigen_symmetric_values(tt, eval_tt, 3);
            for(k = 0; k < 3; k++) {if(eval_tt[k] >= 0) {rateOfSF = 0;}}
        }
    }
#endif

#if (SINGLE_STAR_SINK_FORMATION & 4)
    if(cell[i].Density_Relative_Maximum_in_Kernel > 0) {rateOfSF = 0;}
#endif

#if (SINGLE_STAR_SINK_FORMATION & 8)
    if(pp[i].Sink_Ngb_Flag) {rateOfSF = 0;}
    if(pp[i].Min_Distance_to_Sink < DMAX(pp[i].KernelRadius, SinkParticle_GravityKernelRadius)) {rateOfSF = 0;}
#if (defined(COOLING) || defined(EOS_GMC_BAROTROPIC))
    if(pp[i].Min_Distance_to_Sink * All.cf_atime * UNIT_LENGTH_IN_AU < 0.1) {rateOfSF = 0;}
#endif
#endif

#if (SINGLE_STAR_SINK_FORMATION & 16)
    if(DMIN(pp[i].Min_Sink_Approach_Time, pp[i].Min_Sink_Freefall_time) < tsfr) {rateOfSF = 0;}
#endif

#if defined(SINGLE_STAR_SINK_DYNAMICS) && defined(SINGLE_STAR_SINK_FORMATION)
    rateOfSF *= 1.0e20;
#endif
    (void) mode; (void) exceeds_force_softening_threshold; (void) gradv;
    return rateOfSF;
}

#endif /* GIZMO_GPU_SFR_EVAL_SUPPORTED */

#endif /* GIZMO_SFR_EVAL_CORE_H */
