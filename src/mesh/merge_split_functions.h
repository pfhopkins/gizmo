#ifndef MERGE_SPLIT_FUNCTIONS_H
#define MERGE_SPLIT_FUNCTIONS_H

#include "../declarations/gpu_rng.h"

/* Single-source-of-truth (SSOT) merge/split eligibility and mass-target predicates shared
 * between host arbitration (src/mesh/merge_split.cc) and device-resident active candidate
 * compaction (src/core/gpu_drift.cc).
 *
 * Include order: after allvars.h, proto.h, and (on device TUs) timestep_functions.h. */

#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
/* Check if sufficient time has passed since the last merge-split of particle i. */
GIZMO_GPU_FUNCTION static inline int check_if_sufficient_mergesplit_time_has_passed_core(
    int i, struct particle_data *kp)
{
    double N_timesteps_fac = 300.; // require > N timesteps before next merge/split, default was 100, but can be more aggressive - something between 10-100 works well in practice [definitely shorter than 10 can cause problems]
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 2) || defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT)
    N_timesteps_fac = 30.;
#endif
    if(kp[i].Time_Of_Last_MergeSplit <= All.TimeBegin) /* spread initial timing out over a broader range so it doesn't all happen at once after the startup: one fixed delay per element, drawn from its identity alone so it is the same at every check */
    {
        constexpr uint64_t STARTUP_DELAY_RNG_SALT = gizmo_loop_rng_salt("initial_merge_split_delay");
        N_timesteps_fac *= 10. * gizmo_gpu_rand_double(gizmo_rng_particle_identity_key(kp[i]), gizmo_rng_event_counter(STARTUP_DELAY_RNG_SALT, 0, 0));
    }
    double dtime_code = All.Time - kp[i].Time_Of_Last_MergeSplit; // time [in code units] since last merge/split
    double dt_incodescale = (get_particle_timestep_in_physical(i, kp) * All.cf_hubble_a) * All.cf_atime; // timestep converted appropriately to code units [physical if non-comoving, else scale factor]
    if(dtime_code < N_timesteps_fac * dt_incodescale) {return 0;} // not enough time passed, prohibit
#if !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(All.ComovingIntegrationOn) {if(dtime_code < 1.e-8) {return 0;}} // also enforce an absolute time limit (don't use for nuclear zooms since absolute timesteps can become arbitrarily short
#endif
    return 1; // otherwise, if no check so far to reject, allow this merge/split
}
#endif

/* Multiplicative factor that determines the target mass of particle i for (de)refinement;
 * split_key is 1 for split or 0 for merge. */
GIZMO_GPU_FUNCTION static inline double target_mass_renormalization_factor_for_mergesplit_core(
    int i, int split_key, const struct particle_data *kp, const struct gas_cell_data *kc)
{
    (void)i; (void)split_key; (void)kp; (void)kc;
    double ref_factor = 1.0;
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
    ref_factor = 1; // need to determine appropriate desired refinement criterion, if resolution is not strictly pre-defined //
#endif

#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    if(kp[i].Type == 0)
    {
        double dt_to_ramp_refinement = 0.00001;
        dt_to_ramp_refinement = 1.e-6; // testing [for specific time chosen, hard-coded but change as needed]
        double minimum_refinement_mass_in_solar = 0.003; // aims at 0.01 effective

        double mcrit_0 = 1. * (4000.), m_ref_mJ = 0.003;
#if !(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 2)
        double T_eff = 1.23 * (5./3. - 1.) * U_TO_TEMP_UNITS * kc[i].InternalEnergyPred;
        double nH_cgs = kc[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS;
        double MJ = 9.e6 * pow(1 + T_eff / 1.e4, 1.5) / sqrt(1.e-12 + nH_cgs);
        if(All.ComovingIntegrationOn) {MJ *= pow(1. + (100. * COSMIC_BARYON_DENSITY_CGS) / (kc[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS), 3);}
        m_ref_mJ = 0.001 * MJ;
#endif
        int j; double r2 = 0, r2min = MAX_REAL_NUMBER;
        for(j = 0; j < SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM; j++)
        {
            r2 = (kp[i].Pos - All.SpecialParticle_Position_ForRefinement[j]).norm_sq() * All.cf_atime * All.cf_atime;
            if(r2 < r2min) {r2min = r2;}
        }
        r2 = r2min; // want minimum distance to nearest refinement center

        double rbh = sqrt(r2) * UNIT_LENGTH_IN_PC / 1000.;
        double r_pc = rbh * 1000., r0, f0 = 1;
#if !(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 2)
        if(rbh > 1.e-10 && isfinite(rbh) && rbh < 1.e10)
        {
            double mc = 1.e10, m_r1 = DMIN(mcrit_0, 7.e3), m_r2 = 10. * m_r1, m_r3 = 10. * m_r2, r1 = 1., r2_b = 10., r3 = 20.;
            if(rbh < r1) {mc = m_r1;} else {if(rbh < r2_b) {mc = m_r1 * exp(log(m_r2 / m_r1) * log(rbh / r1) / log(r2_b / r1));} else
            {if(rbh < r3) {mc = m_r2 * exp(log(m_r3 / m_r2) * log(rbh / r2_b) / log(r3 / r2_b));} else {mc = m_r3 * pow(rbh / r3, 3);}}}
            m_ref_mJ = DMIN(m_ref_mJ, mc);
        }
        double target_slope = 1.2;
        double slope = 0; slope = target_slope * (1. - exp(-(All.Time - All.TimeBegin) / dt_to_ramp_refinement)); // gradually ramp up refinement from snapshot

        double t_00 = All.TimeBegin;
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 1)
        t_00 = 0.1843705; // testing [for specific time chosen, hard-coded but change as needed]
#endif
        double dtau = (All.Time - t_00) / dt_to_ramp_refinement, dtdelay = 0.1, tfinal = 1.;
        if(dtau < dtdelay) {slope = 0;} else {slope = target_slope * (1. - exp(-((dtau - dtdelay) / (tfinal - dtdelay))));} // alt model

        if(dtau < dtdelay) {slope = 0;} else {if(dtau > tfinal) {slope = target_slope;} else {slope = target_slope * (dtau - dtdelay) / (tfinal - dtdelay);}}
        r0 = 1000.; if(r_pc < r0) {f0 *= pow(r_pc / r0, slope);}
        if(dtau < 2. * dtdelay) {slope *= 0;} else if(dtau < 3. * dtdelay) {slope *= (dtau - 2. * dtdelay) / dtdelay;}
        r0 = 100.; if(r_pc < r0) {f0 *= pow(r_pc / r0, slope);}
        if(dtau < 4. * dtdelay) {slope *= 0;} else if(dtau < 5. * dtdelay) {slope *= (dtau - 4. * dtdelay) / dtdelay;}
        r0 = 10.; if(r_pc < r0) {f0 *= pow(r_pc / r0, slope);}
        if(dtau < 6. * dtdelay) {slope *= 0;} else if(dtau < 7. * dtdelay) {slope *= (dtau - 6. * dtdelay) / dtdelay;}
        r0 = 1.; if(r_pc < r0) {f0 *= pow(r_pc / r0, slope);}
#else
        (void)dt_to_ramp_refinement;
#endif

#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 2) /* simpler refinement for even smaller-scale simulations */
        mcrit_0 = m_ref_mJ = 0.003; minimum_refinement_mass_in_solar = 4.e-8; f0 = 1; // 'baseline' resolution & maximum resolution target
#if !(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 3)
        r0 = 0.01; if(r_pc < r0) {f0 *= pow(r_pc / r0, 2);} // simple additional refinement criterion vs radius interior to inner radius
        f0 = DMAX(pow(r_pc / r0, 4), 1.e-4); // alternate, steeper falloff
#endif
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 3)
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4)
        mcrit_0 = m_ref_mJ = 0.009; f0 = 1; r0 = 0.3; if(r_pc > r0) {f0 *= pow(r_pc / r0, 1.5);}
#endif
        f0 = 1;
        r0 = 0.3; if(r_pc > r0) {f0 = pow(r_pc / r0, 1.5);}
        double r0p = r0; r0 = 200.; if(r_pc > r0) {f0 = pow(r0 / r0p, 1.5) * pow(r_pc / r0, 0.75);}
        r0 = 0.1; if(r_pc < r0) {f0 *= pow(r_pc / r0, 1);}
        r0 = 0.01; if(r_pc < r0) {f0 *= pow(r_pc / r0, 2);}
        r0 = 0.0033; if(r_pc < r0) {f0 *= pow(r_pc / r0, 2);}
        f0 = DMAX(f0, 1.e-4);
        double f0minfac = 30.;
        r0 = 0.001; if(r_pc < r0) {f0minfac *= pow(r_pc / r0, 2);}
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES < 4)
        f0minfac = DMAX(f0minfac, 0.005); // may need to be further lowered later
        minimum_refinement_mass_in_solar = 1.e-9;
        f0 = DMIN(DMAX(1., f0), f0minfac * f0);
#else
        f0minfac = DMAX(f0minfac, 0.015); // may need to be further lowered later
        f0 = DMIN(DMAX(DMAX(1., f0), 1. / m_ref_mJ), f0minfac * f0);
#endif
#endif
#endif

        double M_target = f0 * DMAX(mcrit_0, m_ref_mJ) / UNIT_MASS_IN_SOLAR;
        double M_min_absolute = minimum_refinement_mass_in_solar / UNIT_MASS_IN_SOLAR; // arbitrarily set minimum mass for refinement at any level
        double normal_median_mass = All.MaxMassForParticleSplit / 3.;
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4)
        ref_factor = DMAX(M_min_absolute / normal_median_mass, DMIN(M_target / normal_median_mass, 0.1 / (normal_median_mass * UNIT_MASS_IN_SOLAR)));
#else
        ref_factor = DMAX(M_min_absolute / normal_median_mass, DMIN(M_target / normal_median_mass, 1));
#endif
        return ref_factor;
    }
#endif

#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT)
    if(kp[i].Type == 0)
    {
        double mcrit_0 = 1. * (FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT);
        double T_eff = 1.23 * (5./3. - 1.) * U_TO_TEMP_UNITS * kc[i].InternalEnergyPred;
        double nH_cgs = kc[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS;
        double T_min_jeans = 1.e4; // dont use values below this for thermal jeans mass in refinement criterion
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
        T_min_jeans = 0.; // allow as cold as needed
#endif
        double MJ = 9.e6 * pow((T_eff + T_min_jeans) / 1.e4, 1.5) / sqrt(1.e-12 + nH_cgs); // Jeans mass (in solar), but modified with lower limit for temperature so we refine all cool gas equally, lower limit for numerical convenience for density
        if(All.ComovingIntegrationOn) {MJ *= pow(1. + (100. * COSMIC_BARYON_DENSITY_CGS) / (kc[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS), 3);} // ensure that only cells much denser than cosmic mean are eligible for refinement. use 100x so even cells outside Rvir are potentially eligible
        double m_ref_mJ = 0.001 * MJ;
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
        m_ref_mJ = 0.01 * MJ; // since using real thermal jeans, fully-cold, don't need to be as aggressive here
#endif
#if defined(SINK_CALC_DISTANCES)
        double rbh = kp[i].Min_Distance_to_Sink * All.cf_atime; // distance to nearest BH
        if(rbh > 1.e-10 && isfinite(rbh) && rbh < 1.e10)
        {
            double r1 = 1., r2_b = 10., r3 = 20.; // boundaries for different distance-based refinement thresholds, in physical kpc
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
            r1 = 0.1; r2_b = 1.; r3 = 10.; // need to be customized for the problem, here refining more so smaller zone size
#endif
            double mc = 1.e10, m_r1 = DMIN(mcrit_0, 7.e3), m_r2 = 10. * m_r1, m_r3 = 10. * m_r2; r1 /= UNIT_LENGTH_IN_KPC; r2_b /= UNIT_LENGTH_IN_KPC; r3 /= UNIT_LENGTH_IN_KPC;
            if(rbh < r1) {mc = m_r1;} else {if(rbh < r2_b) {mc = m_r1 * exp(log(m_r2 / m_r1) * log(rbh / r1) / log(r2_b / r1));} else
                {if(rbh < r3) {mc = m_r2 * exp(log(m_r3 / m_r2) * log(rbh / r2_b) / log(r3 / r2_b));} else {mc = m_r3 * pow(rbh / r3, 3);}}}
            m_ref_mJ = DMIN(m_ref_mJ, mc);
        }
#endif
        double M_target = DMAX(mcrit_0, m_ref_mJ) / UNIT_MASS_IN_SOLAR; // enforce minimum refinement to 7000 Msun, and convert to code units, compare to 0.001xJeans mass, which is designed to target desired levels
        double normal_median_mass = All.MaxMassForParticleSplit / 3.; // code median mass from ICs
        ref_factor = DMAX(1.e-30, DMIN(M_target / normal_median_mass, 1)); // this shouldn't get larger than unity since that would exceed the normal maximum mass
        return ref_factor;
    }
#endif

    return ref_factor;
}

/* Single-source-of-truth merge predicate shared by host does_particle_need_to_be_merged() and
 * device candidate compaction. Host-only eligibility hooks (starcluster age/tidal check and
 * wind-spawn target mass) are supplied by the caller via StarClusterHook and WindPromoHook so
 * both host and device execute the exact same branch structure and precedence. */
template <typename StarClusterHook, typename WindPromoHook>
GIZMO_GPU_FUNCTION static inline int does_particle_need_to_be_merged_core(
    int i, struct particle_data *kp, const struct gas_cell_data *kc,
    StarClusterHook starcluster_hook, WindPromoHook wind_promo_hook)
{
    (void)kp; (void)kc; (void)starcluster_hook; (void)wind_promo_hook;
    const double m = kp[i].Mass;
    if(m <= 0) {return 0;}
#ifdef PREVENT_PARTICLE_MERGE
    /* no merging, splitting still allowed (PREVENT_PARTICLE_MERGE_SPLIT disables both): the
       diffusion-free, finest-resolution reference case. */
    return 0;
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS
    if(kp[i].Type == 4 && kp[i].StarIdx > 0) {return 0;} /* an IMF-sampled star is one physical star, never merged */
#endif
#ifdef PREVENT_PARTICLE_MERGE_SPLIT
    return 0;
#else
#ifdef GRAIN_RDI_TESTPROBLEM
    return 0;
#endif
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    if(kp[i].Type == 4) {return starcluster_hook(i, kp);}
#endif
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(kp[i].Type > 0) {return 0;} // don't allow merging of collisionless particles [only splitting, in these runs]
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    if(kp[i].Type == 3) {return 0;} /* matches is_particle_a_special_zoom_target(i) */
#endif
#endif
#ifdef SINK_WIND_SPAWN
    if(kp[i].ID == All.SpawnedWindCellID && kp[i].Type == 0)
    {
        if(wind_promo_hook(i, kp, kc)) {return 1;}
    }
#endif
#ifdef PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT
    if(kp[i].Type == 0)
    {
        const double lambda_J = kc[i].fast_MHD_wavespeed() * sqrt(M_PI / (All.G * kc[i].Density * All.cf_a3inv));
        if((lambda_J > 4. * PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT * kp[i].Get_Particle_Size() * All.cf_atime) && (m < All.MaxMassForParticleSplit)) {return 1;} // de-refine
    }
#endif
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT)
    if(kp[i].Type > 0) {return 0;} // don't allow merging of collisionless particles [only splitting, in these runs]
    if(kp[i].Type == 0) {
        double rmin_pc = 700.;
#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL)
        rmin_pc = 10.;
#endif
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES)
        rmin_pc = 0;
#endif
        if(kp[i].Get_Particle_Size() * All.cf_atime * UNIT_LENGTH_IN_PC < rmin_pc) {return 0;} // if too high-res spatially, this equiv to size for m=7000 msun for nH=1e-3, dont let de-refine
    }
#endif
    const double ref_fac = target_mass_renormalization_factor_for_mergesplit_core(i, 0, kp, kc);
    if((kp[i].Type > 0) && (m > 0.5 * All.MinMassForParticleMerger * ref_fac)) {return 0;}
    if(m <= (All.MinMassForParticleMerger * ref_fac)) {return 1;}
    return 0;
#endif
}

/* Single-source-of-truth split predicate shared by host does_particle_need_to_be_split() and
 * device candidate compaction. */
GIZMO_GPU_FUNCTION static inline int does_particle_need_to_be_split_core(
    int i, const struct particle_data *kp, const struct gas_cell_data *kc)
{
    (void)kc;
    if(kp[i].Type != 0) {return 0;} // default behavior: only gas particles split //
#ifdef PREVENT_PARTICLE_MERGE_SPLIT
    return 0;
#else
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    if(kp[i].Type == 4) {return 0;}
#endif
    if(kp[i].Mass >= (All.MaxMassForParticleSplit * target_mass_renormalization_factor_for_mergesplit_core(i, 1, kp, kc))) {return 1;}
#ifdef PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT
    if(kp[i].Type == 0)
    {
        const double lambda_J = kc[i].fast_MHD_wavespeed() * sqrt(M_PI / (All.G * kc[i].Density * All.cf_a3inv));
        if((lambda_J < PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT * kp[i].Get_Particle_Size() * All.cf_atime) && (kp[i].Mass > 2 * All.MinMassForParticleMerger)) {return 1;} // refine
    }
#endif
    return 0;
#endif
}

/* Namespace-scope device hooks (CUDA nvcc compatible) for conservative device pre-filtering of
 * host-only starcluster age/tidal and wind-spawn promotion criteria. */
struct MsDeviceStarClusterHook {
    GIZMO_GPU_FUNCTION inline int operator()(int i, struct particle_data *kp) const
    {
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
        if(All.Time <= All.TimeBegin) {return 0;}
        if(kp[i].Mass * UNIT_MASS_IN_SOLAR > 1.e6) {return 0;}
#if !defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION) && !defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)
        if(get_particle_timestep_in_physical(i, kp) * UNIT_TIME_IN_GYR * 1000. > 0.01) {return 0;}
#endif
        return 1; /* conservative: host checks exact age and tidal-tensor criteria */
#else
        (void)i; (void)kp;
        return 0;
#endif
    }
};

struct MsDeviceWindPromoHook {
    GIZMO_GPU_FUNCTION inline int operator()(int i, const struct particle_data *kp, const struct gas_cell_data *kc) const
    {
        (void)i; (void)kp; (void)kc;
        return 1; /* conservative: host checks exact target_mass_for_wind_spawning(i) */
    }
};

/* Device- and host-callable candidate eligibility predicate using the exact SSOT merge and split
 * cores above. Returns 1 iff particle i may require a merge or split (zero false negatives). */
GIZMO_GPU_FUNCTION static inline int merge_split_candidate_eligible_core(
    int i, struct particle_data *kp, const struct gas_cell_data *kc, int n_gas)
{
#ifdef PREVENT_PARTICLE_MERGE_SPLIT
    (void)i; (void)kp; (void)kc; (void)n_gas;
    return 0;
#else
    if(kp[i].Mass <= 0) {return 0;}
    const int type = kp[i].Type;
#if defined(GALSF)
    if(type != 0 && type != 4) {return 0;}
#else
    if(type != 0) {return 0;}
#endif
    if(kp[i].KernelRadius <= 0) {return 0;}
    if(type == 0) {
        if(i >= n_gas || kc == nullptr) {return 0;}
        /* volatile read: prevents HIP/CUDA compiler from caching/reordering across shared fields */
        if(*(const volatile int *)&kc[i].recent_refinement_flag == 1) {return 0;}
    }
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(check_if_sufficient_mergesplit_time_has_passed_core(i, kp) == 0) {return 0;}
#endif
    if(does_particle_need_to_be_merged_core(i, kp, kc, MsDeviceStarClusterHook{}, MsDeviceWindPromoHook{})) {return 1;}
    if(does_particle_need_to_be_split_core(i, kp, kc)) {return 1;}
    return 0;
#endif /* PREVENT_PARTICLE_MERGE_SPLIT */
}

#endif /* MERGE_SPLIT_FUNCTIONS_H */
