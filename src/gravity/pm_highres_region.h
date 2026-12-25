#ifndef PM_HIGHRES_REGION_H
#define PM_HIGHRES_REGION_H

/* High-resolution-region membership test for PM_PLACEHIGHRESREGION zoom runs — the single home
 * for pmforce_is_particle_high_res, shared by the PM solver (pm_nonperiodic.cc) and the gravity
 * tree walks (forcetree.cc CPU walk + gpu_gravtree.cc device walk). A high-res particle uses the
 * finer short-range PM cutoff (All.Rcut[1]/All.Asmth[1]); the device walk needs this on-device,
 * so the body is a KOKKOS_INLINE_FUNCTION. Pure in the standard case (function of type + the
 * compile-time region mask); the SPECIAL_GAS_TREATMENT variant reads All.Xmintot/Xmaxtot, which
 * are device-accessible under the All-mirror.
 *
 * Include AFTER declarations/allvars.h (All.* and Vec3 come from the including TU). */

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
KOKKOS_INLINE_FUNCTION int pmforce_is_particle_high_res(int type, const Vec3<double>& Pos)
{
#ifndef SPECIAL_GAS_TREATMENT_IN_HIGHRESREGION
  /* standard treatment */
  (void)Pos;
  return (1 << type) & (PM_PLACEHIGHRESREGION);
#else

  if((1 << type) & (PM_PLACEHIGHRESREGION))
    return 1;

  /* special treatment */
  int j, flag = 1;
  for(j = 0; j < 3; j++)
    if(Pos[j] < All.Xmintot[1][j] || Pos[j] > All.Xmaxtot[1][j])
      flag = 0;

  return flag;
#endif
}
#endif /* PMGRID && PM_PLACEHIGHRESREGION */

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(SELFGRAVITY_OFF) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
/* The upper limits a gas cell's adaptive softening is held at: ADAPTIVE_GRAVSOFT_MAX_SOFT_HARD_LIMIT if set, and the PM
 * split scale. Used for the gas softening below and by the AGS zeta gate (gradient_finalize_ags_zeta_impl), which must drop
 * the correction term wherever the softening is held instead of following the kernel radius. */
KOKKOS_INLINE_FUNCTION double gas_adaptive_softening_upper_limit(const Vec3<double>& Pos)
{
    double lim = MAX_REAL_NUMBER; (void)Pos;
#if defined(ADAPTIVE_GRAVSOFT_MAX_SOFT_HARD_LIMIT) && (defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(SELFGRAVITY_OFF))
    lim = DMIN(lim, ADAPTIVE_GRAVSOFT_MAX_SOFT_HARD_LIMIT / All.cf_atime);   /* only the gas branch of the softening applies it */
#endif
#ifdef PMGRID
    if(All.Asmth[0] > 0) {lim = DMIN(lim, 0.5 * All.Asmth[0]);}
#ifdef PM_PLACEHIGHRESREGION
    if(pmforce_is_particle_high_res(0, Pos)) {lim = DMIN(lim, 0.5 * All.Asmth[1]);}
#endif
#endif
    return lim;
}
#endif

/* Single source of truth for per-particle gravitational softening kernel radius,
 * shared by forcetree.cc (host fallback / single-particle entry) and
 * gpu_force_update.cc (device compute_all_force_softening sweep). */
KOKKOS_INLINE_FUNCTION double compute_force_softening_kernel_radius_P(const struct particle_data &p)
{
    double soft = All.ForceSoftening[p.Type];   /* default if no branch below is active */

#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    if(p.Type == 4) {soft = p.StarParticleEffectiveSize;}
#endif

#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    if((1 << p.Type) & (ADAPTIVE_GRAVSOFT_FORALL)) {soft = p.AGS_KernelRadius;}
#endif

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(SELFGRAVITY_OFF)
    if(p.Type == 0) {soft = DMIN(p.KernelRadius, gas_adaptive_softening_upper_limit(p.Pos));}
#endif

#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(p.Type == 4) {soft = All.ForceSoftening[p.Type] * DMIN(100., DMAX(1., pow(p.Mass * UNIT_MASS_IN_SOLAR / 100., 0.33)));}
#endif

#if defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
    if((1 << p.Type) & (ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)) {
        if((p.tidal_tensor_mag_prev > 0) && (All.Time > All.TimeBegin)) {
            soft = DMIN(1.e2 * All.ForceSoftening[p.Type],
                        DMAX(All.ForceSoftening[p.Type],
                             All.ForceSoftening[p.Type] + 1.25 * pow((All.DesNumNgb * All.G * p.Mass / p.tidal_tensor_mag_prev), 1. / 3.)));
        } else {
            soft = 100. * All.ForceSoftening[p.Type];
        }
    }
#endif

#ifdef PMGRID
    if(All.Asmth[0] > 0) {soft = DMIN(soft, 0.5 * All.Asmth[0]);}
#ifdef PM_PLACEHIGHRESREGION
    if(pmforce_is_particle_high_res(p.Type, p.Pos)) {soft = DMIN(soft, 0.5 * All.Asmth[1]);}
#endif
#endif

    return soft;
}

#endif /* PM_HIGHRES_REGION_H */
