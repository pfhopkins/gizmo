/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* The thermal energy of one mechanical-feedback deposit into one gas cell: the specific energy the pair kernel works with and
   books (TE_injected), and the host update of the cell (mechanical_fb.cc). Self-contained (needs DMAX and KOKKOS_INLINE_FUNCTION)
   so that test/unit/test_mechfb_cell_energy.cc checks the same lines.
   Stella arm (GALSF_RESOLVEDISM + GALSF_RESOLVEDISM_STELLAR_TABLES): the pair kernel leaves u as it is and books the coupled heat of
   cold ejecta, m_f (u - u_0); the host dilutes u by m_0/m_f and adds that heat. Elsewhere the pair kernel shares u over the added
   mass and books m_f u - m_0 u_0, and the host adds (-dm/m_f) u + dTE/m_f. Either way m_f u_f - m_0 u_0 is the coupled heat. */
#ifndef MECHANICAL_FB_CELL_ENERGY_H
#define MECHANICAL_FB_CELL_ENERGY_H

/* pair kernel: whether a deposit of this mode (loop_iteration 0 SNe and Type Ia, 1 winds and AGB ejecta) keeps the coupled heat
   (the cell's closure). GALSF_RESOLVEDISM_WINDS without GALSF_RESOLVEDISM_WINDS_THERMAL (and without _THERMAL_ONLY) is
   momentum-only winds, as stella_dev: the mass-return mode gives mass, metals and the kick, no heat. */
KOKKOS_INLINE_FUNCTION int mechfb_retain_thermal(int loop_iteration)
{
#if defined(GALSF_RESOLVEDISM_WINDS) && !defined(GALSF_RESOLVEDISM_WINDS_THERMAL) && !defined(GALSF_RESOLVEDISM_WINDS_THERMAL_ONLY)
    if(loop_iteration == 1) {return 0;} /* momentum-only winds */
#endif
    (void)loop_iteration;
    return 1;
}

/* pair kernel: the heat of the residual (Energy_injected - kinetic) the cell takes, before the Stella closure; none if the mode
   keeps no heat */
KOKKOS_INLINE_FUNCTION double mechfb_pair_residual_heat(int retain_thermal_flag, double pnorm, double U_thermal_residual_tocouple)
{
    double d_Egy_internal = pnorm * U_thermal_residual_tocouple;
    if(retain_thermal_flag == 0) d_Egy_internal = 0;
    return d_Egy_internal;
}

/* pair kernel: u of the cell once the ejecta mass is added (m0 -> mf) */
KOKKOS_INLINE_FUNCTION double mechfb_pair_u_after_mass(double u, double m0, double mf)
{
#if !(defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES)) /* the Stella arm dilutes on the host and books cold ejecta in TE_injected */
    u *= m0 / mf; /* the ejecta bring no thermal energy of their own beyond what is coupled below: the cell's specific energy is shared over the added mass */
#endif
    return u;
}

/* pair kernel: the thermal energy the deposit books (TE_injected), from mass m0 and u0 before and mf and u after */
KOKKOS_INLINE_FUNCTION double mechfb_pair_TE_injected(double m0, double mf, double u0, double u)
{
#if defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES)
    return mf * (u - u0); /* cold ejecta: the added mass carries no ambient u */
#else
    return mf * u - m0 * u0;
#endif
}

/* host: whether the cell's energy is updated (heat coupled, or mass added that shares u) */
KOKKOS_INLINE_FUNCTION int mechfb_cell_takes_deposit(double dTE, double dm)
{
    return (dTE > 0 || dm > 0);
}

/* host: the change of u for booked heat dTE (clamped so the cell keeps non-negative energy; *dTE returns the clamped value),
   u the cell's specific energy at this point (on the Stella arm already diluted by m0/mf) */
KOKKOS_INLINE_FUNCTION double mechfb_cell_dU(double m0, double mf, double dm, double u, double *dTE)
{
    double TE_0 = m0 * u; *dTE = DMAX(-TE_0, *dTE); /* ensure against non-negative values */
    double dU = (-dm / mf) * u + (1. / mf) * (*dTE); /* using new mass get updated internal energy */
#if defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES)
    dU = (1. / mf) * (*dTE); /* the dilution is done before */
#endif
    return dU;
}

/* host: the predicted energy after the deposit (u itself gets + dU) */
KOKKOS_INLINE_FUNCTION double mechfb_cell_u_pred_after(double u_pred, double dU, double dTE, double m0, double mf)
{
#if defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES)
    (void)dTE; (void)m0; (void)mf;
    return u_pred + dU; /* diluted before with u, dU is the heat alone */
#else
    (void)dU;
    return (m0 / mf) * u_pred + (1. / mf) * dTE; /* diluted the same way as u (equal to adding dU when it equals the energy), so it cannot go negative */
#endif
}

#endif
