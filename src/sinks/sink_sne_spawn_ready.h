#ifndef GIZMO_SINK_SNE_SPAWN_READY_H
#define GIZMO_SINK_SNE_SPAWN_READY_H

#include "../declarations/allvars.h"

static KOKKOS_INLINE_FUNCTION int SNe_are_type_Ia_core(double t_gyr, double sn_cc_max_age_gyr)
{
    return (t_gyr > sn_cc_max_age_gyr) ? 1 : 0;
}

#if defined(SINK_WIND_SPAWN) && defined(GALSF_FB_MECHANICAL_SNE_SPAWN)
/* Avoid turning a floating-point residual into two vanishing-mass cells. */
static constexpr double fire_sn_spawn_mass_roundoff = 1.e-12;

static KOKKOS_INLINE_FUNCTION double fire_sn_spawn_cell_mass(void)
{
    return 0.5 / UNIT_MASS_IN_SOLAR;
}

static KOKKOS_INLINE_FUNCTION bool
fire_snia_balance_can_spawn_core(const struct particle_data &p, double cell_mass)
{
    return DMIN(p.Mass, p.unspawned_snia_mass) > fire_sn_spawn_mass_roundoff * cell_mass;
}

template <typename AgeFn>
static KOKKOS_INLINE_FUNCTION bool
fire_sn_spawn_ready_impl(int i, const struct particle_data *pp,
                         double cell_mass, double sn_cc_max_age_gyr,
                         AgeFn &&age_gyr_fn)
{
    if(pp[i].Type != 4 || !(pp[i].Mass > 0)) {return false;}
    if(fire_snia_balance_can_spawn_core(pp[i], cell_mass)) {return true;}
    const double batch_mass = DMAX(2, (SINK_WIND_SPAWN)) * cell_mass;
    const double pending_cc = DMIN(pp[i].Mass, pp[i].unspawned_wind_mass);
    return pending_cc >= batch_mass ||
           (pending_cc > fire_sn_spawn_mass_roundoff * cell_mass &&
            SNe_are_type_Ia_core(age_gyr_fn(), sn_cc_max_age_gyr) != 0);
}
#endif

#endif /* GIZMO_SINK_SNE_SPAWN_READY_H */
