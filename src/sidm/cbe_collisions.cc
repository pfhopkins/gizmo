/* cbe_collisions.cc -- top-level CBE collision-operator driver.
 *
 * Operator-split, run-level routine analogous to cooling_parent_routine: called
 * once per timestep from calculate_non_standard_physics() (core/run.cc), it loops
 * over active CBE particles and applies the enabled local (intra-cell) collision
 * operator to each cell's velocity basis functions. The per-cell physics lives in
 * the device-callable worker cbe_collision_apply (sidm/cbe_collisions_functions.h).
 *
 * Fully gated: a no-op unless CBE_INTEGRATOR_COLLISIONS is compiled AND the
 * cross-section parameter CBECollisionCrossSection > 0.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(CBE_INTEGRATOR) && defined(CBE_INTEGRATOR_COLLISIONS)
#include "cbe_collisions_functions.h"
#include "../solids/grain_helper_functions.h"

/* Top-level collision driver. Intra-cell + embarrassingly parallel (no
 * neighbors), so this is a plain active-particle loop over the local set;
 * a Kokkos parallel_for is a drop-in future swap (the worker is device-callable). */
void cbe_collision_parent_routine(void)
{
    for(int i : ActiveParticleList) {
        if(!(P[i].Mass > 0)) continue;

        const double dt_phys = get_particle_timestep_in_physical(i, P);
        if(!(dt_phys > 0)) continue;
#ifdef CBE_INTEGRATOR_OWN_MESH
        bool use_own_mesh = CBE_INTEGRATOR_MASSIVE_DOES_TYPE(P[i].Type);
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
        use_own_mesh = use_own_mesh && P[i].Type != 0;
#endif
        if(use_own_mesh) {
        const double V_a = get_particle_volume_ags(i);
        if(!(V_a > 0)) continue;
        double cbe_mass=0;
        for(int b=0;b<CBE_INTEGRATOR_NBASIS;b++) cbe_mass+=DMAX(P[i].CBE_basis_moments[b][0],0.0);
        double collision_mass=P[i].Mass;
#ifdef CBE_INTEGRATOR_DUST
        const bool dust_carrier=IS_DUST_GRAIN(P[i].Type);
        const double sigma_over_mu=dust_carrier ? grain_cross_section_per_unit_mass(P[i].Grain_Size,
                                                                                    All.CBEGrainCrossSectionRenorm)
                                                : All.CBECollisionCrossSection;
        const double restitution=dust_carrier ? All.CBEGrainRestitution : 1.0;
        if(dust_carrier) collision_mass=cbe_mass;
#else
        const double sigma_over_mu=All.CBECollisionCrossSection;
        const double restitution=1.0;
#endif
        if(!(sigma_over_mu>0)) continue;
        const double rho_phys = (collision_mass / V_a) * All.cf_a3inv;
#if defined(CBE_INTEGRATOR_DUST) && defined(GRAIN_EVOLUTION) && (GRAIN_EVOLUTION & 7)
        if(dust_carrier) {
            P[i].Grain_Size=(MyFloat)cbe_grain_evolution_collision_step(P[i].CBE_basis_moments,
                rho_phys,P[i].Grain_Size,All.CBEGrainCrossSectionRenorm,All.cf_atime,
                dt_phys,All.Grain_Size_Min,CBE_COLLISION_MODEL,restitution);
        } else
#endif
            cbe_collision_apply(P[i].CBE_basis_moments, rho_phys, sigma_over_mu,
                                All.cf_atime, dt_phys, CBE_COLLISION_MODEL,restitution);
        }
#endif
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
        if(P[i].Type == 0 && CellP[i].Density > 0) {
            double m_cbe = 0;
            for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
                m_cbe += DMAX(CellP[i].CBE_basis_moments[kb][0], 0.0);
            if(m_cbe > 0) {
                const double V_com = P[i].Mass / CellP[i].Density;
                const double rho_phys = m_cbe * All.cf_a3inv / V_com;
                const double sigma_over_mu=
#ifdef CBE_INTEGRATOR_DUST
                    grain_cross_section_per_unit_mass((P[i].Grain_Size>0)?P[i].Grain_Size:All.Grain_Size_Min,
                                                      All.CBEGrainCrossSectionRenorm);
#else
                    All.CBECollisionCrossSection;
#endif
                if(!(sigma_over_mu>0)) continue;
                const double restitution=
#ifdef CBE_INTEGRATOR_DUST
                    All.CBEGrainRestitution;
#else
                    1.0;
#endif
#if defined(CBE_INTEGRATOR_DUST) && defined(GRAIN_EVOLUTION) && (GRAIN_EVOLUTION & 7)
                P[i].Grain_Size=(MyFloat)cbe_grain_evolution_collision_step(CellP[i].CBE_basis_moments,
                    rho_phys,P[i].Grain_Size,All.CBEGrainCrossSectionRenorm,All.cf_atime,
                    dt_phys,All.Grain_Size_Min,CBE_COLLISION_MODEL,restitution);
                CellP[i].CBE_GrainNumber=m_cbe/(P[i].Grain_Size*P[i].Grain_Size*P[i].Grain_Size);
#else
                cbe_collision_apply(CellP[i].CBE_basis_moments, rho_phys,
                                    sigma_over_mu, All.cf_atime, dt_phys,
                                    CBE_COLLISION_MODEL,restitution);
#endif
                for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
                    for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
                        CellP[i].CBE_basis_moments_pred[kb][km] =
                            CellP[i].CBE_basis_moments[kb][km];
            }
        }
#endif
    }
}

#else

void cbe_collision_parent_routine(void) { }   /* gated-off stub */

#endif  /* CBE_INTEGRATOR && CBE_INTEGRATOR_COLLISIONS */
