/* hydro_pair_types.h -- shared helpers for per-pair hydro physics sub-modules.
 *
 * Provides:
 *   - HLL_DIFFUSION_COMPROMISE_FACTOR / HLL_DIFFUSION_OVERSHOOT_FACTOR macros
 *   - hll_correction_fn(): pure function replacing the old HLL_correction macro
 *
 * These were previously defined inline inside hydro_functions.h / hydro_evaluate.h
 * (and relied on captured locals), which blocked the per-module physics fragments
 * from being extracted into standalone KOKKOS_INLINE_FUNCTIONs. Centralising them
 * here lets conduction/viscosity/CR-diffusion/RT-explicit/turb-diffusion functions
 * take all their inputs as explicit arguments.
 *
 * Requires allvars.h / kernel.h / hydro_structs.h already included.
 */

#ifndef HYDRO_PAIR_TYPES_H
#define HYDRO_PAIR_TYPES_H

/* What one call of the hydro pair function (hydro_accumulate_neighbor) computes:
   the full hydro pass, or the first / a later transport sub-step (TRANSPORT_SUBCYCLE). */
#define HYDRO_PAIR_HYDRO_PASS     0
#define HYDRO_PAIR_SUBSTEP_FIRST  1
#define HYDRO_PAIR_SUBSTEP_LATER  2
/* Later sub-steps may skip the reconstruction and Riemann solve only where nothing they
   feed into the transport fluxes changes between sub-steps: not with MFV (each sub-step's
   mass flux carries cosmic rays across the face), not with cooling inside the sub-steps
   (it changes the pressure and sound speed), not in GR. Elsewhere every sub-step is a
   first sub-step. With MFM+GALSF the solve sets the pair signal speed, which the first
   sub-step then keeps for the later ones. */
#if defined(HYDRO_MESHLESS_FINITE_MASS) && !defined(GENERAL_RELATIVITY) && !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING))
#define HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN
#endif

#ifndef HLL_DIFFUSION_COMPROMISE_FACTOR
#ifdef MAGNETIC
#define HLL_DIFFUSION_COMPROMISE_FACTOR 1.1
#else
#define HLL_DIFFUSION_COMPROMISE_FACTOR 1.5
#endif
#endif

#ifndef HLL_DIFFUSION_OVERSHOOT_FACTOR
#if !defined(MAGNETIC) || defined(GALSF) || defined(COOLING) || defined(SINK_PARTICLES)
#define HLL_DIFFUSION_OVERSHOOT_FACTOR  0.005
#else
#define HLL_DIFFUSION_OVERSHOOT_FACTOR  1.0
#endif
#endif

KOKKOS_INLINE_FUNCTION
double hll_correction_fn(double ui, double uj, double wt, double kappa,
                         double v_hll, double Face_Area_Norm, double r, double cf_atime)
{
    double k_hll = v_hll * wt * r * cf_atime / fabs(kappa);
    k_hll = (0.2 + k_hll) / (0.2 + k_hll + k_hll * k_hll);
    return -1.0 * k_hll * Face_Area_Norm * v_hll * (ui - uj);
}

/* ownership of a pair exchange (MFV mass flux, METALS_EXACT_PAIRWISE_EXCHANGE): the endpoint with the shorter step
   applies it to both cells; with equal steps each side applies half; otherwise the other side does it */
#define PAIR_EXCHANGE_I_OWNS(dt_i, dt_j) ((dt_i) < (dt_j))
#define PAIR_EXCHANGE_SPLIT(dt_i, dt_j)  ((dt_i) == (dt_j))

#endif /* HYDRO_PAIR_TYPES_H */
