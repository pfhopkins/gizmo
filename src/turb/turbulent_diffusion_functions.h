/* turbulent_diffusion_functions.h -- per-pair turbulent metal diffusion flux.
 *
 * Replaces the #include-fragment turb/turbulent_diffusion.h. Body is guarded
 * by TURB_DIFF_METALS so callers can invoke the function unconditionally; when
 * the flag is off the function compiles to a no-op.
 *
 * Writes out.Dyield[k] (i-side, per-thread accumulator, no atomic needed).
 * j-side writes have been removed — they were gated on the legacy
 * j_is_active_for_fluxes flag which is always 0 in modern GIZMO.
 * Each side applies the exchange for its own step: the limiters bound the amount
 * over the pair step dt_pair = max(dt_i, dt_j), and cell i receives the fraction
 * dt_i/dt_pair of it.
 *
 * Requires allvars.h, kernel.h, hydro_structs.h, hydro_pair_types.h.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef TURBULENT_DIFFUSION_FUNCTIONS_H
#define TURBULENT_DIFFUSION_FUNCTIONS_H

#include "../hydro/hydro_pair_types.h"

KOKKOS_INLINE_FUNCTION
void turb_diff_metals_compute_pair(
    const struct hydro_data_in &local,
    const struct particle_data &Pj,
    const struct gas_cell_data &CPj,
    const struct kernel_hydra &kernel,
    double rinv,
    const Vec3<double> &Face_Area_Vec,
    double Face_Area_Norm,
    double Face_Density,
    double v_hll,
    double dt_pair,
    double dt_i,
    double mdot_estimated,
    struct hydro_data_out &out)
{
#ifdef TURB_DIFF_METALS
    if(!((local.Mass>0) && (Pj.Mass>0) && ((local.TD_DiffCoeff>MIN_REAL_NUMBER) || (CPj.TD_DiffCoeff>MIN_REAL_NUMBER)))) { return; }

    double wt_i = 0.5, wt_j = 0.5;
    double diffusion_wt = wt_i*local.TD_DiffCoeff + wt_j*CPj.TD_DiffCoeff;
#ifdef HYDRO_SPH
    diffusion_wt *= 0.5 * (local.Density + CPj.Density) * All.cf_a3inv;
#else
    diffusion_wt *= Face_Density;
#endif
    double massflux = fabs( Face_Area_Norm * diffusion_wt / (DMIN(kernel.h_i, kernel.h_j) * All.cf_atime) * dt_pair / (DMIN(local.Mass, Pj.Mass)) );
    if(massflux > 0.25) { diffusion_wt *= 0.25 / massflux; }
    if(!(diffusion_wt > 0) || !(dt_pair > 0)) { return; }

    const double inv_a = 1.0 / All.cf_atime;
    const double rinv2 = rinv * rinv;
    const double min_mass = DMIN(local.Mass, Pj.Mass);
    const double neg_diff_dt = -diffusion_wt * dt_pair;
    const double dt_fraction_i = dt_i / dt_pair; /* cell i receives the amount for its own step */
#ifndef HYDRO_SPH
    const double abs_mdot_dt = fabs(mdot_estimated) * dt_pair;
#endif
    const double f_direct_geom = Face_Area_Norm * rinv * inv_a;

#if defined(TURB_DIFF_METALS_LOWORDER)
    /* With LOWORDER, grad_ij = grad_direct = d_scalar * dp * rinv^2, so grad_dot_x_ij == d_scalar
       identically (d_scalar_hll == 0, hll_corr == 0) and the geometry factor & overshoot check are
       species-independent and hoist completely outside the NUM_METAL_SPECIES loop. */
    (void)v_hll;
    const double geom = (Face_Area_Vec[0] * kernel.dp[0]
                       + Face_Area_Vec[1] * kernel.dp[1]
                       + Face_Area_Vec[2] * kernel.dp[2]) * rinv2 * inv_a;
    if((f_direct_geom * geom < 0) && (fabs(f_direct_geom) > HLL_DIFFUSION_OVERSHOOT_FACTOR * fabs(geom))) { return; }
    const double flux_prefac = geom * neg_diff_dt;
    if(!isfinite(flux_prefac) || flux_prefac == 0) { return; }

    for(int k_species=0; k_species<NUM_METAL_SPECIES; k_species++)
    {
        const double Z_i = local.Metallicity[k_species];
        const double Z_j = Pj.Metallicity[k_species];
        const double d_scalar = Z_i - Z_j;
        if(d_scalar == 0) { continue; }
        double cmag = d_scalar * flux_prefac;
        const double abs_cmag = fabs(cmag);
        if(abs_cmag > 0)
        {
            const double zlim = 0.25 * DMIN( min_mass * fabs(d_scalar),
                                             DMAX(local.Mass * Z_i, Pj.Mass * Z_j) );
            if(abs_cmag > zlim) { cmag = (cmag >= 0) ? zlim : -zlim; }
#ifndef HYDRO_SPH
            const double dmet = (-d_scalar) * abs_mdot_dt;
            cmag = MINMOD(dmet, cmag);
#endif
            /* only cell i is updated, with its own step's share of the pair exchange; j takes its share when it is active.
               So across timebins metal mass is conserved to integration accuracy, as momentum and energy are; only total mass
               has machinery that makes it exact (the MFV mass flux, where the endpoint with the shorter step owns the pair and
               updates both sides). An opt-in exact form for metals along those lines is described in GitHub issue #35. */
            out.Dyield[k_species] += cmag * dt_fraction_i;
        }
    }
#else
    const double rho_ij = 0.5 * (local.Density + CPj.Density) * All.cf_a3inv;
    /* hll_correction_fn(d_scalar_hll, 0, ...) is linear in d_scalar_hll; hoist its species-independent factor */
    const double hll_prefac = rho_ij
        * hll_correction_fn(1.0, 0., rho_ij, diffusion_wt, v_hll, Face_Area_Norm, kernel.r, All.cf_atime)
        / (-diffusion_wt);

    for(int k_species=0; k_species<NUM_METAL_SPECIES; k_species++)
    {
        double cmag = 0.0, grad_dot_x_ij = 0.0;
        const double Z_i = local.Metallicity[k_species];
        const double Z_j = Pj.Metallicity[k_species];
        const double d_scalar = Z_i - Z_j;
        for(int k=0; k<3; k++)
        {
            const double grad_direct = d_scalar * kernel.dp[k] * rinv2;
            double grad_ij = wt_i*local.Gradients.Metallicity[k_species][k] + wt_j*CPj.Gradients.Metallicity[k_species][k];
            grad_dot_x_ij += grad_ij * kernel.dp[k];
            grad_ij = MINMOD(grad_ij, grad_direct);
            cmag += Face_Area_Vec[k] * grad_ij;
        }
        cmag *= inv_a;

        const double d_scalar_tmp = d_scalar - grad_dot_x_ij;
        const double d_scalar_hll = MINMOD(d_scalar, d_scalar_tmp);
        const double hll_corr = hll_prefac * d_scalar_hll;
        const double cmag_corr = cmag + hll_corr;
        cmag = MINMOD(1.5*cmag, cmag_corr);
        const double f_direct = f_direct_geom * d_scalar;
        if((f_direct*cmag < 0) && (fabs(f_direct) > HLL_DIFFUSION_OVERSHOOT_FACTOR*fabs(cmag))) { cmag = 0; }

        cmag *= neg_diff_dt;
        const double abs_cmag = fabs(cmag);
        if(abs_cmag > 0)
        {
            const double zlim = 0.25 * DMIN( min_mass * fabs(d_scalar),
                                             DMAX(local.Mass * Z_i, Pj.Mass * Z_j) );
            if(abs_cmag > zlim) { cmag = (cmag >= 0) ? zlim : -zlim; }
#ifndef HYDRO_SPH
            const double dmet = (-d_scalar) * abs_mdot_dt;
            cmag = MINMOD(dmet, cmag);
#endif
            out.Dyield[k_species] += cmag * dt_fraction_i;
        }
    }
#endif /* TURB_DIFF_METALS_LOWORDER */
#endif /* TURB_DIFF_METALS */
}

#endif /* TURBULENT_DIFFUSION_FUNCTIONS_H */
