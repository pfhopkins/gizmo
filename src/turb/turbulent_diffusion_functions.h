/* turbulent_diffusion_functions.h -- per-pair turbulent metal diffusion flux.
 *
 * Replaces the #include-fragment turb/turbulent_diffusion.h. Body is guarded
 * by TURB_DIFF_METALS so callers can invoke the function unconditionally; when
 * the flag is off the function compiles to a no-op.
 *
 * Writes out.Dyield[k] (i-side, per-thread accumulator, no atomic needed).
 * Each side applies the exchange for its own step: the limiters bound the amount
 * over the pair step dt_pair = max(dt_i, dt_j), and cell i receives the fraction
 * dt_i/dt_pair of it.
 * With METALS_EXACT_PAIRWISE_EXCHANGE the shorter step owns the pair (equal steps: half
 * each), computes it over its own step and also writes -exchange to CellP[j].Dyield.
 * One factor on the whole pair then keeps every debit within holding / N of the cell
 * that gives, N = pair evaluations that can touch that cell in this pass (counted in
 * the gradient pass), so the summed debits of a pass never exceed what a cell holds.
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
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    const double dt_j = get_particle_timestep_in_physical(0, const_cast<struct particle_data *>(&Pj));
    if(!PAIR_EXCHANGE_I_OWNS(dt_i, dt_j) && !PAIR_EXCHANGE_SPLIT(dt_i, dt_j)) { return; } /* j owns the pair and does it at its own step */
    if(Pj.KernelRadius <= 0) { return; } /* the gradient pass does not count such a neighbour */
    const double owner_share = PAIR_EXCHANGE_I_OWNS(dt_i, dt_j) ? 1.0 : 0.5;
    dt_pair = dt_i; /* the owner's step */
#endif

    double wt_i = 0.5, wt_j = 0.5;
    double diffusion_wt = wt_i*local.TD_DiffCoeff + wt_j*CPj.TD_DiffCoeff;
#ifdef HYDRO_SPH
    diffusion_wt *= 0.5 * (local.Density + CPj.Density) * All.cf_a3inv;
#else
    diffusion_wt *= Face_Density;
#endif
    double massflux = fabs( Face_Area_Norm * diffusion_wt / (DMIN(kernel.h_i, kernel.h_j) * All.cf_atime) * dt_pair / (DMIN(local.Mass, Pj.Mass)) );
    if(massflux > 0.25) { diffusion_wt *= 0.25 / massflux; }

    double rho_i = local.Density * All.cf_a3inv;
    double rho_j = CPj.Density * All.cf_a3inv;
    double rho_ij = 0.5 * (rho_i + rho_j);
    const double dt_fraction_i = (dt_pair > 0) ? dt_i / dt_pair : 0; /* cell i receives the amount for its own step */

#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    double cmag_slot[NUM_METAL_SPECIES] = {0}; /* this evaluation's exchange into i, closed and bounded after the loop */
#endif
    for(int k_species=0; k_species<NUM_METAL_SPECIES; k_species++)
    {
#ifdef GALSF_SINGLE_STARS_METAL_ORIGIN_TRACERS
        if(k_species >= GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET && k_species < GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + GALSF_SINGLE_STARS_METAL_ORIGIN_METAL_LABELS) {continue;} /* the metal labels have no flux of their own: they move with the total-Z exchange below */
#endif
#ifdef GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS
        const int recycled_fraction = (k_species >= GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + 8 && k_species < GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS); /* own flux on the direct gradient, bounded below */
#else
        const int recycled_fraction = 0;
#endif
        double cmag = 0.0, grad_dot_x_ij = 0.0;
        double Z_j = Pj.Metallicity[k_species];
        double d_scalar = local.Metallicity[k_species] - Z_j;
        for(int k=0; k<3; k++)
        {
            double grad_direct = d_scalar * kernel.dp[k] * rinv * rinv;
            double grad_ij = grad_direct;
#if !defined(TURB_DIFF_METALS_LOWORDER)
            if(!recycled_fraction) {grad_ij = wt_i*local.Gradients.Metallicity[k_species][k] + wt_j*CPj.Gradients.Metallicity[k_species][k];}
#endif
            grad_dot_x_ij += grad_ij * kernel.dp[k];
            grad_ij = MINMOD(grad_ij, grad_direct);
            cmag += Face_Area_Vec[k] * grad_ij;
        }
        cmag /= All.cf_atime;

        double d_scalar_tmp = d_scalar - grad_dot_x_ij;
        double d_scalar_hll = MINMOD(d_scalar, d_scalar_tmp);
        double hll_corr = rho_ij
            * hll_correction_fn(d_scalar_hll, 0., rho_ij, diffusion_wt, v_hll, Face_Area_Norm, kernel.r, All.cf_atime)
            / (-diffusion_wt);
        double cmag_corr = cmag + hll_corr;
        cmag = MINMOD(1.5*cmag, cmag_corr);
        double f_direct = Face_Area_Norm * d_scalar * rinv / All.cf_atime;
        if((f_direct*cmag < 0) && (fabs(f_direct) > HLL_DIFFUSION_OVERSHOOT_FACTOR*fabs(cmag))) { cmag = 0; }

        cmag *= -diffusion_wt * dt_pair;
        if(fabs(cmag) > 0)
        {
            double zlim = 0.25 * DMIN( DMIN(local.Mass, Pj.Mass)*fabs(d_scalar),
                                       DMAX(local.Mass*local.Metallicity[k_species], Pj.Mass*Z_j) );
            if(fabs(cmag) > zlim) { cmag *= zlim / fabs(cmag); }
#ifndef HYDRO_SPH
            double dmet = (Z_j - local.Metallicity[k_species]) * fabs(mdot_estimated) * dt_pair;
            cmag = MINMOD(dmet, cmag);
#endif
#ifdef TURB_DIFF_METALS_MAX_DONOR_FRACTION_PER_PAIR
            if(!recycled_fraction) {
            /* the donor loses at most this fraction of its species-k mass per pair (same value from either side) */
            double pair_cap = (TURB_DIFF_METALS_MAX_DONOR_FRACTION_PER_PAIR) * ((cmag > 0) ? Pj.Mass*Z_j : local.Mass*local.Metallicity[k_species]);
            if(fabs(cmag) > pair_cap) { cmag = (cmag > 0) ? pair_cap : -pair_cap; }
            }
#endif
            /* only cell i is updated, with its own step's share of the pair exchange; j takes its share when it is active.
               So across timebins metal mass is conserved to integration accuracy, as momentum and energy are; only total mass
               has machinery that makes it exact (the MFV mass flux, where the endpoint with the shorter step owns the pair and
               updates both sides). METALS_EXACT_PAIRWISE_EXCHANGE does the same for metals (GitHub issue #35). */
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
            cmag_slot[k_species] = owner_share * cmag;
#else
            out.Dyield[k_species] += cmag * dt_fraction_i;
#endif
        }
        (void)recycled_fraction;
    }
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
#ifdef GALSF_SINGLE_STARS_27_ELEMENT_YIELDS
    cmag_slot[0] = 0;
    for(int k = 2; k <= NUM_LIVE_SPECIES_FOR_COOLTABLES; k++) {cmag_slot[0] += cmag_slot[k];} /* slot 1 is He */
    for(int k = 0; k < 16; k++) {cmag_slot[0] += cmag_slot[METALS_EXTRA_PASSIVE_SPECIES_OFFSET + k];}
#endif
    /* debit bound: a cell gives at most (its holding) / N per evaluation; one factor for all slots keeps the pair antisymmetric and
       slot 0 the sum of the metal slots. The apply loop's floor at zero then never acts on the diffusive exchange */
    double td_s = 1;
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {
#ifdef GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS
        if(k >= GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + 8 && k < GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS) {continue;} /* the recycled fractions have their own bound below */
#endif
        const double a = cmag_slot[k];
        if(a == 0) {continue;}
        const double hold = (a > 0) ? Pj.Mass*Pj.Metallicity[k] : local.Mass*local.Metallicity[k]; /* a > 0: j gives */
        const double nd = (a > 0) ? (double)CPj.TD_NumPairs : (double)local.TD_NumPairs;
        const double lim = (1. - 1.e-12) * DMAX(hold, 0) / DMAX(nd, 1.); /* margin for the round-off of the sum */
        if(fabs(a) * td_s > lim) {td_s = lim / fabs(a);}
    }
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {
#ifdef GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS
        if(k >= GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + 8 && k < GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS) {continue;}
#endif
        cmag_slot[k] *= td_s;}
#ifdef GALSF_SINGLE_STARS_METAL_ORIGIN_TRACERS
    { /* the metal-origin labels move with the total-Z exchange, in the giving cell's proportions F_c / Z: each label's debit is
         then within the same bound as slot 0, and a cell never holds more labelled metal than metal */
        const double a0 = cmag_slot[0];
        const double z_d = (a0 > 0) ? Pj.Metallicity[0] : local.Metallicity[0]; /* a0 > 0: j gives */
        if(a0 != 0 && z_d > 0) {
            for(int k = GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET; k < GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + GALSF_SINGLE_STARS_METAL_ORIGIN_METAL_LABELS; k++) {cmag_slot[k] = a0 * ((a0 > 0) ? Pj.Metallicity[k] : local.Metallicity[k]) / z_d;}
        }
    }
#endif
#ifdef GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS
    { /* the recycled fractions F_g (slots 8..): one factor on the pair from the exclusive shares E_g = F_g - F_g+1 (E_0 = 1 - F_1,
         E_G = F_G); each cell gives at most its E_g / N of every share, so 1 >= F_1 >= F_2 >= ... >= 0 stays true */
        const int G = GALSF_SINGLE_STARS_RECYCLING_GENERATIONS, r0 = GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + 8;
        double r_s = 1;
        for(int g = 0; g <= G; g++) {
            const double a = ((g > 0) ? cmag_slot[r0 + g - 1] : 0) - ((g < G) ? cmag_slot[r0 + g] : 0); /* share g into i */
            if(a == 0) {continue;}
            const MyFloat *Fd = (a > 0) ? Pj.Metallicity : local.Metallicity; /* a > 0: j gives */
            const double m_d = (a > 0) ? Pj.Mass : local.Mass, nd = (a > 0) ? (double)CPj.TD_NumPairs : (double)local.TD_NumPairs;
            const double e_d = ((g > 0) ? (double)Fd[r0 + g - 1] : 1.) - ((g < G) ? (double)Fd[r0 + g] : 0.);
            const double lim = (1. - 1.e-12) * DMAX(m_d * e_d, 0) / DMAX(nd, 1.);
            if(fabs(a) * r_s > lim) {r_s = lim / fabs(a);}
        }
        for(int g = 0; g < G; g++) {cmag_slot[r0 + g] *= r_s;}
    }
#endif
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {
        const double a = cmag_slot[k];
        if(a != 0) {out.Dyield[k] += a; Kokkos::atomic_add(const_cast<MyFloat *>(&CPj.Dyield[k]), (MyFloat)(-a));} /* CellP[j] itself */
    }
#ifdef TEST_METALS_PAIRWISE_COUNT_EVALUATIONS
    out.TD_NumEvals += 1; Kokkos::atomic_add(const_cast<int *>(&CPj.TD_NumEvals), 1);
    if(td_s < 1) {out.TD_NumScaled += 1;}
#endif
#endif
#endif /* TURB_DIFF_METALS */
}

#endif /* TURBULENT_DIFFUSION_FUNCTIONS_H */
