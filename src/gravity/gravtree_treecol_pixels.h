/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* GALSF_RESOLVEDISM_TREECOL_PIXELS: column of dust-weighted gas in each HEALPix direction around a gas cell, summed in the gravity
   walk. Shared by the node moments and the host and device walks. */
#ifndef GRAVTREE_TREECOL_PIXELS_H
#define GRAVTREE_TREECOL_PIXELS_H
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS

#include "../mesh/kernel.h" /* kernel_gravity */
#include "../eos/eos_functions.h" /* return_dust_to_metals_ratio_vs_solar */
#include "healpix_ring.h"

/* gas mass times the dust-to-gas ratio relative to solar; zero for anything but gas */
KOKKOS_INLINE_FUNCTION double treecol_pixels_dust_mass(struct particle_data *pp, struct gas_cell_data *cell, int i)
{
    if(pp[i].Type != 0) {return 0;}
    return pp[i].Mass * DMAX(pp[i].Metallicity[0], 0) / All.SolarAbundances[0] * return_dust_to_metals_ratio_vs_solar(i, 0, pp, cell);
}

/* HEALPix RING pixel of the direction d; atan2 only near pixel edges */
KOKKOS_INLINE_FUNCTION int treecol_hpx_pixel(const Vec3<double> &d)
{
    double x = d[0], y = d[1], r = sqrt(x * x + y * y + d[2] * d[2]);
    if(r == 0) {return 0;}
    double z = d[2] / r, ax = fabs(x), ay = fabs(y);
    if(ax > 1e-100 && ay > 1e-100 && ax < 1e100 && ay < 1e100 && fabs(z) <= 1.0)
    {
        int ip = treecol_hpx_ring_pix_checked(TREECOL_PIXELS_NSIDE, z, treecol_hpx_tt_approx(x, y));
        if(ip >= 0) {return ip;}
    }
    double phi = atan2(y, x); if(phi < 0) {phi += 2.0 * M_PI;}
    return treecol_hpx_ring_pix(TREECOL_PIXELS_NSIDE, z, phi / (0.5 * M_PI));
}

/* one accepted source (leaf or node) at distance r inside TreeColShieldingLength: its dust-weighted mass spread over the pixel of its mass
   centre; 1/r^2 softened with the gravity kernel of size h (the larger of the pair's), without the short-range truncation */
KOKKOS_INLINE_FUNCTION void treecol_pixels_accumulate(double *column, const Vec3<double> &dr, double r, double h, double dustmass)
{
    if(!(dustmass > 0) || !(r > 0)) {return;}
    if(All.TreeColShieldingLength > 0 && r * All.cf_atime >= All.TreeColShieldingLength) {return;}
    const double h_inv = (r < h) ? 1.0 / h : 0;
    const double w = (r < h) ? r * kernel_gravity(r * h_inv, h_inv, h_inv * h_inv * h_inv, 1) : 1.0 / (r * r);
    column[treecol_hpx_pixel(dr)] += dustmass * w * (TREECOL_PIXELS_N / (4.0 * M_PI));
}

#endif
#endif
