/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* SGChem and the moment solver (GALSF_SINGLE_STARS_RT_TABLE_BANDS), host side: the start-up H2 cross-section ratio and the
   host callers' entries; the per-cell functions the cooling kernel uses are in sgchem_functions.h. */
#include <math.h>
#include "../../declarations/allvars.h"
#include "../../core/proto.h"
#include "../cooling.h"
#include "../../gravity/gravtree_treecol_pixels.h"
#include "sgchem_functions.h"

#if defined(SGCHEM) && defined(RADTRANSFER)

#ifdef RT_CHEM_PHOTOION
static double sgchem_rt_r_h2 = 0; /* sigma_H2 per molecule / sigma_HI per atom over the ionising bins (network 5) */
double sgchem_rt_h2_ratio(void) {return sgchem_rt_r_h2;}

/* photon cross-sections as Arepo MRT H2_ionization_crosssection (15.2 eV threshold) and rt_chem.cc */
static double sgchem_rt_sigma_h2(double e)
{
    static const double Epw[12] = {15.20, 15.45, 15.70, 15.95, 16.20, 16.40, 16.65, 16.85, 17.00, 17.20, 17.65, 18.10};
    static const double Spw[11] = {0.09e-18, 1.15e-18, 3.0e-18, 5.0e-18, 6.75e-18, 8.0e-18, 9.0e-18, 9.5e-18, 9.8e-18, 10.1e-18, 9.8e-18};
    if(e < 15.2) {return 0;}
    if(e < 18.1) {for(int k = 0; k < 11; k++) {if(e < Epw[k+1]) {return Spw[k];}}}
    return 9.75e-18 * pow(18.1 / e, 3);
}

#ifdef RT_CHEM_PHOTOION_HE
#define SGCHEM_RT_H0_TOP_EV 24.6 /* rt_chem.cc nu_vec */
#else
#define SGCHEM_RT_H0_TOP_EV 500.
#endif
/* r over the H0 bin's photons of the 4e4 K blackbody (rt_get_sigma); serial, once */
void sgchem_rt_init(void)
{
#if CHEMISTRYNETWORK == 5
    double s1 = 0, s2 = 0, kT = 4.0e4 * BOLTZMANN_CGS / ELECTRONVOLT_IN_ERGS, de = (SGCHEM_RT_H0_TOP_EV - 13.6) / 19999.;
    for(int j = 1; j < 20000; j++) {
        double e = 13.6 + j * de, x = e / kT, w = (x < 500.) ? e * e / expm1(x) : 0, f = sqrt(e / 13.6 - 1.);
        s1 += w * 6.3e-18 * pow(13.6 / e, 4) * exp(4. - 4. * atan(f) / f) / (1. - exp(-2. * M_PI / f));
        s2 += w * sgchem_rt_sigma_h2(e);
    }
    sgchem_rt_r_h2 = s2 / s1;
    if(ThisTask == 0) {printf("SGCHEM: ionising photons on H2, sigma_H2 / sigma_HI = %.3f\n", sgchem_rt_r_h2);}
#endif
}

/* the host's entry (start-up state of the absorbers) */
void sgchem_rt_absorbers(int i, const double *ab)
{
    MyFloat a[TRAC_NUM]; for(int k = 0; k < TRAC_NUM; k++) {a[k] = ab[k];}
    struct SGChemDeviceData sg = {}; sg.rt_r_h2 = sgchem_rt_r_h2;
    sgchem_rt_absorbers_of(&sg, CellP, i, a);
}
#endif /* RT_CHEM_PHOTOION */

#endif /* SGCHEM && RADTRANSFER */
