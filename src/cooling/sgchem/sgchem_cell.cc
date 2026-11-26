/* C++ implementation: Ulrich Steinwandel (uli@mpa-garching.mpg.de).
   Based on the SGChem Fortran networks by Simon Glover (GNU GPL, as distributed in Arepo). */
/* SGChem in GIZMO, host side: the per-cell quantities other modules read on the host (snapshot fields, start-up state, the
   recent-SFR field), through the same per-cell functions the cooling kernel uses (sgchem_functions.h). */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "../../declarations/allvars.h"
#include "../cooling.h"
#include "../../core/proto.h"
#include "../../gravity/gravtree_treecol_pixels.h"
#ifdef COSMIC_RAY_FLUID
#include "../../eos/cosmic_ray_fluid/cosmic_ray_functions.h"
#endif
#include "sgchem_functions.h"

#ifdef SGCHEM

/* cosmic-ray ionisation rate per H [s^-1] of cell i under the field G0 [Habing] */
double sgchem_cr_ion_rate(int i, double G0) {return sgchem_cr_ion_rate_of(P, CellP, i, G0);}

#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES
struct ChemFUVField sgchem_treecol_field(int i, double *fac_uv) {return sgchem_treecol_field_of(CellP, i, fac_uv);}
#endif

#ifdef OUTPUT_SGCHEM_RADIATION_FIELDS
/* snapshot value of a radiation block: cells from the pixel fields of the last walk, nothing stored for it but the shielding
   factor of the last solve; stars log10 [erg/s] (-100 when dark) */
double sgchem_radiation_field_for_snapshot(int i, int blocknr)
{
    if(blocknr == IO_SINGLE_STAR_LOG_LYMAN_Q) {double q = single_star_ionizing_photon_rate(i); return (q > 0) ? log10(q) : -100.0;} /* log10 photons/s */
    if(blocknr == IO_SINGLE_STAR_LOG_UV_LUM || blocknr == IO_SINGLE_STAR_LOG_LW_LUM)
    {
        double L[SINGLE_STAR_NBANDS], L_bol;
        if(!single_star_band_luminosities_cgs(i, L, &L_bol)) {return -100.0;}
        double l = (blocknr == IO_SINGLE_STAR_LOG_LW_LUM) ? L[SINGLE_STAR_BAND_LW] : L[SINGLE_STAR_BAND_PE] + L[SINGLE_STAR_BAND_68];
        return (l > 0) ? log10(l) : -100.0;
    }
    double fac[NPIX]; struct ChemFUVField f = sgchem_treecol_field(i, fac);
    switch(blocknr)
    {
        case IO_SGCHEM_G0_FUV: return f.G0;
        case IO_SGCHEM_G0_LW: return f.G0_LW;
        case IO_SGCHEM_G0_FUV_ATTEN: return f.G0 * CellP[i].ShieldFacDust;
        case IO_SGCHEM_SHIELDFAC_DUST: return CellP[i].ShieldFacDust;
        case IO_SGCHEM_G0_NUV: return CellP[i].TreeColEgyNUV / HABING_EGY_DENSITY_6_13P6EV_CGS;
        case IO_SGCHEM_G0_OPT: return CellP[i].TreeColEgyOPT / HABING_EGY_DENSITY_6_13P6EV_CGS;
        case IO_SGCHEM_CR_ZETA: return sgchem_cr_ion_rate(i, f.G0);
        default: return 0;
    }
}
#endif

#ifdef ISRF_AND_CR_RATE_SCALE_WITH_RECENT_SFR
double sgchem_recent_sfr_g0(void) {return sgchem_recent_sfr_g0_of();}
#endif

#ifdef SGCHEM_TEMPERATURE_FROM_CHEMISTRY_AT_SNAPSHOT_RESTART
/* gas temperature [K] from the cell's energy and abundances, no solve: a snapshot carries no Temp, and the first force pass reads it */
double sgchem_startup_temperature(int i)
{
    double rho = CellP[i].Density * All.cf_a3inv, energy = DMAX(rho * CellP[i].InternalEnergy, rho * All.MinEgySpec);
    rho *= UNIT_DENSITY_IN_CGS; energy *= UNIT_ENERGY_IN_CGS / pow(UNIT_LENGTH_IN_CGS, 3);
    double ab[TRAC_NUM]; for(int k = 0; k < TRAC_NUM; k++) {ab[k] = CellP[i].TracAbund[k];}
    double yn = rho / ((1.0 + 4.0 * ABHE) * PROTONMASS_CGS), temp;
#if CHEMISTRYNETWORK == 18
    temp = chem_cxx_net18_temp(ab, energy, yn, chem_cxx_abhe_default());
#else
    struct ChemInputs in = {}; sgchem_gas_abundances(P, CellP, i, &in); in.abundD = All.SGChemDeuteriumAbundance;
    temp = chem_cxx_calc_temp(sgchem_device_data(), ab[IH2], chem_cxx_abhe_default(), energy / (BOLTZMANN_CGS * (1.0 + ABHE - ab[IH2] + sgchem_temperature_electrons(ab, &in)) * yn));
#endif
    if(temp < All.MinGasTemp && temp > 0) {temp = All.MinGasTemp;}
    return temp;
}
#endif

/* electrons per H from the cell's current abundances: the state the first force pass reads, before any solve */
double sgchem_startup_electrons(int i)
{
    struct ChemInputs in; memset(&in, 0, sizeof(in));
    sgchem_gas_abundances(P, CellP, i, &in); in.abundD = All.SGChemDeuteriumAbundance;
    double ab[TRAC_NUM]; for(int k = 0; k < TRAC_NUM; k++) {ab[k] = CellP[i].TracAbund[k];}
#if CHEMISTRYNETWORK == 20
    return ab[IHP]; /* its electrons come from the last solve */
#else
    return sgchem_electrons(ab, &in);
#endif
}

#endif /* SGCHEM */
