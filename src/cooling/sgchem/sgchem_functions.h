/* C++ implementation: Ulrich Steinwandel (uli@mpa-garching.mpg.de).
   Based on the SGChem Fortran networks by Simon Glover (GNU GPL, as distributed in Arepo). */
/* SGChem in GIZMO, per cell: one gas cell over one cooling step (inputs from the cell, the BDF solve, state back) and
   the DoCooling branch. Host and device: everything a cell call needs is the cell, All, the read-only SGChemDeviceData
   (tables and the init-time cell template, in memory the device reads) and the caller's report slot; nothing global is
   written. Include after allvars.h. */
#ifndef SGCHEM_FUNCTIONS_H
#define SGCHEM_FUNCTIONS_H
#ifdef SGCHEM

#include "sgchem_config.h"
#include "chem_interface.h"
#include "sgchem_network.h"
#include "sgchem_dust_to_gas.h"
#include "sgchem_hminus_bands.h"
#include "../../gravity/gravtree_treecol_pixels.h"
#include "cxx/chem_driver_functions.h"
#ifdef RADTRANSFER
#include "../../radiation/rt_functions.h"
#endif
#ifdef SGCHEM_UVB_TREECOL_SHIELDING
#include "sgchem_uvb_shield.h"
#endif
#if CHEMISTRYNETWORK == 18
#include "cxx/chem_net18_layout.h"
#endif

/* read-only chemistry state, built once at start-up in Kokkos shared memory (chem_gizmo_backend.cc) */
struct SGChemDeviceData {
    ChemTables tab;   /* pointers into the shared-memory table storage */
    ChemCell tmpl;    /* init-time constants of every cell; tmpl.tab points at tab */
    double rt_r_h2;   /* RADTRANSFER + RT_CHEM_PHOTOION, network 5: sigma_H2 per molecule / sigma_HI per atom over the ionising bins */
    double hm_band_mean[3];   /* SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS: H- band means (sgchem_hminus_band_means) */
};
const struct SGChemDeviceData *sgchem_device_data(void);   /* host: the start-up copy (chem_gizmo_backend.cc) */
const double *sgchem_shared_window_base(void);
const double *sgchem_device_table_base(void);
void chem_cxx_tables_init(const struct ChemInitParams *p);
void sgchem_tables_free(void);

/* What one cell's cooling books on the host after the kernel (CoolingSlotReport, cooling.h): energy-trace channels,
   ledger rows, solver counts and the failure code; folded in slot order by the cooling loop. */
KOKKOS_INLINE_FUNCTION void sgchem_report_estep(struct CoolingSlotReport *rep, int ch, double x)
{
#ifdef OUTPUT_ENERGY_STEP_TRACE
    if(rep->n_estep < COOLING_REPORT_MAX_BOOKINGS) {rep->estep_ch[rep->n_estep] = ch; rep->estep_val[rep->n_estep] = x; rep->n_estep++;} else {rep->overflow = 1;}
#else
    (void)rep; (void)ch; (void)x;
#endif
}
KOKKOS_INLINE_FUNCTION void sgchem_report_ledger(struct CoolingSlotReport *rep, int row, double x)
{
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
    if(rep->n_ledger < COOLING_REPORT_MAX_BOOKINGS) {rep->ledger_row[rep->n_ledger] = row; rep->ledger_val[rep->n_ledger] = x; rep->n_ledger++;} else {rep->overflow = 1;}
#else
    (void)rep; (void)row; (void)x;
#endif
}

/* ---- the chemistry backend for one cell (ChemInputs -> ChemCell -> solve -> ChemOutputs) ---- */

/* coolinmo: abhe = ABHE stores a default-REAL literal; X_H_chem = 1d0/(1d0+4d0*ABHE) */
KOKKOS_INLINE_FUNCTION double chem_cxx_abhe_default(void) { return (double)(float)ABHE; }
KOKKOS_INLINE_FUNCTION double chem_cxx_xh_default(void) { return 1.0 / (1.0 + 4.0 * chem_cxx_abhe_default()); }

KOKKOS_INLINE_FUNCTION double chem_cxx_calc_temp(const struct SGChemDeviceData *sg, double abh2, double abhe, double ekn)
{
#if CHEMISTRYNETWORK == 20
    (void)sg; (void)abh2; (void)abhe;
    return ekn / 1.5;   // gamma = 5/3; the solve recomputes T with the equilibrium x_e
#else
    double temp, gamma;
    cxx_lookup_temp_gamma(abh2, abhe, ekn, &temp, &gamma, sg->tab);
    return temp;
#endif
}

/* ChemInputs -> ChemCell (same fields and guards as chem_commit_to_fortran), then calc_photo */
KOKKOS_INLINE_FUNCTION void chem_cxx_begin_cell(const struct SGChemDeviceData *sg, ChemCell &c, const struct ChemInputs *in, double temp, double abh2, double abhd, double abco)
{
    c = sg->tmpl;
    c.yn = in->rpar[0]; c.dl = in->rpar[1]; c.divv = in->rpar[2];
    c.redshift = in->redshift;
    c.abundc = in->abundc; c.abundo = in->abundo; c.abundsi = in->abundsi;
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    c.abundN = in->abundN;
#ifdef WSS_CIE_COOL
    for (int k = 0; k < 12; k++) c.Zmass[k] = in->Zmass[k];
#endif
#endif
    c.abundD = in->abundD; c.abundM = in->abundM;
    c.G0 = in->G0; c.G0_LW = in->G0_LW;
#ifdef SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS
    c.hm_detach_stellar = in->hm_detach_stellar; c.G0_hm_isrf = in->G0_hm_isrf;
#endif
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) || defined(GHOSDT_G0_CR) || defined(RADTRANSFER) || defined(SGCHEM_CELL_GRAIN_HEATING_FIELD)
    c.G0_dust = in->G0_dust;
#endif
    c.cosmic_ray_ion_rate = in->cosmic_ray_ion_rate;
#if defined(COSMIC_RAY_FLUID)
    c.cr_energy_density = in->cr_energy_density;
#endif
    c.rt_phot_HI = in->rt_phot_HI; c.rt_phot_HeI = in->rt_phot_HeI; c.rt_phot_HeII = in->rt_phot_HeII;
    c.rt_heat_HI = in->rt_heat_HI; c.rt_heat_HeI = in->rt_heat_HeI; c.rt_heat_HeII = in->rt_heat_HeII;
    c.rt_phot_H2 = in->rt_phot_H2; c.rt_heat_H2 = in->rt_heat_H2;
    c.dust_to_gas_ratio = in->dust_to_gas_ratio;
    c.tdust = in->tdust;
    c.id_current = in->id_current;
    c.irad_heat = in->irad_heat;
#ifdef GALSF_SGCHEM_VARIABLE_XH_AND_ABHE
    c.abhe = in->abhe;
#endif
#if defined(RT_TREECOL_DUST_WEIGHTED) || defined(RT_TREECOL_H2_CO)
    for (int k = 0; k < NPIX; k++) c.col_tot[k] = in->column_density_projection[k];
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) || defined(RT_TREECOL_STELLAR_PIXELS_PREATTENUATED)
    for (int k = 0; k < NPIX; k++) c.fac_uv[k] = in->fac_uv[k];
#endif
#endif
#ifdef RT_TREECOL_STELLAR_PIXELS_PREATTENUATED
    for (int k = 0; k < NPIX; k++) c.pix_att[k] = in->pix_att[k];
    c.NH_cell = in->NH_cell;
#endif
#ifdef RT_TREECOL_H2_CO
    for (int k = 0; k < NPIX; k++) { c.col_h2[k] = in->column_density_projection_h2[k]; c.col_co[k] = in->column_density_projection_co[k]; }
#endif
#if CHEMISTRYNETWORK == 18
    {
        const double pool[N18_NEL] = {1.0, c.abhe, in->abundc, in->abundN, in->abundo, in->abundNe, in->abundMg, in->abundsi, in->abundS, in->abundFe};
        for (int e = 0; e < N18_NEL; e++) c.n18_pool[e] = (pool[e] > 0.0) ? pool[e] : 0.0;
        if (in->n18_uvb) c.n18_flags |= N18_UVB;
    }
#endif
#if CHEMISTRYNETWORK == 20
    c.Zg = c.abundo / 3.2e-4;
    c.dvdr = in->dvdr_cgs;
    c.n20_tbb = (6.0 > 2.73 * (1.0 + c.redshift)) ? 6.0 : 2.73 * (1.0 + c.redshift);
#endif
    cxx_calc_photo(temp, abh2, abhd, abco, c);
}

/* the solve; returns 0 or the driver's failure code (the caller stops the run on a nonzero one) */
KOKKOS_INLINE_FUNCTION int chem_cxx_evolve_cell(ChemCell &c, double timestep, double dl, double yn, double divv, double *energy, double *abundances)
{
    c.heat_unreported = 0.0; // only networks with such terms set it
    return cxx_evolve_abundances(timestep, dl, yn, divv, energy, abundances, c);
}

/* rates of the cell's solve; a cell without one (photoionised) has run begin_cell only and zeroes its cooling rates */
KOKKOS_INLINE_FUNCTION void chem_cxx_read_outputs(const ChemCell &c, struct ChemOutputs *out)
{
    out->tdust = c.tdust;
    out->cr_ion_heat = c.cr_ion_heat_int;
    out->heat_unreported = c.heat_unreported;
    out->id_diff = c.id_diff; out->id_gross = c.id_gross; out->id_n = (double)c.id_n;
    for (int k = 0; k < 28; k++) out->lambda[k] = c.lambda[k];
    for (int k = 0; k < NRATES_CHEM; k++) out->lambda_chem[k] = c.lambda_chem[k];
#ifdef OUTPUT_SHIELD_FAC
    out->fac_shield_h2 = c.fac_shield_h2;
    out->fac_shield_dust = c.fac_shield_dust;
#endif
#ifdef OUTPUT_CHEM_PHOTORATES
    out->photorates[0] = c.phrates[0] * c.fac_shield_h2;
    out->photorates[1] = c.phrates[9];
    out->photorates[2] = c.G_dust;
    out->photorates[3] = c.G0_dust * c.chi_isrf / 1.7;
    out->photorates[4] = c.fac_shield_h2;
    out->photorates[5] = c.fshield_CO;
#endif
}

#if CHEMISTRYNETWORK == 20
/* final temperature and equilibrium CO of the (evolved or forced) state of the cell; 0 ok, 4 if the state has no solution */
KOKKOS_INLINE_FUNCTION int chem_cxx_net20_finish(ChemCell &c, double *abundances, double energy, double *temp)
{
    N20State s;
    if (n20_solve_state(abundances[C20_IH2], abundances[C20_IHP], energy, c, s)) {return 4;}
    abundances[ICO] = s.xCO;
    *temp = s.T;
    return 0;
}
#endif

#if CHEMISTRYNETWORK == 18
KOKKOS_INLINE_FUNCTION double chem_cxx_net18_temp(const double *abundances, double energy, double yn, double abhe)
{
    return energy / (1.5 * 1.380649E-16 * yn * n18_particles_trac(abundances, abhe));
}
#endif

/* ---- inputs of a cell ---- */

/* element pools per H from the FIRE-3 metal slots (0 Z, 1 He, 2 C, 3 N, 4 O, 5 Ne, 6 Mg, 7 Si, 8 S, 9 Ca, 10 Fe) */
KOKKOS_INLINE_FUNCTION void sgchem_gas_abundances(const struct particle_data *pp, const struct gas_cell_data *cell, int i, struct ChemInputs *in)
{
    const MyFloat *Z = pp[i].Metallicity;
    double X_H = 1.0 / (1.0 + 4.0 * ABHE); /* the H reference of yn below */
#ifdef GALSF_ISMDUSTCHEM_MODEL
    const MyDouble *D = cell[i].ISMDustChem_Dust_Metal; /* gas phase = metals minus the live dust */
    in->abundc  = DMAX(Z[2] - D[2], 0) / 12.0 / X_H;
    in->abundo  = DMAX(Z[4] - D[4], 0) / 16.0 / X_H;
    in->abundsi = DMAX(Z[7] - D[7], 0) / 28.0 / X_H;
#else
    (void)cell;
    double g_dep = DMAX(All.SGChemDustToGasRatio, 0);
    in->abundc  = (1 - DMIN(SGCHEM_DEPL_C  * g_dep, SGCHEM_DEPL_MAX)) * (Z[2] / 12.0) / X_H;
    in->abundo  = (1 - DMIN(SGCHEM_DEPL_O  * g_dep, SGCHEM_DEPL_MAX)) * (Z[4] / 16.0) / X_H;
    in->abundsi = (1 - DMIN(SGCHEM_DEPL_SI * g_dep, SGCHEM_DEPL_MAX)) * (Z[7] / 28.0) / X_H;
#endif
    in->abundN  = (Z[3] / 14.0) / X_H;
#if CHEMISTRYNETWORK == 18
    in->abundNe = (Z[5] / 20.0) / X_H; in->abundS = (Z[8] / 32.0) / X_H;
#ifdef GALSF_ISMDUSTCHEM_MODEL
    in->abundMg = DMAX(Z[6] - D[6], 0) / 24.0 / X_H; in->abundFe = DMAX(Z[10] - D[10], 0) / 56.0 / X_H;
#else
    in->abundMg = (Z[6] / 24.0) / X_H; in->abundFe = (Z[10] / 56.0) / X_H;
#endif
#endif
    double zm[12] = {Z[1], Z[2], Z[6], Z[4], Z[10], Z[7], 1.0 - Z[0] - Z[1], Z[3], Z[5], Z[8], Z[9], 0.0}; /* He C Mg O Fe Si H N Ne S Ca Zn (Zn not tracked) */
    for(int k = 0; k < 12; k++) {in->Zmass[k] = zm[k];}
    double Zmax = 10.0 * SGCHEM_SOLAR_Z, Zcell = Z[0]; /* solver inputs capped at 10 Zsun (the certified domain); stored metals untouched */
    if(Zcell > Zmax) {
        double s = Zmax / Zcell;
        in->abundc *= s; in->abundo *= s; in->abundsi *= s; in->abundN *= s;
#if CHEMISTRYNETWORK == 18
        in->abundNe *= s; in->abundMg *= s; in->abundS *= s; in->abundFe *= s;
#endif
        for(int k = 1; k < 12; k++) {if(k != 6) {in->Zmass[k] *= s;}}
    }
    in->abundM = SGCHEM_ABUNDM_SOLAR * DMIN(Zcell, Zmax) / SGCHEM_SOLAR_Z;
#if CHEMISTRYNETWORK == 16
    in->abundM = in->abundsi; /* Gong+17: M is silicon */
#endif
}

#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
/* the gravity walk's pixel columns (dust-weighted, H2, CO) as chemistry inputs [cm^-2]; dust columns divided by the local
   dust-to-gas ratio (the chemistry multiplies it back), zero where there is no dust */
KOKKOS_INLINE_FUNCTION void sgchem_treecol_columns(const struct gas_cell_data *cell, int i, struct ChemInputs *in)
{
    double to_cgs = UNIT_DENSITY_IN_CGS * UNIT_LENGTH_IN_CGS * All.cf_a2inv; /* code surface density to g cm^-2 */
    for(int k = 0; k < NPIX; k++)
    {
        double col_dust = TREECOL_PIXELS_COLUMN(cell[i], TREECOL_PIXELS_DUST, k) * to_cgs / ((1.0 + 4.0 * ABHE) * PROTONMASS_CGS);
        in->column_density_projection[k] = (in->dust_to_gas_ratio > 1.0e-10) ? col_dust / in->dust_to_gas_ratio : 0;
        in->column_density_projection_h2[k] = TREECOL_PIXELS_COLUMN(cell[i], TREECOL_PIXELS_H2, k) * to_cgs / (2.0 * PROTONMASS_CGS);
        in->column_density_projection_co[k] = TREECOL_PIXELS_COLUMN(cell[i], TREECOL_PIXELS_CO, k) * to_cgs / (28.0 * PROTONMASS_CGS);
    }
}
#endif

#ifdef SGCHEM_UVB_TREECOL_SHIELDING
/* pixel mean of the UVB fractions; absorber columns = TreeCol gas column x this cell's neutral H, He0, He+ fractions */
KOKKOS_INLINE_FUNCTION void sgchem_uvb_treecol_shielding(const struct gas_cell_data *cell, int i, double f_gamma[3], double f_heat[3])
{
    const double h_per_mass = 1.0 / ((1.0 + 4.0 * ABHE) * PROTONMASS_CGS);
    double x_hep = 0, x_hepp = 0;
#if (IHEP != UNUSED)
    x_hep = cell[i].TracAbund[IHEP];
#endif
#if defined(IHEPP) && (IHEPP != UNUSED)
    x_hepp = cell[i].TracAbund[IHEPP];
#endif
    double x[3] = {DMAX(1.0 - cell[i].TracAbund[IHP], 0.0), DMAX(ABHE - x_hep - x_hepp, 0.0), DMAX(x_hep, 0.0)};
    for(int c = 0; c < 3; c++) {f_gamma[c] = f_heat[c] = 0;}
    for(int p = 0; p < TREECOL_PIXELS_N; p++) {
        double NH = TREECOL_PIXELS_COLUMN(cell[i], TREECOL_PIXELS_GAS, p) * UNIT_SURFDEN_IN_CGS * All.cf_a2inv * h_per_mass;
        double N[3] = {x[0] * NH, x[1] * NH, x[2] * NH}, fg[3], fq[3];
        sgchem_uvb_shield_factors(N, fg, fq);
        for(int c = 0; c < 3; c++) {f_gamma[c] += fg[c]; f_heat[c] += fq[c];}
    }
    for(int c = 0; c < 3; c++) {f_gamma[c] /= TREECOL_PIXELS_N; f_heat[c] /= TREECOL_PIXELS_N;}
}
#endif

#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES
/* the chemistry reads the stars' 3.444-6 eV and optical light (grain heating, H- photodetachment) with radiation pressure or
   SGCHEM_NUV_OPTICAL_FROM_STELLAR_BANDS, as stella_dev with its NUV and optical tree bands; otherwise grain heating takes the
   ISRF shape of the 6-13.6 eV field and the H- rate has no stellar NUV or optical light */
#if defined(GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS) || defined(SGCHEM_NUV_OPTICAL_FROM_STELLAR_BANDS)
#define SGCHEM_HAS_STELLAR_NUV_OPTICAL 1
#else
#define SGCHEM_HAS_STELLAR_NUV_OPTICAL 0
#endif
/* the unattenuated stellar field of cell i from the gravity walk: each 6-13.6 eV pixel floored at
   SGCHEM_G0_FLOOR_HABING / NPIX, the pixel weights fac_uv, G0 / G0_LW / band-resolved G0_dust */
KOKKOS_INLINE_FUNCTION struct ChemFUVField sgchem_treecol_field_of(const struct gas_cell_data *cell, int i, double *fac_uv)
{
    double floor_pix = SGCHEM_G0_FLOOR_HABING / NPIX * HABING_EGY_DENSITY_6_13P6EV_CGS, u_uv = 0, u_pix[NPIX];
    for(int k = 0; k < NPIX; k++) {u_pix[k] = DMAX(TREECOL_PIXELS_EGY_UV(cell[i], k), floor_pix); u_uv += u_pix[k];}
    for(int k = 0; k < NPIX; k++) {fac_uv[k] = (u_uv > 0) ? u_pix[k] / u_uv : 1.0 / NPIX;}
    return chem_fuv_field_from_band_energy(u_uv, HABING_EGY_DENSITY_6_13P6EV_CGS, cell[i].TreeColEgyLW, cell[i].TreeColEgyNUV,
                                           cell[i].TreeColEgyOPT, SGCHEM_HAS_STELLAR_NUV_OPTICAL, SGCHEM_HAS_STELLAR_NUV_OPTICAL, SGCHEM_G0_FLOOR_HABING);
}
struct ChemFUVField sgchem_treecol_field(int i, double *fac_uv); /* host: cell i of CellP (sgchem_cell.cc) */
#endif

#ifdef ISRF_AND_CR_RATE_SCALE_WITH_RECENT_SFR
/* Hu et al. 2021 Sec. 2.2: u_UV = (Sigma_SFR / Sigma_SFR,0) u_UV,0 with the star formation rate of the last 30 Myr over the x-y
   area of the (non-comoving) box; G0 = G0_LW = G0_dust [Habing], floored */
#define HU21_SIGMA_SFR0 2.4e-3 /* Msun yr^-1 kpc^-2, solar neighbourhood (Fuchs et al. 2009) */
#define HU21_U_UV0 8.94e-14    /* erg cm^-3, Draine field */
KOKKOS_INLINE_FUNCTION double sgchem_recent_sfr_g0_of(void)
{
    double sigma_sfr = All.FactorG0 * All.Mgas0 * UNIT_MASS_IN_SOLAR / 4.0e9 / ((boxSize_X * UNIT_LENGTH_IN_KPC) * (boxSize_Y * UNIT_LENGTH_IN_KPC));
    return DMAX(sigma_sfr / HU21_SIGMA_SFR0 * HU21_U_UV0 / HABING_EGY_DENSITY_6_13P6EV_CGS, SGCHEM_G0_FLOOR_HABING);
}
#endif

#if defined(COSMIC_RAY_FLUID) || defined(CR_BACKGROUND_IONRATE_ATTENUATED)
/* the part of the ionisation rate per H [s^-1] from radioactive decay, not from cosmic rays: the terms of Get_CosmicRayIonizationRate_cgs */
KOKKOS_INLINE_FUNCTION double sgchem_radioactive_ion_rate(const struct particle_data *pp, int i)
{
    double zeta = 0;
#ifdef METALS
    zeta += 1.e-21 * pp[i].Metallicity[0] / All.SolarAbundances[0];
#if (NUM_METAL_SPECIES_BASE > 10) && (defined(COSMIC_RAY_FLUID) || defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)) /* short-lived radioisotopes scaled to Fe: always with the CR fluid (its share of Get_CosmicRayIonizationRate_cgs), with the attenuated background only for the 27-element metals */
    zeta += 1.e-19 * pp[i].Metallicity[10] / All.SolarAbundances[10];
#endif
#endif
    return zeta;
}
#endif

/* cosmic-ray ionisation rate per H [s^-1] of cell i under the field G0 [Habing] */
KOKKOS_INLINE_FUNCTION double sgchem_cr_ion_rate_of(struct particle_data *pp, struct gas_cell_data *cell, int i, double G0)
{
    (void)pp; (void)cell; (void)i; (void)G0;
#ifdef COSMIC_RAY_FLUID
    return Get_CosmicRayIonizationRate_cgs(i, pp, cell); /* the rate from the CR fluid (Cummings+16), radioactive terms included */
#endif
#ifdef SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR
    if(!All.StarFormationHasSetIn) {return 0;} /* no cosmic rays before the first star: exactly zero, not the lower limit of the scaled rate */
#endif
    double zeta = All.SGChemCosmicRayIonRate;
#if defined(CR_SCALE_WITH_G0) && defined(ISRF_AND_CR_RATE_SCALE_WITH_RECENT_SFR)
    zeta *= G0 * HABING_EGY_DENSITY_6_13P6EV_CGS / HU21_U_UV0; /* follows the field, its floor included */
#elif defined(CR_SCALE_WITH_G0)
    zeta = DMAX(1e-21, DMIN(2e-16, (G0 / 1.7) * zeta)); /* with the stars' field */
#endif
#ifdef CR_BACKGROUND_IONRATE_ATTENUATED
    zeta = All.SGChemCosmicRayIonRate * cell[i].TreeColCRAttenuation + sgchem_radioactive_ion_rate(pp, i); /* replaces the scaling; the decay terms are not shielded */
#endif
    return zeta;
}

#ifdef COSMIC_RAY_FLUID
/* the solve's CR ionisation heating de_heat [code energy], minus the radioactive share of zeta (those terms), comes out of
   the CR energy of cell i, capped at it */
KOKKOS_INLINE_FUNCTION void sgchem_cr_ionisation_from_fluid(struct particle_data *pp, struct gas_cell_data *cell, int i, const struct ChemInputs *in, double de_heat, struct CoolingSlotReport *rep)
{
    double zeta_radio = sgchem_radioactive_ion_rate(pp, i);
    double f_cr = (in->cosmic_ray_ion_rate > 0) ? DMIN(DMAX(1. - zeta_radio / in->cosmic_ray_ion_rate, 0.), 1.) : 0;
    double de = f_cr * DMAX(de_heat, 0), ecr = 0;
    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {ecr += cell[i].CosmicRayEnergy[k];}
    if(!(de > 0 && ecr > 0)) {return;}
    if(de > ecr) {rep->cr_capped = 1; rep->cr_capped_de = de; rep->cr_capped_ecr = ecr; de = ecr;} /* the host prints the first case */
    double q = 1. - de / ecr;
    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {cell[i].CosmicRayEnergy[k] *= q; cell[i].CosmicRayEnergyPred[k] *= q; cell[i].CosmicRayFlux[k] *= q; cell[i].CosmicRayFluxPred[k] *= q;}
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
    sgchem_report_ledger(rep, LEDGER_E_CR_IONISATION_FROM_FLUID, de); sgchem_report_ledger(rep, LEDGER_E_CHEM_CR_IONISATION, DMAX(de_heat, 0));
#endif
}
#endif

#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS_RADIAL_SHELLS_PHOTOION
/* rates from the swept fluxes: sigma_HI F per atom, with the excess over threshold as heat; a cell thick to ionising photons
   takes only those entering it, (1 - e^-tau) / tau (Abel & Wandelt 99): the tree has no source depletion, so without the
   limiter an over-ionised front cell strips its own shielding and the front runs away */
KOKKOS_INLINE_FUNCTION void sgchem_treecol_photoion_rates(const struct particle_data *pp, const struct gas_cell_data *cell, int i, struct ChemInputs *in, double rho_cgs)
{
    const double n_h = HYDROGEN_MASSFRAC * rho_cgs / PROTONMASS_CGS, l_cell = pow(pp[i].Mass * UNIT_MASS_IN_CGS / rho_cgs, 1.0 / 3.0);
#ifdef TREECOL_SHELLS_ION_HELIUM
    const MyFloat *ab = cell[i].TracAbund; const float *ph = cell[i].TreeRayIonPhotonFlux, *en = cell[i].TreeRayIonEnergyFlux;
    const double n_hi = DMAX(0.0, 1.0 - ab[IHP]) * n_h, n_hei = DMAX(0.0, ABHE - ab[IHEP] - ab[IHEPP]) * n_h, E_H = 13.6 * ELECTRONVOLT_IN_ERGS, E_He = 24.6 * ELECTRONVOLT_IN_ERGS;
    const double t0 = TREECOL_SHELLS_SIGMA_HI_B0 * n_hi * l_cell, t1 = (TREECOL_SHELLS_SIGMA_HI_B1 * n_hi + TREECOL_SHELLS_SIGMA_HEI_B1 * n_hei) * l_cell;
    const double f0 = (t0 > 1.0e-8) ? (1.0 - exp(-t0)) / t0 : 1.0, f1 = (t1 > 1.0e-8) ? (1.0 - exp(-t1)) / t1 : 1.0;
    in->rt_phot_HI = TREECOL_SHELLS_SIGMA_HI_B0 * f0 * ph[0] + TREECOL_SHELLS_SIGMA_HI_B1 * f1 * ph[1];
    in->rt_heat_HI = TREECOL_SHELLS_SIGMA_HI_B0 * f0 * DMAX(en[0] - E_H * ph[0], 0.0) + TREECOL_SHELLS_SIGMA_HI_B1 * f1 * DMAX(en[1] - E_H * ph[1], 0.0);
    in->rt_phot_HeI = TREECOL_SHELLS_SIGMA_HEI_B1 * f1 * ph[1]; in->rt_heat_HeI = TREECOL_SHELLS_SIGMA_HEI_B1 * f1 * DMAX(en[1] - E_He * ph[1], 0.0);
#else
    const double F_ph = cell[i].TreeRayIonPhotonFlux[0], F_en = cell[i].TreeRayIonEnergyFlux[0], sig = TREECOL_SHELLS_SIGMA_HI, x_h2 = cell[i].TracAbund[IH2];
    if(F_ph <= 0) {return;}
    const double n_abs = (DMAX(0.0, 1.0 - cell[i].TracAbund[IHP] - 2.0 * x_h2) + TREECOL_SHELLS_H2_PER_HI * x_h2) * n_h, tau = sig * n_abs * l_cell;
    const double f = sig * ((tau > 1.0e-8) ? (1.0 - exp(-tau)) / tau : 1.0);
    in->rt_phot_HI = f * F_ph; in->rt_heat_HI = f * DMAX(F_en - 13.6 * ELECTRONVOLT_IN_ERGS * F_ph, 0.0);
    in->rt_phot_H2 = TREECOL_SHELLS_H2_PER_HI * in->rt_phot_HI;
    in->rt_heat_H2 = TREECOL_SHELLS_H2_PER_HI * f * DMAX(F_en - 15.2 * ELECTRONVOLT_IN_ERGS * F_ph, 0.0);
#endif
}
#endif

#ifdef RADTRANSFER
/* SGChem reads the moment solver's bins (GALSF_RESOLVEDISM_RT_TABLE_BANDS): G0, G0_LW and G0_dust; the band law matches
   rt_kappa, so the transported field arrives attenuated */

/* energy density of bin k [erg/cm^3] */
KOKKOS_INLINE_FUNCTION double sgchem_rt_band_u_cgs(const struct particle_data *pp, const struct gas_cell_data *cell, int i, int k)
{return cell[i].Rad_E_gamma[k] * (cell[i].Density * All.cf_a3inv / pp[i].Mass) * UNIT_PRESSURE_IN_CGS;}

/* the stellar field of cell i, as sgchem_treecol_field with the bins in place of the pixels: the part along the M1 flux goes
   to the pixel facing the source, the rest is isotropic; pixels are floored at SGCHEM_G0_FLOOR_HABING / NPIX,
   only floor pixels take the dust column (pix_att) */
KOKKOS_INLINE_FUNCTION struct ChemFUVField sgchem_rt_field_of(const struct particle_data *pp, const struct gas_cell_data *cell, int i, double *fac_uv, double *pix_att)
{
    const int k_uv[2] = {RT_FREQ_BIN_NUV, RT_FREQ_BIN_PHOTOELECTRIC}; /* 6-8 and 8-13.6 eV; the Lyman-Werner bin lies inside the second */
    double u_uv = 0, E_uv = 0, f_beam = 0; int pix_src = 0; Vec3<double> F = {};
    for(int k = 0; k < 2; k++) {u_uv += sgchem_rt_band_u_cgs(pp, cell, i, k_uv[k]); E_uv += cell[i].Rad_E_gamma[k_uv[k]]; F += cell[i].Rad_Flux[k_uv[k]];}
    double F_mag = sqrt(F.norm_sq());
    if(F_mag > 0 && E_uv > 0) {
        f_beam = DMIN(1., F_mag / (C_LIGHT_CODE_REDUCED * E_uv));
        pix_src = treecol_hpx_pixel(F * (-1.)); /* radiation flows away from its source */
    }
    double g0 = u_uv / HABING_EGY_DENSITY_6_13P6EV_CGS, g0_lw = sgchem_rt_band_u_cgs(pp, cell, i, RT_FREQ_BIN_LYMAN_WERNER) / HABING_EGY_DENSITY_11P2_13P6EV_CGS;
    double bg = SGCHEM_G0_FLOOR_HABING, floor_pix = bg / NPIX, floor_lw = 0.1 * floor_pix * HABING_EGY_DENSITY_6_13P6EV_CGS / HABING_EGY_DENSITY_11P2_13P6EV_CGS;
    double g0_tot = 0, g0_lw_tot = 0, g_pix[NPIX];
    for(int k = 0; k < NPIX; k++) {
        double w = (1. - f_beam) / NPIX + ((k == pix_src) ? f_beam : 0.), s = g0 * w;
        pix_att[k] = (s < floor_pix) ? 1. : 0.;
        g_pix[k] = DMAX(s, floor_pix); g0_tot += g_pix[k];
        g0_lw_tot += DMAX(g0_lw * w, floor_lw);
    }
    for(int k = 0; k < NPIX; k++) {fac_uv[k] = (g0_tot > 0) ? g_pix[k] / g0_tot : 1. / NPIX;}
    struct ChemFUVField f = {g0_tot, g0_lw_tot, 0};
#ifdef RT_OPTICAL_NIR
    f.G0_dust = chem_grain_heating_g0(g0_tot, 0, sgchem_rt_band_u_cgs(pp, cell, i, RT_FREQ_BIN_OPTICAL_NIR), 0, 1, bg); /* 3.4-6 eV ISRF-shaped */
#else
    f.G0_dust = g0_tot; /* ISRF-shaped */
#endif
    return f;
}

#ifdef RT_CHEM_PHOTOION
/* rates per atom [1/s] and heating [erg/s per atom]: H and H2 from the H0 bin, HeI from He0, HeII from He1, heat = rate x
   (mean photon energy - threshold). With SGCHEM_RT_ABSORBERS_FOLLOW_THE_NETWORK every ionising bin counts, as CoolingRate */
KOKKOS_INLINE_FUNCTION double sgchem_rt_gamma(struct gas_cell_data *cell, int i, int k, double sigma) {return C_LIGHT_CGS / UNIT_LENGTH_IN_CGS * rt_ionizing_band_photon_number_density(i, k, cell) * sigma;}
KOKKOS_INLINE_FUNCTION void sgchem_rt_ionising_rates_of(const struct SGChemDeviceData *sg, struct gas_cell_data *cell, int i, struct ChemInputs *in)
{
    (void)sg;
#ifdef SGCHEM_RT_ABSORBERS_FOLLOW_THE_NETWORK
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
        if(!RT_BAND_IS_IONIZING(k)) {continue;}
        double g = sgchem_rt_gamma(cell, i, k, All.rt_ion_sigma_HI[k]);
        in->rt_phot_HI += g; in->rt_heat_HI += g * All.rt_ion_G_HI[k] * UNIT_ENERGY_IN_CGS;
#if CHEMISTRYNETWORK == 5
        in->rt_phot_H2 += sg->rt_r_h2 * g;
        in->rt_heat_H2 += sg->rt_r_h2 * g * DMAX(All.rt_nu_eff_eV[k] - 15.2, 0.) * ELECTRONVOLT_IN_ERGS;
#endif
#ifdef RT_CHEM_PHOTOION_HE
        double ge = sgchem_rt_gamma(cell, i, k, All.rt_ion_sigma_HeI[k]), gi = sgchem_rt_gamma(cell, i, k, All.rt_ion_sigma_HeII[k]);
        in->rt_phot_HeI += ge; in->rt_heat_HeI += ge * All.rt_ion_G_HeI[k] * UNIT_ENERGY_IN_CGS;
        in->rt_phot_HeII += gi; in->rt_heat_HeII += gi * All.rt_ion_G_HeII[k] * UNIT_ENERGY_IN_CGS;
#endif
    }
#else
    double g = sgchem_rt_gamma(cell, i, RT_FREQ_BIN_H0, All.rt_ion_sigma_HI[RT_FREQ_BIN_H0]), nu = All.rt_nu_eff_eV[RT_FREQ_BIN_H0];
    in->rt_phot_HI = g; in->rt_heat_HI = g * (nu - 13.6) * ELECTRONVOLT_IN_ERGS;
#if CHEMISTRYNETWORK == 5
    in->rt_phot_H2 = sg->rt_r_h2 * g; in->rt_heat_H2 = sg->rt_r_h2 * g * DMAX(nu - 15.2, 0.) * ELECTRONVOLT_IN_ERGS;
#endif
#ifdef RT_PHOTOION_MULTIFREQUENCY
    in->rt_phot_HeI = sgchem_rt_gamma(cell, i, RT_FREQ_BIN_He0, All.rt_ion_sigma_HeI[RT_FREQ_BIN_He0]);
    in->rt_heat_HeI = in->rt_phot_HeI * (All.rt_nu_eff_eV[RT_FREQ_BIN_He0] - 24.6) * ELECTRONVOLT_IN_ERGS;
    in->rt_phot_HeII = sgchem_rt_gamma(cell, i, RT_FREQ_BIN_He1, All.rt_ion_sigma_HeII[RT_FREQ_BIN_He1]);
    in->rt_heat_HeII = in->rt_phot_HeII * (All.rt_nu_eff_eV[RT_FREQ_BIN_He1] - 54.4) * ELECTRONVOLT_IN_ERGS;
#endif
#endif
}

/* what rt_kappa reads: atomic H. With SGCHEM_RT_ABSORBERS_FOLLOW_THE_NETWORK what the network consumes photons on:
   net 5 atomic H plus H2 by the same ratio as its rate and no He, net 17 its He */
KOKKOS_INLINE_FUNCTION void sgchem_rt_absorbers_of(const struct SGChemDeviceData *sg, struct gas_cell_data *cell, int i, const MyFloat *ab)
{
    (void)sg;
    double xHI = DMAX(0, 1. - 2. * ab[IH2] - ab[IHP]);
    cell[i].HII = ab[IHP];
    cell[i].HI = xHI;
#ifdef SGCHEM_RT_ABSORBERS_FOLLOW_THE_NETWORK
#if CHEMISTRYNETWORK == 5
    cell[i].HI = xHI + sg->rt_r_h2 * ab[IH2];
#ifdef RT_CHEM_PHOTOION_HE
    cell[i].HeI = cell[i].HeII = cell[i].HeIII = 0;
#endif
#elif defined(RT_CHEM_PHOTOION_HE)
    cell[i].HeII = ab[IHEP]; cell[i].HeIII = ab[IHEPP]; cell[i].HeI = DMAX(0, ABHE - ab[IHEP] - ab[IHEPP]);
#endif
#endif
}
#endif /* RT_CHEM_PHOTOION */

#ifdef RT_INFRARED
/* the gas's radiative losses of this step go to the infrared bin; the solver's balance sets the dust temperature. Gas-dust exchange
   (0) is in rt_ir_lambdadust, CR and photoelectric heating (10, 11) are no cooling */
KOKKOS_INLINE_FUNCTION void sgchem_rt_cooling_to_infrared_of(struct particle_data *pp, struct gas_cell_data *cell, int i, const double *lambda, double temp)
{
    double nH = cell[i].nHcgs(), L = 0;
    for(int k = 0; k < 28; k++) {if(k != 0 && k != 10 && k != 11 && isfinite(lambda[k])) {L += lambda[k];}}
    cell[i].Lambda_RadiativeCooling_toRHDBins[RT_FREQ_BIN_INFRARED] = L / (nH * nH);
    rt_ir_lambdadust(i, temp, pp, cell);
    cell[i].DustTemp = cell[i].Dust_Temperature;
}
#endif
#endif /* RADTRANSFER */

/* ---- one cell over one step ---- */

/* evolves cell i from specific energy u_code over dt_code [code units]; writes TracAbund, Temp, DustTemp, Ne; returns the
   new u. uvb: the UV background rates (gJH0, gJHe0, gJHep, epsH0, epsHe0, epsHep) of comoving runs. *skipped: no network ran. */
KOKKOS_INLINE_FUNCTION double sgchem_cell_step(const struct SGChemDeviceData *sg, const double *uvb_in, struct particle_data *pp, struct gas_cell_data *cell, int i,
                                               double u_code, double dt_code, int *skipped, struct CoolingSlotReport *rep)
{
    struct ChemInputs in = {};
    struct ChemOutputs out = {};
    ChemCell c;
    double rho = cell[i].Density * All.cf_a3inv, divv = 0;
    for(int k = 0; k < 3; k++) {divv += cell[i].Gradients.Velocity[k][k];}
    const double hf = All.ComovingIntegrationOn ? All.cf_hubble_a : 0; /* Hubble flow per axis */
    divv = divv * All.cf_a2inv + 3 * hf;
#if CHEMISTRYNETWORK == 20
    {double g = 0; for(int k = 0; k < 3; k++) {g += fabs(cell[i].Gradients.Velocity[k][k] * All.cf_a2inv + hf);} in.dvdr_cgs = g / 3.0 * UNIT_VEL_IN_CGS / UNIT_LENGTH_IN_CGS;}
#endif
    sgchem_gas_abundances(pp, cell, i, &in);
    in.abundD = All.SGChemDeuteriumAbundance;
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES
    struct ChemFUVField fuv = sgchem_treecol_field_of(cell, i, in.fac_uv); /* the stars' field from the gravity walk */
#ifdef RT_TREECOL_STELLAR_PIXELS_PREATTENUATED
    for(int k = 0; k < NPIX; k++) {in.pix_att[k] = (TREECOL_PIXELS_EGY_UV(cell[i], k) < SGCHEM_G0_FLOOR_HABING / NPIX * HABING_EGY_DENSITY_6_13P6EV_CGS) ? 1. : 0.;}
#endif
#elif defined(RADTRANSFER)
    struct ChemFUVField fuv = sgchem_rt_field_of(pp, cell, i, in.fac_uv, in.pix_att); /* the stars' field from the moment bins */
#elif defined(ISRF_AND_CR_RATE_SCALE_WITH_RECENT_SFR)
    struct ChemFUVField fuv; fuv.G0 = fuv.G0_LW = fuv.G0_dust = sgchem_recent_sfr_g0_of(); /* uniform, scaled with the recent SFR */
#else
    struct ChemFUVField fuv = sgchem_uniform_field(All.SGChemG0, All.SGChemG0_LW); /* uniform, unattenuated */
#endif
    double uvb[6] = {0, 0, 0, 0, 0, 0}; /* UV background (gJH0, gJHe0, gJHep, epsH0, epsHe0, epsHep), comoving runs only */
    if(All.ComovingIntegrationOn) {
        for(int k = 0; k < 6; k++) {uvb[k] = uvb_in[k];}
        double G0_uvb = uvb[0] / 2.29e-10, G0_old = fuv.G0; /* Gamma_HI as a Habing field; the LW share is 10 % */
        if(fuv.G0 < G0_uvb) {fuv.G0 = G0_uvb;}
        if(fuv.G0_LW < 0.1 * G0_uvb) {fuv.G0_LW = 0.1 * G0_uvb;}
        fuv.G0_dust += fuv.G0 - G0_old; /* a raise counts ISRF-shaped */
        in.redshift = 1. / All.Time - 1.;
    }
    in.G0 = fuv.G0; in.G0_LW = fuv.G0_LW; in.G0_dust = fuv.G0_dust;
#ifdef SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS
    { /* stellar 6-13.6 eV = pixel energy above the floor; NUV (3.444-6 eV) and optical (0.4133-3.444 eV) are stellar only */
        double floor_pix = SGCHEM_G0_FLOOR_HABING / NPIX * HABING_EGY_DENSITY_6_13P6EV_CGS, u_fuv_star = 0;
        for(int k = 0; k < NPIX; k++) {u_fuv_star += DMAX(TREECOL_PIXELS_EGY_UV(cell[i], k) - floor_pix, 0.);}
        in.hm_detach_stellar = sgchem_hminus_rate_from_bands(sg->hm_band_mean, SGCHEM_HAS_STELLAR_NUV_OPTICAL * cell[i].TreeColEgyOPT, SGCHEM_HAS_STELLAR_NUV_OPTICAL * cell[i].TreeColEgyNUV, u_fuv_star);
        in.G0_hm_isrf = DMAX(in.G0 - u_fuv_star / HABING_EGY_DENSITY_6_13P6EV_CGS, 0.);
    }
#endif
#if defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)
    sgchem_rt_ionising_rates_of(sg, cell, i, &in);
#endif
    in.cosmic_ray_ion_rate = sgchem_cr_ion_rate_of(pp, cell, i, fuv.G0);
#ifdef COSMIC_RAY_FLUID
    in.cr_energy_density = Get_CosmicRayEnergyDensity_cgs(i, pp, cell); /* hadronic and Coulomb heating by the CR fluid */
#endif
    in.id_current = (int) pp[i].ID;
    in.dust_to_gas_ratio = sgchem_cell_dust_to_gas_ratio(pp, cell, i);
#if CHEMISTRYNETWORK == 18 && !defined(GALSF_ISMDUSTCHEM_MODEL)
    {double yd = DMIN(DMAX(in.dust_to_gas_ratio, 0), 1); /* RTZ depletion scaled with the DGR */
     in.abundc *= 1 - (1 - n18_depl[2]) * yd; in.abundN *= 1 - (1 - n18_depl[3]) * yd; in.abundo *= 1 - (1 - n18_depl[4]) * yd; in.abundNe *= 1 - (1 - n18_depl[5]) * yd;
     in.abundMg *= 1 - (1 - n18_depl[6]) * yd; in.abundsi *= 1 - (1 - n18_depl[7]) * yd; in.abundS *= 1 - (1 - n18_depl[8]) * yd; in.abundFe *= 1 - (1 - n18_depl[9]) * yd;}
#endif
#if defined(RADTRANSFER) && defined(RT_INFRARED)
    in.tdust = cell[i].Dust_Temperature; /* the solver owns it */
#else
    in.tdust = cell[i].DustTemp;
#endif
    double energy = rho * u_code; /* energy density */
    if(energy < rho * All.MinEgySpec) {energy = rho * All.MinEgySpec;}
    rho *= UNIT_DENSITY_IN_CGS;
    double timestep = dt_code * UNIT_TIME_IN_CGS;
    energy *= UNIT_ENERGY_IN_CGS / pow(UNIT_LENGTH_IN_CGS, 3);
    divv *= UNIT_VEL_IN_CGS / UNIT_LENGTH_IN_CGS;
#ifdef TEST_SGCHEM_PRINT_CELL_VELOCITY_DIVERGENCE /* the physical div v and net-20 dv/dr the solver gets, H(a) and the peculiar dv_k/dx_k [s^-1] */
    {double dvdr = 0, g[3], cv = All.cf_a2inv * UNIT_VEL_IN_CGS / UNIT_LENGTH_IN_CGS;
#if CHEMISTRYNETWORK == 20
     dvdr = in.dvdr_cgs;
#endif
     for(int k = 0; k < 3; k++) {g[k] = cell[i].Gradients.Velocity[k][k] * cv;}
     printf("SGCHEM_DIVV: ID=%llu a=%.12g H=%.15e divv=%.15e dvdr=%.15e g=%.15e %.15e %.15e\n", (unsigned long long) pp[i].ID, All.Time,
            hf * UNIT_VEL_IN_CGS / UNIT_LENGTH_IN_CGS, divv, dvdr, g[0], g[1], g[2]);}
#endif
    double *ab = in.abundances;
    for(int k = 0; k < TRAC_NUM; k++) {ab[k] = cell[i].TracAbund[k];}
    in.abhe = chem_cxx_abhe_default(); in.X_H_chem = chem_cxx_xh_default();
    double yn = rho / ((1.0 + 4.0 * ABHE) * PROTONMASS_CGS), dl = 0;
    in.rpar[0] = yn; in.rpar[1] = dl; in.rpar[2] = divv;
    double abh2 = ab[IH2], abco = ab[ICO], abhd = 0, temp;
#if CHEMISTRYNETWORK == 17
    abhd = ab[IHD];
#endif
#if CHEMISTRYNETWORK == 18
    temp = chem_cxx_net18_temp(ab, energy, yn, in.abhe);
#else
    temp = chem_cxx_calc_temp(sg, abh2, in.abhe, energy / (BOLTZMANN_CGS * (1.0 + ABHE - abh2 + sgchem_temperature_electrons(ab, &in)) * yn));
#endif
    if(temp > 1.0e5) {in.dust_to_gas_ratio = 0;} /* hot gas: grains sputtered */
#if defined(TEST_SINGLE_STARS_PRINT_INVARIANT_CHECKS) && defined(GALSF_RESOLVEDISM_TREECOL_PIXELS)
    if(temp > 1.0e5 && cell[i].Temp > 1.0e5) { /* hot gas: no dust in the chemistry nor in the TreeCol columns */
        double m_tc[TREECOL_PIXELS_NSPECIES]; treecol_pixels_species_masses(pp, cell, i, m_tc);
        rep->check_dgr_ran = 1; /* the host books and prints the check (GALSF_RESOLVEDISM_CHECK) */
        if(!(in.dust_to_gas_ratio == 0 && m_tc[TREECOL_PIXELS_DUST] == 0)) {rep->check_dgr_fail = 1; rep->check_dgr_T = temp; rep->check_dgr_Tstored = cell[i].Temp;}
    }
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    sgchem_treecol_columns(cell, i, &in);
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS_RADIAL_SHELLS_PHOTOION
    sgchem_treecol_photoion_rates(pp, cell, i, &in, rho);
#endif
#ifdef RADTRANSFER
    in.NH_cell = 0.5 * yn * cbrt(pp[i].Mass / (cell[i].Density * All.cf_a3inv)) * UNIT_LENGTH_IN_CGS; /* unresolved half-cell column; cell size from the physical density is physical */
#endif

    int skip = 0; out.tdust = in.tdust;
#ifdef GALSF_FB_PHOTOIONIZATION_PER_DIRECTION
    {  /* photoionised cell: ionised abundances, no network, energy at least that of 1e4 K ionised gas */
        double e_HII = 1.0e4 * 1.5 * BOLTZMANN_CGS * yn * (2.0 + 2.0 * ABHE + in.abundD + in.abundc);
        int ionised = (All.Ti_Current < cell[i].PhotoionizedUntil);
        if(ionised) {
            skip = 1; sgchem_set_ionized(ab, &in);
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
            if(energy < e_HII) {sgchem_report_ledger(rep, LEDGER_PI_HEATING, (e_HII - energy) / rho * pp[i].Mass * UNIT_MASS_IN_CGS / UNIT_ENERGY_IN_CGS);}
#endif
            energy = DMAX(energy, e_HII);
        }
#ifdef TEST_PHOTOIONIZATION_FIXED_RATE_TWO_TEMPERATURE_GAS
        if(All.TestPhotoionNeutralTemp > 0) {skip = 1; energy = ionised ? e_HII : All.TestPhotoionNeutralTemp * 1.5 * BOLTZMANN_CGS * yn * (1.0 + ABHE);} /* StarBench: ionised at 1e4 K, neutral isothermal, no network */
#endif
    }
#endif
    *skipped = skip;
    if(!skip) {
    if(All.ComovingIntegrationOn) { /* the background is a floor under the local photoionisation and heating rates */
        double *rate[6] = {&in.rt_phot_HI, &in.rt_phot_HeI, &in.rt_phot_HeII, &in.rt_heat_HI, &in.rt_heat_HeI, &in.rt_heat_HeII};
#ifdef SGCHEM_UVB_TREECOL_SHIELDING
        {double f_gamma[3], f_heat[3]; sgchem_uvb_treecol_shielding(cell, i, f_gamma, f_heat); /* the G0 floor above stays unshielded */
         for(int k = 0; k < 3; k++) {uvb[k] *= f_gamma[k]; uvb[3 + k] *= f_heat[k];}}
#endif
        for(int k = 0; k < 6; k++) {if(*rate[k] < uvb[k]) {*rate[k] = uvb[k];}}
        in.irad_heat = 1;
    }
    chem_cxx_begin_cell(sg, c, &in, temp, abh2, abhd, abco);
#if CHEMISTRYNETWORK == 17
    if(ab[IHP] > 0.99) {ab[IH2] = 0; ab[ICO] = 0; ab[IHD] = 0;} /* fully ionised: no molecules (stiffness) */
#endif
#ifdef TEST_SGCHEM_PRINT_INPUT_POOL_VIOLATIONS /* species above the pools they draw from, as handed to the solver (before the clamp) */
#if CHEMISTRYNETWORK == 5 || CHEMISTRYNETWORK == 17 || CHEMISTRYNETWORK == 20
    {
        int viol = 0; const double rtol = 1.0e-3;
        if(ab[ICO] > DMIN(in.abundc, in.abundo) * (1.0 + rtol) + 1.0e-20) {viol |= 1;}
        if(2.0 * ab[IH2] + ab[IHP] > 1.0 + rtol) {viol |= 2;}
#if CHEMISTRYNETWORK == 17
        if(ab[IHEP] + ab[IHEPP] > in.abhe * (1.0 + rtol) + 1.0e-20) {viol |= 4;}
        if(ab[IDP] + ab[IHD] > in.abundD * (1.0 + rtol) + 1.0e-20) {viol |= 8;}
#endif
        if(viol) {printf("SGCHEM_INPUT_VIOLATION: ID=%llu viol=%d yn=%.4e T=%.4e pools abundc=%.6e abundo=%.6e abhe=%.6e abundD=%.6e H2=%.6e H+=%.6e CO=%.6e\n",
                         (unsigned long long) pp[i].ID, viol, yn, temp, in.abundc, in.abundo, in.abhe, in.abundD, ab[IH2], ab[IHP], ab[ICO]);}
    }
#endif
#endif
    sgchem_clamp_pools(ab, &in);
    int rc = chem_cxx_evolve_cell(c, timestep, dl, yn, divv, &energy, ab);
    if(rc != 0 && rep->rc == 0) {rep->rc = rc;} /* the host stops the run after the batch (endrun 78100 + rc) */
    rep->failure_retries += c.st.failure_retries; rep->tnochem_finishes += c.st.tnochem_finishes; rep->dust_bisections += c.st.dust_bisections;
    if(c.st.equilib_warnings > 0 && rep->equilib_warnings == 0) {
        rep->equilib_first_kind = c.st.equilib_first_kind; rep->equilib_first_id = c.st.equilib_first_id;
        rep->equilib_first_num = c.st.equilib_first_num; rep->equilib_first_denom = c.st.equilib_first_denom;
    }
    rep->equilib_warnings += c.st.equilib_warnings;
    chem_cxx_read_outputs(c, &out);
#if defined(OUTPUT_ENERGY_STEP_TRACE) && (CHEMISTRYNETWORK != 18) /* every term of the energy equation is reported: checked at every RHS evaluation of the solve */
    {const double e2code = pp[i].Mass * UNIT_MASS_IN_CGS / (rho * UNIT_ENERGY_IN_CGS);
     sgchem_report_estep(rep, EBK_INFO_COOL_ID_DIFF, out.id_diff * timestep * e2code); sgchem_report_estep(rep, EBK_INFO_COOL_ID_GROSS, out.id_gross * timestep * e2code);
     sgchem_report_estep(rep, EBK_INFO_COOL_ID_EVALS, out.id_n);}
#endif
#ifdef COSMIC_RAY_FLUID
    sgchem_cr_ionisation_from_fluid(pp, cell, i, &in, out.cr_ion_heat * (pp[i].Mass / (cell[i].Density * All.cf_a3inv)) * pow(UNIT_LENGTH_IN_CGS, 3) / UNIT_ENERGY_IN_CGS, rep);
#endif
#ifdef TEST_TREECOL_SHELLS_PHOTOION_FIXED_RATE_TWO_TEMPERATURE_GAS
    if(All.TestTreeRayNeutralTemp > 0) /* StarBench: T(x) = T_n + (1e4 K - T_n) x, no losses */
    {
        double x = DMIN(DMAX(ab[IHP], 0.0), 1.0);
        energy = (All.TestTreeRayNeutralTemp + (1.0e4 - All.TestTreeRayNeutralTemp) * x) * 1.5 * BOLTZMANN_CGS * yn * (1.0 + ABHE + x);
    }
#endif
    } else { /* no network: this cell's photo rates and shielding at its current (ionised) abundances, no cooling */
#if CHEMISTRYNETWORK == 17
        chem_cxx_begin_cell(sg, c, &in, temp, ab[IH2], ab[IHD], ab[ICO]);
#else
        chem_cxx_begin_cell(sg, c, &in, temp, ab[IH2], 0, ab[ICO]);
#endif
        chem_cxx_read_outputs(c, &out);
        for(int k = 0; k < 28; k++) {out.lambda[k] = 0;}
        for(int k = 0; k < NRATES_CHEM; k++) {out.lambda_chem[k] = 0;}
        out.cr_ion_heat = 0; out.tdust = in.tdust;
    }
#if CHEMISTRYNETWORK == 18
    temp = chem_cxx_net18_temp(ab, energy, c.yn, c.abhe);
#elif CHEMISTRYNETWORK == 20
    {int rc20 = chem_cxx_net20_finish(c, ab, energy, &temp); if(rc20 != 0 && rep->rc == 0) {rep->rc = rc20;}} /* the host stops the run (endrun 78104) */
#else
    temp = chem_cxx_calc_temp(sg, ab[IH2], in.abhe, energy / (BOLTZMANN_CGS * (1.0 + ABHE - ab[IH2] + sgchem_temperature_electrons(ab, &in)) * yn));
#endif
    if(temp < All.MinGasTemp && temp > 0) {energy *= All.MinGasTemp / temp; temp = All.MinGasTemp;}
#ifdef TEST_RT_STARBENCH_SGCHEM_TEMPERATURE_FROM_IONISED_FRACTION
    {double x = DMIN(DMAX(ab[IHP], 0.), 1.); temp = All.InitGasTemp + (1.e4 - All.InitGasTemp) * x; energy = temp * 1.5 * BOLTZMANN_CGS * yn * (1. + ABHE + x);} /* StarBench two-temperature gas */
#endif
    for(int k = 0; k < TRAC_NUM; k++) {cell[i].TracAbund[k] = ab[k];}
    cell[i].Temp = temp;
    cell[i].DustTemp = out.tdust;
#ifdef OUTPUT_INDIVIDUAL_COOLRATES
    for(int k = 0; k < 28; k++) {cell[i].SGChemLambda[k] = (float) (out.lambda[k] / yn / yn);}
    for(int k = 0; k < 6; k++) {cell[i].SGChemLambdaChem[k] = (float) (out.lambda_chem[k] / yn / yn);}
#endif
#ifdef OUTPUT_COOLRATE
    {
        double cooling_rate = 0; /* erg cm^-3 s^-1, summed over every cooling and chemistry term of the solve */
        for(int k = 0; k < 28; k++) {cooling_rate += out.lambda[k];}
        for(int k = 0; k < NRATES_CHEM; k++) {cooling_rate += out.lambda_chem[k];}
        cell[i].CoolingRate_SGCHEM = cooling_rate * (UNIT_LENGTH_IN_CGS * pow(UNIT_TIME_IN_CGS, 3) / UNIT_MASS_IN_CGS);
    }
#endif
#ifdef OUTPUT_CHEM_PHOTORATES
    for(int k = 0; k < 6; k++) {cell[i].SGChemPhotoRates[k] = (float) out.photorates[k];}
#endif
#ifdef OUTPUT_SGCHEM_RADIATION_FIELDS
    cell[i].ShieldFacDust = (float) out.fac_shield_dust;
#endif
#if CHEMISTRYNETWORK == 20
    cell[i].Ne = c.n20_xe;   /* the equilibrium x_e of this cell's solve */
#else
    cell[i].Ne = sgchem_electrons(ab, &in);
#endif
#if defined(RADTRANSFER) && defined(RT_INFRARED)
    sgchem_rt_cooling_to_infrared_of(pp, cell, i, out.lambda, temp);
#endif
    return energy * pow(UNIT_LENGTH_IN_CGS, 3) / UNIT_ENERGY_IN_CGS / (rho / UNIT_DENSITY_IN_CGS);
}

/* DoCooling branch for SGCHEM: returns the new u; its cached Ne, HI, Gamma, mean molecular weight and
   Temperature follow the chemistry, so its Temperature is the chemistry temperature */
KOKKOS_INLINE_FUNCTION double sgchem_docooling(const struct SGChemDeviceData *sg, const double *uvb, struct particle_data *pp, struct gas_cell_data *cell, int i,
                                               double u_old, double dt, double *ne_eval, struct CoolingSlotReport *rep)
{
    double u_before = cell[i].InternalEnergy, u, u_solve, u_in;
    int skipped = 0;
#ifndef COOLING_OPERATOR_SPLIT
    if(cell[i].CoolingIsOperatorSplitThisTimestep == 0)
    { /* unsplit: half the hydro heating before the solve, a corrected half after (as for grackle) */
        double du = dt * cell[i].DtInternalEnergy / ((UNIT_SPECEGY_IN_CGS/UNIT_TIME_IN_CGS) * (PROTONMASS_CGS/HYDROGEN_MASSFRAC));
        u_old += 0.5*du;
        u = u_solve = sgchem_cell_step(sg, uvb, pp, cell, i, u_in = u_old, dt, &skipped, rep);
        double r=u/u_old; if(r>1) {r=1/r;} if(fabs(r-1)>1.e-4) {r=(r-1)/log(r);} r=DMAX(0,DMIN(r,1));
        du *= 0.5*r; if(du<-0.5*u) {du=-0.5*u;} u+=du;
    } else
#endif
    {u = u_solve = sgchem_cell_step(sg, uvb, pp, cell, i, u_in = u_old, dt, &skipped, rep);}
#ifdef TEST_PHOTOIONIZATION_FIXED_RATE_TWO_TEMPERATURE_GAS
    if(All.TestPhotoionNeutralTemp > 0) {u = u_solve;} /* StarBench: the pinned energy */
#endif
#ifdef TEST_TREECOL_SHELLS_PHOTOION_FIXED_RATE_TWO_TEMPERATURE_GAS
    if(All.TestTreeRayNeutralTemp > 0) {u = u_solve;} /* the pinned energy */
#endif
    if(!isfinite(u)) {printf("SGCHEM: non-finite energy after cooling, ID=%llu u=%g, keeping %g\n", (unsigned long long) pp[i].ID, u, u_before); u = u_solve = u_before;}
    sgchem_report_estep(rep, EBK_COOL_FLOOR, (DMAX(u, All.MinEgySpec) - u) * pp[i].Mass); /* output floor */
    u = DMAX(u, All.MinEgySpec);
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
    if(!skipped) {double dE = (u_solve - u_in) * pp[i].Mass; sgchem_report_ledger(rep, dE > 0 ? LEDGER_CHEM_HEATING : LEDGER_CHEM_COOLING, fabs(dE));} /* the solve only */
#else
    (void)skipped; (void)u_in;
#endif
    *ne_eval = cell[i].Ne;
    cell[i].HI = DMAX(0, 1. - cell[i].TracAbund[IHP]); /* neutral H nuclei (atomic and molecular) per H */
#if defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)
    sgchem_rt_absorbers_of(sg, cell, i, cell[i].TracAbund); /* with the moment solver HI holds what absorbs in the ionising bins */
#endif
    cell[i].Gamma = cell[i].gamma_eos_value();
    if(u_solve > 0) {cell[i].MeanMolecularWeight = cell[i].Temp / ((cell[i].Gamma - 1.) * U_TO_TEMP_UNITS * u_solve);}
    cell[i].Temperature = (u == u_solve) ? cell[i].Temp : cell[i].gas_temperature_from_u(u);
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    cell[i].u_anchor = u;
#endif
#ifdef TEST_SGCHEM_PRINT_THERMAL_PROPERTIES
    {double mu, ne, nh0, nhp, T = ThermalProperties(u, cell[i].Density * All.cf_a3inv, i, &mu, &ne, &nh0, &nhp, pp, cell), fmol = Get_Gas_Molecular_Mass_Fraction(i, T, nh0, ne, 0., pp, cell);
    printf("THERMALPROPS %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", T, mu, ne, nh0, nhp, cell[i].Temp, cell[i].TracAbund[IH2], cell[i].TracAbund[IHP], fmol);}
#endif
    return u;
}

#endif /* SGCHEM */
#endif /* SGCHEM_FUNCTIONS_H */
