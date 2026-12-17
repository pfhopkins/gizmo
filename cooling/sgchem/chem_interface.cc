/* C++ implementation: Ulrich Steinwandel (uli@mpa-garching.mpg.de).
   Based on the SGChem Fortran networks by Simon Glover (terms and credits: cooling/sgchem/NOTICE). */
/* cooling/sgchem/chem_interface.cc
 *
 * GATE 0 of the SGCHEM C++/CVODE migration: the frozen chemistry seam.
 * See chem_interface.h for the contract.
 *
 * chem_fill_inputs():      ALL per-cell gathering logic, MOVED VERBATIM from
 *                          do_sgchem_step() in sgchem.cc.  Provenance
 *                          comments "[orig sgchem.cc:N]" refer to the
 *                          pre-refactor line numbers of sgchem.cc as of
 *                          2026-07-28 (branch uli-singlestar-galaxy, Gate-0
 *                          baseline).  Every numerical expression and its
 *                          order of operations is unchanged.
 * chem_commit_to_fortran(): the ONLY place the per-cell COMMON-block state is
 *                          written (COOLR/COOLI/CHEM_COMP/PROJECT).
 * chem_read_outputs():     read-back of the COMMON fields the solve updated.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include "../../declarations/allvars.h"
#include "../../core/proto.h"
#include "chem_interface.h"
#if CHEMISTRYNETWORK == 18
#include "cxx/chem_net18_layout.h"
#endif
#include "../../declarations/resolvedism_dgr.h"
#include "sgchem_hminus_bands.h"
#if defined(SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS) && (defined(SGCHEM_FORTRAN) || !defined(GALSF_RESOLVEDISM_G0_VARIABLE) || !defined(GALSF_RESOLVEDISM_OPT_VARIABLE) || !defined(GALSF_RESOLVEDISM_NUV_VARIABLE) || !(defined(GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT) || defined(GALSF_RESOLVEDISM_CELL_FLUX_6_8EV_TOTAL)) || defined(TREE_RAY) || defined(RADTRANSFER))
#error "SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS needs the C++ backend and the tree band fields: GALSF_RESOLVEDISM_G0_VARIABLE with RT_NUV and RT_OPTICAL_NIR (or GALSF_RESOLVEDISM_RADPRESSURE), not TREE_RAY/RADTRANSFER"
#endif
#include "../../declarations/resolvedism_depletion.h"
#include "../../galaxy_sf/resolvedism_selfcheck.h"
#ifdef RT_TREECOL_STELLAR_PIXELS_PREATTENUATED
#include "../../gravity/healpix_utils.h"
#endif
#if defined(OUTPUT_CHEM_PHOTORATES) && (defined(SGCHEM_FORTRAN) || !(defined(GALSF_RESOLVEDISM_G0_VARIABLE) || defined(RADTRANSFER)))
#error "OUTPUT_CHEM_PHOTORATES needs the C++ backend (no SGCHEM_FORTRAN) and a G0 field (GALSF_RESOLVEDISM_G0_VARIABLE or M1)"
#endif

#ifdef SGCHEM

/* =========================================================================
 * chem_fill_inputs: gather the complete per-cell chemistry input state.
 * Caller must have seeded in->dt_code, in->dl_code, in->mode, in->u_code.
 * No COMMON block is written here.  The only Fortran call is CALC_TEMP,
 * a pure table lookup (init-time temp/gamma tables + explicit args only).
 * ========================================================================= */
/* EUV on H2 (net 5): blackbody-band-averaged sigma_H2/sigma_HI, blackbody chosen to reproduce the band's <hnu>.
 * sigma_H2: Arepo MRT/RT_init.cc H2_ionization_crosssection (15.2 eV threshold); sigma_HI: Osterbrock fit as rt_chem.cc. */
#define H2EUV_NT 64
static double h2euv_E[2][H2EUV_NT], h2euv_r[2][H2EUV_NT];
static double h2euv_sigma_H2(double e)
{
    static const double Epw[12] = {15.20, 15.45, 15.70, 15.95, 16.20, 16.40, 16.65, 16.85, 17.00, 17.20, 17.65, 18.10};
    static const double Spw[11] = {0.09e-18, 1.15e-18, 3.0e-18, 5.0e-18, 6.75e-18, 8.0e-18, 9.0e-18, 9.5e-18, 9.8e-18, 10.1e-18, 9.8e-18};
    if(e < 15.2) {return 0;}
    if(e < 18.1) {int k; for(k = 0; k < 11; k++) {if(e < Epw[k+1]) {return Spw[k];}}}
    return 9.75e-18 * pow(18.1 / e, 3);
}
static double h2euv_sigma_HI(double e)
{
    double f = sqrt(DMAX(e / 13.6 - 1.0, 1.e-10));
    return 6.3e-18 * pow(13.6 / e, 4) * exp(4 - 4 * atan(f) / f) / (1.0 - exp(-2 * M_PI / f));
}
void sgchem_h2_euv_init(void) /* serial, once: tables for the 13.6-500 eV band [0] and the M1 multifrequency H0 band 13.6-24.6 eV [1] */
{
    const double e_hi[2] = {500.0, 24.6};
    int b, it, j, nint = 4000;
    for(b = 0; b < 2; b++) {
        for(it = 0; it < H2EUV_NT; it++) {
            double kT = 1.0e4 * pow(30.0, it / (double)(H2EUV_NT - 1)) * BOLTZMANN_CGS / ELECTRONVOLT_IN_ERGS;
            double de = (e_hi[b] - 13.6) / (nint - 1), sw = 0, swe = 0, s1 = 0, s2 = 0;
            for(j = 0; j < nint; j++) {
                double e = 13.6 + de * j, x = e / kT;
                double w = (x < 500.) ? e * e / expm1(x) : 0; /* photon number per eV */
                sw += w; swe += w * e; s1 += w * h2euv_sigma_HI(e); s2 += w * h2euv_sigma_H2(e);
            }
            h2euv_E[b][it] = swe / sw; h2euv_r[b][it] = s2 / s1;
        }
    }
    if(ThisTask == 0) {printf("SGCHEM EUV-H2: sigma_H2/sigma_HI = %.3f (<hnu>=%.2f eV, 13.6-500) %.3f (<hnu>=%.2f eV, 13.6-24.6)\n",
                              sgchem_h2_euv_ratio(18.63, 500.), 18.63, sgchem_h2_euv_ratio(17.38, 24.6), 17.38);}
}
double sgchem_h2_euv_ratio(double E_mean_eV, double e_hi_eV) /* sigma_H2 per molecule / sigma_HI per atom for a band of mean photon energy E_mean */
{
    int b = (e_hi_eV < 100.) ? 1 : 0, k;
    if(E_mean_eV <= h2euv_E[b][0]) {return h2euv_r[b][0];}
    if(E_mean_eV >= h2euv_E[b][H2EUV_NT-1]) {return h2euv_r[b][H2EUV_NT-1];}
    for(k = 1; k < H2EUV_NT - 1 && h2euv_E[b][k] < E_mean_eV; k++) {}
    double t = (E_mean_eV - h2euv_E[b][k-1]) / (h2euv_E[b][k] - h2euv_E[b][k-1]);
    return h2euv_r[b][k-1] + t * (h2euv_r[b][k] - h2euv_r[b][k-1]);
}
#if defined(SGCHEM_EUV_H2) && defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)
double sgchem_m1_h2_absorbers(int i) /* M1 H0-band absorbers from H2, in HI equivalents per H nucleus */
{
    return sgchem_h2_euv_ratio(rt_nu_eff_eV[RT_FREQ_BIN_H0], RT_H0_BAND_TOP_EV) * CellP[i].TracAbund[IH2];
}
#endif

#if defined(COSMIC_RAY_FLUID)
static void chem_zeta_from_crfluid(int target, struct ChemInputs *in) /* zeta = 3e-17 (e_CR / 1.8 eV cm^-3) + 1e-21 Z/Zsun radioactive; no CosmicRayIonRate floor */
{
    double ecr_cgs = Get_CosmicRayEnergyDensity_cgs(target, P, CellP);
    in->cosmic_ray_ion_rate = CR_IONRATE_SOLCIRC * (ecr_cgs / 1.602e-12) / CR_ENDEN_SOLCIRC + 1.e-21 * P[target].Metallicity[0] / All.SolarAbundances[0];
    in->cr_energy_density = ecr_cgs;
}
#endif

void chem_fill_gas_abundances(int target, struct ChemInputs *in) /* gas-phase C/O/Si/N/M per H and Zmass, from the cell metals */
{
    /* Per-particle element abundances for cooling rates.  28-slot layout:
     *   Met[0]=total Z, [1]=H (explicit), [2]=He, [MET_OF(k)] = element k for k>=ELEM_C.
     *   Σ Met[1..27] = 1 by construction. */
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    /* [orig sgchem.cc:186-260] */
    {
        /* Number abundances n_X/n_H = (X_mass_frac / A_X) / X_H.
         * X_H MUST match the hydrogen reference used for yn (see ~line 425/428), else
         * n_X = abundX * yn is internally inconsistent:
         *   variable mode -> per-cell H mass fraction   (yn = rho * X_H_cell / m_p)
         *   fixed mode    -> 1/(1+4*ABHE)               (yn = rho / ((1+4*ABHE)*m_p))
         * Using per-cell H in fixed mode inflates metal number abundances by
         * X_H_fixed/X_H_cell in H-depleted enriched cells (spurious ~6x in the
         * 55 Zsun tail -> abundc ~132x instead of ~20x -> excess net-17 stiffness).
         * (Pre-fix this matched gadget_tnt_new, which gets away with per-cell H only
         *  because its mild enrichment keeps X_H_cell ~ 1/(1+4*ABHE).) */
#ifdef GALSF_SGCHEM_VARIABLE_XH_AND_ABHE
        double X_H = DMAX(P[target].Metallicity[MET_OF(ELEM_H)], 1e-10);
#else
        double X_H = 1.0 / (1.0 + 4.0 * ABHE);
#endif
#ifdef GALSF_RESOLVEDISM_DUST
        /* [orig sgchem.cc:203-210] Gas-phase abundances: total metal minus metal locked in dust */
        double C_gas  = DMAX(P[target].Metallicity[MET_OF(ELEM_C)]  - CellP[target].Dust[0], 0);
        double O_gas  = DMAX(P[target].Metallicity[MET_OF(ELEM_O)]  - CellP[target].Dust[1], 0);
        double Si_gas = DMAX(P[target].Metallicity[MET_OF(ELEM_Si)] - CellP[target].Dust[3], 0);
        in->abundc  = (C_gas  / 12.0) / X_H;
        in->abundo  = (O_gas  / 16.0) / X_H;
        in->abundsi = (Si_gas / 28.0) / X_H;
#else
        /* Gas-phase C/O/Si: MW grain-locked fractions scaled by DGRnormalized, as the dust seed */
        double g_dep = DMAX(All.DGRnormalized, 0);
#ifdef SGCHEM_DGR_REMY_RUYER14
        /* the locked metals are the dust: where the dust-to-gas ratio falls below the linear law, the locked fraction falls with it
         * (dust-to-metal ratio relative to the MW), so the dust mass and the metals taken from the gas phase agree at every Z */
        g_dep *= resolvedism_dgr_rr14_over_linear(DMAX(P[target].Metallicity[0], 0) / All.SolarAbundances[0]);
#endif
        in->abundc  = (1 - DMIN(RESOLVEDISM_DEPL_C  * g_dep, RESOLVEDISM_DEPL_MAX)) * (P[target].Metallicity[MET_OF(ELEM_C)]  / 12.0) / X_H;
        in->abundo  = (1 - DMIN(RESOLVEDISM_DEPL_O  * g_dep, RESOLVEDISM_DEPL_MAX)) * (P[target].Metallicity[MET_OF(ELEM_O)]  / 16.0) / X_H;
        in->abundsi = (1 - DMIN(RESOLVEDISM_DEPL_SI * g_dep, RESOLVEDISM_DEPL_MAX)) * (P[target].Metallicity[MET_OF(ELEM_Si)] / 28.0) / X_H;
#endif
        in->abundN  = (P[target].Metallicity[MET_OF(ELEM_N)]  / 14.0) / X_H;   /* [orig sgchem.cc:216] */
#if CHEMISTRYNETWORK == 18
        in->abundNe = (P[target].Metallicity[MET_OF(ELEM_Ne)] / 20.0) / X_H;
        in->abundS  = (P[target].Metallicity[MET_OF(ELEM_S)]  / 32.0) / X_H;
#ifdef GALSF_RESOLVEDISM_DUST
        in->abundMg = (DMAX(P[target].Metallicity[MET_OF(ELEM_Mg)] - CellP[target].Dust[2], 0) / 24.0) / X_H;
        in->abundFe = (DMAX(P[target].Metallicity[MET_OF(ELEM_Fe)] - CellP[target].Dust[4], 0) / 56.0) / X_H;
#else
        in->abundMg = (P[target].Metallicity[MET_OF(ELEM_Mg)] / 24.0) / X_H;
        in->abundFe = (P[target].Metallicity[MET_OF(ELEM_Fe)] / 56.0) / X_H;
#endif
#endif

#ifdef WSS_CIE_COOL
        /* [orig sgchem.cc:218-231] Map Metallicity[28] -> Zmass[12] (gadget_tnt_new ordering) */
        in->Zmass[0]  = P[target].Metallicity[MET_OF(ELEM_He)]; /* He */
        in->Zmass[1]  = P[target].Metallicity[MET_OF(ELEM_C)];  /* C  */
        in->Zmass[2]  = P[target].Metallicity[MET_OF(ELEM_Mg)]; /* Mg */
        in->Zmass[3]  = P[target].Metallicity[MET_OF(ELEM_O)];  /* O  */
        in->Zmass[4]  = P[target].Metallicity[MET_OF(ELEM_Fe)]; /* Fe */
        in->Zmass[5]  = P[target].Metallicity[MET_OF(ELEM_Si)]; /* Si */
        in->Zmass[6]  = P[target].Metallicity[MET_OF(ELEM_H)];  /* H  (stored explicitly at Met[1]) */
        in->Zmass[7]  = P[target].Metallicity[MET_OF(ELEM_N)];  /* N  */
        in->Zmass[8]  = P[target].Metallicity[MET_OF(ELEM_Ne)]; /* Ne */
        in->Zmass[9]  = P[target].Metallicity[MET_OF(ELEM_S)];  /* S  */
        in->Zmass[10] = P[target].Metallicity[MET_OF(ELEM_Ca)]; /* Ca */
        in->Zmass[11] = P[target].Metallicity[MET_OF(ELEM_Zn)]; /* Zn */
#endif

        /* --- Chemistry-input metallicity cap ---------------------------------------
         * [orig sgchem.cc:234-259]
         * Decouple the chemistry/cooling solver from FB over-concentration. Clustered
         * single-star feedback piles several SNe of ejecta into individual cells,
         * spiking a handful (~tens of 1e7) to >>10 Zsun (max seen ~55 Zsun). The network
         * (esp. net-17 trace species) was never validated there and goes stiff -> wedge.
         * Cap ONLY the abundances handed to the solver at CHEM_ZMAX_SOLAR * solar;
         * the stored Metallicity[]/Dust[] are untouched (mass conservation & enrichment
         * bookkeeping unaffected). Uniform scale preserves abundance ratios (incl. CO=min(C,O)). */
        {
            const double Z_solar_chem = All.SolarAbundances[0];
            const double Zmax_chem    = 10.0 * Z_solar_chem;   /* CHEM_ZMAX_SOLAR = 10 */
            double Zcell = P[target].Metallicity[0];           /* total metal mass fraction */
            if(Zcell > Zmax_chem) {
                double s = Zmax_chem / Zcell;
                in->abundc  *= s;
                in->abundo  *= s;
                in->abundsi *= s;
                in->abundN  *= s;
#if CHEMISTRYNETWORK == 18
                in->abundNe *= s; in->abundMg *= s; in->abundS *= s; in->abundFe *= s;
#endif
#ifdef WSS_CIE_COOL
                in->Zmass[1] *= s; in->Zmass[2] *= s; in->Zmass[3]  *= s;
                in->Zmass[4] *= s; in->Zmass[5] *= s; in->Zmass[7]  *= s;
                in->Zmass[8] *= s; in->Zmass[9] *= s; in->Zmass[10] *= s;
                in->Zmass[11] *= s;   /* scale metals only; leave He(0) and H(6) */
#endif
            }
            /* NL99 "M": depleted low-IP metals, SGCHEM_ABUNDM_SOLAR per H at solar Z, scaled with the (capped) cell Z */
            in->abundM = SGCHEM_ABUNDM_SOLAR * DMIN(Zcell, Zmax_chem) / Z_solar_chem;
#if CHEMISTRYNETWORK == 16
            in->abundM = in->abundsi; /* Gong+17: M is silicon */
#endif
        }
    }
#else
    /* [orig sgchem.cc:262-265] Fallback: WNM values (Sembach+ 2000) scaled by global metallicity */
    in->abundc  = All.InitialMetallicity * 1.4e-4;
    in->abundo  = All.InitialMetallicity * 3.2e-4;
    in->abundsi = All.InitialMetallicity * 1.5e-5;
    in->abundM  = All.InitialMetallicity * SGCHEM_ABUNDM_SOLAR;
#if CHEMISTRYNETWORK == 18
    /* RTZ solar x Milky-Way gas-phase fraction */
    in->abundN  = All.InitialMetallicity * n18_zsun[3] * n18_depl[3];
    in->abundNe = All.InitialMetallicity * n18_zsun[5] * n18_depl[5];
    in->abundMg = All.InitialMetallicity * n18_zsun[6] * n18_depl[6];
    in->abundS  = All.InitialMetallicity * n18_zsun[8] * n18_depl[8];
    in->abundFe = All.InitialMetallicity * n18_zsun[9] * n18_depl[9];
#endif
#endif
}

#ifdef SGCHEM_UVB_TREECOL_SHIELDING
#if !defined(RT_TREECOL_HEALPIX)
#error "SGCHEM_UVB_TREECOL_SHIELDING needs HEALPix tree columns: RT_USE_TREECOL_FOR_NH=12*NSIDE^2"
#endif
/* FG20 UVB at z=6.5 in 10 bands (13.6-16.3-19.7-24.59-29.9-35.4-40.8-46.3-51-54.42 eV-2 keV): absorber cross sections [cm^2] of HI, HeI, HeII
   and each band's fraction of the HI, HeI, HeII photoionisation and photoheating rates (Verner+96 cross sections) */
#define UVB_SHIELD_NBANDS 10
static const double uvb_band_sigma[UVB_SHIELD_NBANDS][3] = {{5.2758e-18, 0.0000e+00, 0.0000e+00}, {3.1271e-18, 0.0000e+00, 0.0000e+00}, {1.7763e-18, 0.0000e+00, 0.0000e+00}, {9.8995e-19, 6.5297e-18, 0.0000e+00}, {5.8335e-19, 4.7654e-18, 0.0000e+00}, {3.4596e-19, 3.4189e-18, 0.0000e+00}, {2.5052e-19, 2.7632e-18, 0.0000e+00}, {1.7903e-19, 2.1999e-18, 0.0000e+00}, {1.3624e-19, 1.8172e-18, 0.0000e+00}, {1.0888e-19, 1.5396e-18, 1.4188e-18}};
static const double uvb_band_gamma[UVB_SHIELD_NBANDS][3] = {{5.3842e-01, 0.0000e+00, 0.0000e+00}, {2.3627e-01, 0.0000e+00, 0.0000e+00}, {1.3486e-01, 0.0000e+00, 0.0000e+00}, {5.3904e-02, 5.1599e-01, 0.0000e+00}, {1.8099e-02, 2.1390e-01, 0.0000e+00}, {1.4828e-02, 2.1156e-01, 0.0000e+00}, {3.0618e-03, 4.8662e-02, 0.0000e+00}, {4.8675e-04, 8.6038e-03, 0.0000e+00}, {6.0200e-05, 1.1544e-03, 0.0000e+00}, {6.4644e-06, 1.3281e-04, 1.0000e+00}};
static const double uvb_band_heat[UVB_SHIELD_NBANDS][3] = {{1.3363e-01, 0.0000e+00, 0.0000e+00}, {2.3477e-01, 0.0000e+00, 0.0000e+00}, {2.6553e-01, 0.0000e+00, 0.0000e+00}, {1.7055e-01, 1.7071e-01, 0.0000e+00}, {8.0709e-02, 2.3742e-01, 0.0000e+00}, {8.8595e-02, 4.2772e-01, 0.0000e+00}, {2.1553e-02, 1.2954e-01, 0.0000e+00}, {4.0258e-03, 2.9265e-02, 0.0000e+00}, {5.6454e-04, 4.6960e-03, 0.0000e+00}, {6.8520e-05, 6.5206e-04, 1.0000e+00}};

/* UVB rate fractions left behind columns N[3] = (HI, HeI, HeII) [cm^-2]: f_gamma, f_heat per channel (HI, HeI, HeII); exactly 1 at N = 0 */
void chem_uvb_shield_factors(const double N[3], double f_gamma[3], double f_heat[3])
{
    double sg[3] = {0}, ng[3] = {0}, sq[3] = {0}, nq[3] = {0};
    for(int k = 0; k < UVB_SHIELD_NBANDS; k++) {
        double att = exp(-(uvb_band_sigma[k][0] * N[0] + uvb_band_sigma[k][1] * N[1] + uvb_band_sigma[k][2] * N[2]));
        for(int c = 0; c < 3; c++) {sg[c] += uvb_band_gamma[k][c] * att; ng[c] += uvb_band_gamma[k][c]; sq[c] += uvb_band_heat[k][c] * att; nq[c] += uvb_band_heat[k][c];}
    }
    for(int c = 0; c < 3; c++) {f_gamma[c] = sg[c] / ng[c]; f_heat[c] = sq[c] / nq[c];}
}

/* pixel mean of the UVB fractions; absorber columns = TreeCol H column x this cell's neutral H, He0, He+ fractions */
static void chem_uvb_treecol_shielding(int target, double f_gamma[3], double f_heat[3])
{
    double h_per_mass = 1.0 / ((1.0 + 4.0 * ABHE) * PROTONMASS_CGS), abhe = ABHE;
#ifdef GALSF_SGCHEM_VARIABLE_XH_AND_ABHE
    double X_H = DMAX(P[target].Metallicity[MET_OF(ELEM_H)], 1e-10);
    h_per_mass = X_H / PROTONMASS_CGS; abhe = DMAX(P[target].Metallicity[MET_OF(ELEM_He)], 0.0) / (4.0 * X_H);
#endif
    double x_hep = 0, x_hepp = 0;
#if (IHEP != UNUSED)
    x_hep = CellP[target].TracAbund[IHEP];
#endif
#if defined(IHEPP) && (IHEPP != UNUSED)
    x_hepp = CellP[target].TracAbund[IHEPP];
#endif
    double x[3] = {DMAX(1.0 - CellP[target].TracAbund[IHP], 0.0), DMAX(abhe - x_hep - x_hepp, 0.0), DMAX(x_hep, 0.0)};
    for(int c = 0; c < 3; c++) {f_gamma[c] = f_heat[c] = 0;}
    for(int p = 0; p < NPIX; p++) {
        double NH = TREECOL_BINS(target)[TREECOL_GAS][p] * UNIT_DENSITY_IN_CGS * UNIT_LENGTH_IN_CGS * All.cf_a2inv * h_per_mass;
        double N[3] = {x[0] * NH, x[1] * NH, x[2] * NH}, fg[3], fq[3];
        chem_uvb_shield_factors(N, fg, fq);
        for(int c = 0; c < 3; c++) {f_gamma[c] += fg[c]; f_heat[c] += fq[c];}
    }
    for(int c = 0; c < 3; c++) {f_gamma[c] /= NPIX; f_heat[c] /= NPIX;}
}
#endif

void chem_fill_inputs(int target, struct ChemInputs *in)
{
    /* [orig sgchem.cc:155-170] local working variables (same roles) */
    double rho, timestep, divv, energy, ekn;
    double temp;
    double yn, abh2, abhd, abco, abe;
    double dl = in->dl_code;

#if defined(RT_TREECOL_DUST_WEIGHTED) || defined(RT_TREECOL_H2_CO)
    double columni;
#endif
#ifdef RT_TREECOL_DUST_WEIGHTED
    double NH;
#endif
#ifdef RT_TREECOL_H2_CO
    double NH2, NCO;
#endif
    int i;

    /* [orig sgchem.cc:173-177] cosmological redshift for the solver */
    if(All.ComovingIntegrationOn) {
        in->redshift = 1.0 / All.Time - 1.0;
    } else {
        in->redshift = 0.;
    }
    /* [orig sgchem.cc:178-181] density, timestep, physical velocity divergence */
    rho      = CellP[target].Density * All.cf_a3inv;
    timestep = in->dt_code;
    divv     = (CellP[target].Gradients.Velocity[0][0] + CellP[target].Gradients.Velocity[1][1] + CellP[target].Gradients.Velocity[2][2]) * All.cf_a2inv;
    if(All.ComovingIntegrationOn) divv += 3.0 * hubble_function(All.Time); /* Hubble flow contribution to physical divergence */
#if CHEMISTRYNETWORK == 20
    {   /* mean |dv_i/dx_i| (Hubble flow included) for the CO LVG column, physical cgs */
        double hf = All.ComovingIntegrationOn ? hubble_function(All.Time) : 0.0;
        double g = 0; int k;
        for(k = 0; k < 3; k++) {g += fabs(CellP[target].Gradients.Velocity[k][k] * All.cf_a2inv + hf);}
        in->dvdr_cgs = g / 3.0 * UNIT_VEL_IN_CGS / UNIT_LENGTH_IN_CGS;
    }
#endif

    chem_fill_gas_abundances(target, in);
    /* [orig sgchem.cc:267-270] */
    in->abundD  = All.DeutAbund;
    in->G0      = All.G0;
    in->G0_LW   = All.G0; /* default: LW = full FUV, overridden below if G0_VARIABLE */
#if defined(COSMIC_RAY_FLUID)
    chem_zeta_from_crfluid(target, in);
    CellP[target].CR_ionization_rate = in->cosmic_ray_ion_rate;
#elif defined(GALSF_RESOLVEDISM_CR_SIGMA_SFR)
    /* xi_H scaled by the local annular Sigma_SFR, then attenuated above N_H = 1e20 cm^-2
     * as N_H^-0.423 (Padovani+2009, Padovani+2022, after Brugaletta+2025). N_H comes from
     * our TreeCol sight lines (not from a Jeans-length estimate), averaged over pixels as
     * CR_BACKGROUND_IONRATE_ATTENUATED does.
     * Continuity at the threshold fixes the constant of proportionality:
     * (N_H/1e20)^-0.423, i.e. a factor clamped to 1 below it.
     * NOTE: SGChem's cosmic_ray_ion_rate is already the PRIMARY rate -- the per-reaction
     * branching ratios live in crtab[] ("table is per unit rate", chem_rhs_net*.cc), which
     * is exactly xi_H's role, so no H2 branching factor is applied here. */
#ifndef RT_USE_TREECOL_FOR_NH
#error "GALSF_RESOLVEDISM_CR_SIGMA_SFR needs RT_USE_TREECOL_FOR_NH: the N_H^-0.423 attenuation has no column without TreeCol. Refusing to fall back to an unattenuated rate silently."
#endif
    {
        /* h per unit mass, computed exactly as chem_uvb_treecol_shielding does (that
         * function's h_per_mass is local to it), so N_H here means the same thing. */
        /* The primordial form suffices: a few per cent in N_H moves an exponent of
         * -0.423 by about one per cent, far inside the prescription's own uncertainty. */
        const double xh_per_mass = 1.0 / ((1.0 + 4.0 * ABHE) * PROTONMASS_CGS);
        double xi = cr_xi_H_sigma_sfr(target), f_att = 0;
        for(i = 0; i < NPIX; i++) {
            double NH = TREECOL_BINS(target)[TREECOL_GAS][i] * UNIT_DENSITY_IN_CGS
                      * UNIT_LENGTH_IN_CGS * All.cf_a2inv * xh_per_mass;
            f_att += (NH > CR_SIGMA_SFR_NH0) ? pow(NH / CR_SIGMA_SFR_NH0, CR_SIGMA_SFR_NH_SLOPE) : 1.0;
        }
        f_att /= NPIX;
        in->cosmic_ray_ion_rate = xi * f_att;
        CellP[target].CR_ionization_rate = in->cosmic_ray_ion_rate;
    }
#else
    in->cosmic_ray_ion_rate = All.CosmicRayIonRate;
#endif

    in->id_current = P[target].ID;   /* [orig sgchem.cc:272] (same int truncation as COOLIC.id_current) */

    in->dust_to_gas_ratio = resolvedism_cell_DGR_solar_raw(target); /* solar units; shared formula (resolvedism_dgr.h) */
    /* --- Chemistry-input DGR cap (2026-07-04) -----------------------------------
     * [orig sgchem.cc:295-308]
     * Companion to the CHEM_ZMAX metal-abundance cap above, which protected
     * abundc/abundo/abundsi/abundN from FB over-concentration but FORGOT the DGR.
     * In the no-dust-model (production) branch DGR scales with the RAW cell Z:
     * post-SN/PISN ejecta cells hit Z~0.5-0.7 (unmixed ejecta) -> DGR ~ 40-50x
     * solar (absolute ~0.5!) -> the dust-coupled terms (h_gr, gas_dust, dust
     * cooling, all prop. to DGR) overstiffen -> the recurring net-17 DVODE
     * 'nstep exceeded' wedge class; metal diffusion then spreads the spike
     * neighborhood-wide.  Cap the SOLVER INPUT at 10x solar = exactly the domain
     * certified by the one-zone sweeps (Z<=10 Zsun, DGR<=10, 1080/1080 clean on
     * net5+net17).  Stored Metallicity[]/Dust[] untouched; the DGR~Z proxy is
     * unphysical in fresh ejecta anyway (no condensation yet). Applies to the
     * evolved-dust branch too (same certified-domain argument). */
    if(in->dust_to_gas_ratio > 10.0) {in->dust_to_gas_ratio = 10.0;}
#if CHEMISTRYNETWORK == 18 && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL) && !defined(GALSF_RESOLVEDISM_DUST)
    {   /* no dust model: RTZ depletion, scaled with the dust-to-gas ratio (MW = 1) */
        double yd = DMIN(DMAX(in->dust_to_gas_ratio, 0), 1);
        in->abundc  *= 1 - (1 - n18_depl[2]) * yd; in->abundN  *= 1 - (1 - n18_depl[3]) * yd;
        in->abundo  *= 1 - (1 - n18_depl[4]) * yd; in->abundNe *= 1 - (1 - n18_depl[5]) * yd;
        in->abundMg *= 1 - (1 - n18_depl[6]) * yd; in->abundsi *= 1 - (1 - n18_depl[7]) * yd;
        in->abundS  *= 1 - (1 - n18_depl[8]) * yd; in->abundFe *= 1 - (1 - n18_depl[9]) * yd;
    }
#endif
#if CHEMISTRYNETWORK == 18
    in->n18_uvb = All.ComovingIntegrationOn ? 1 : 0;
#endif



#ifdef GHOSDT_G0_CR
    { /* GHOSDT: uniform field as Hu+21 Sec. 2.2 (I_UV, Draine-normalised, in Habing), zeta scaled with it (CR_SCALE_WITH_G0); dynamic fields below override */
        double g0 = DMAX(ghosdt_hu21_sigma_sfr_ratio() * HU21_U_UV0 / HABING_EGY_DENSITY_6_13P6EV_CGS, G0_FLOOR_Z0);
        in->G0 = g0; in->G0_LW = g0; in->G0_dust = g0;
#if defined(COSMIC_RAY_FLUID)
        chem_zeta_from_crfluid(target, in); /* transported CRs win over the SFR scaling */
#elif defined(CR_SCALE_WITH_G0)
        in->cosmic_ray_ion_rate = g0 * HABING_EGY_DENSITY_6_13P6EV_CGS / HU21_U_UV0 * All.CosmicRayIonRate; /* zeta follows the field, floor included */
#endif
    }
#endif

#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    double u_Hab_FUV = HABING_EGY_DENSITY_6_13P6EV_CGS;
    double fac_flux2energy = All.cf_a2inv / (4.*M_PI*C_LIGHT_CGS * pow(UNIT_LENGTH_IN_CGS, 2)); /* luminosity flux to energy density */

    double UV_flux_tot = 0.0;
    double LW_flux_tot = 0.0;
    double UV_flux_min_pix = G0_FLOOR_BACKGROUND / NPIX / (fac_flux2energy / u_Hab_FUV); /* the fixed background floor G0_FLOOR_BACKGROUND */
    double LW_flux_min_pix = 0.1 * UV_flux_min_pix;
    for(i = 0; i < NPIX; i++) {
#if defined(RT_TREECOL_STELLAR_PIXELS_PREATTENUATED) && !defined(RADTRANSFER)
        in->pix_att[i] = (CellP[target].UV_flux[i] < UV_flux_min_pix) ? 1. : 0.; /* TreeRay: floor pixels take the TreeCol column in calc_photo */
#endif
        CellP[target].UV_flux[i] = DMAX(CellP[target].UV_flux[i], UV_flux_min_pix);
        CellP[target].LW_flux[i] = DMAX(CellP[target].LW_flux[i], LW_flux_min_pix);
        UV_flux_tot += CellP[target].UV_flux[i];
        LW_flux_tot += CellP[target].LW_flux[i];
    }

    double u_nuv36 = 0, u_opt = 0; int has_nuv36 = 0, has_opt = 0;
#if defined(GALSF_RESOLVEDISM_NUV_VARIABLE) && !defined(TREE_RAY) && (defined(GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT) || defined(GALSF_RESOLVEDISM_CELL_FLUX_6_8EV_TOTAL))
    { /* 3.4-6 eV: NUV_flux minus its 6-8 eV part (NUV_flux is 3.4-6 eV with disjoint bands) */
        double s = 0; for(i = 0; i < NPIX; i++) {s += CellP[target].NUV_flux[i];}
#ifdef GALSF_RESOLVEDISM_CELL_FLUX_6_8EV_TOTAL
        s -= CellP[target].F68_flux_tot;
#endif
        u_nuv36 = DMAX(s, 0.) * fac_flux2energy; has_nuv36 = 1;
    }
#endif
#if defined(GALSF_RESOLVEDISM_OPT_VARIABLE) && !defined(TREE_RAY)
    { double s = 0; for(i = 0; i < NPIX; i++) {s += CellP[target].OPT_flux[i];} u_opt = s * fac_flux2energy; has_opt = 1; }
#endif
    struct ChemFUVField fuv = chem_fuv_field_from_band_energy(UV_flux_tot * fac_flux2energy, u_Hab_FUV, LW_flux_tot * fac_flux2energy, u_nuv36, u_opt, has_nuv36, has_opt, G0_FLOOR_BACKGROUND);
    double G0_tot = fuv.G0;
    double G0_LW  = fuv.G0_LW;

    /* For cosmological runs: add metagalactic FUV background floor from TREECOOL */
    if(All.ComovingIntegrationOn) {
        double uvb_gJH0 = 0;
        get_uvb_rates(&uvb_gJH0, NULL, NULL, NULL, NULL, NULL);
        double G0_uvb = uvb_gJH0 / 2.29e-10; /* convert Gamma_HI to G0 in Habing (FIRE convention) */
        if(G0_tot < G0_uvb) G0_tot = G0_uvb;
        if(G0_LW < 0.1 * G0_uvb) G0_LW = 0.1 * G0_uvb; /* LW ~ 10% of FUV for metagalactic spectrum */
    }

    in->G0 = G0_tot;
    CellP[target].G0 = G0_tot;
    in->G0_LW = G0_LW;
    CellP[target].G0_LW = G0_LW;
    in->G0_dust = fuv.G0_dust + (G0_tot - fuv.G0); /* a UVB raise of G0 counts ISRF-shaped */
#ifdef SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS
    { /* stellar FUV = pixel flux above the floor; optical and NUV are stellar only */
        double s = 0; for(i = 0; i < NPIX; i++) {s += DMAX(CellP[target].UV_flux[i] - UV_flux_min_pix, 0.);}
        double u_fuv_star = s * fac_flux2energy;
        in->hm_detach_stellar = sgchem_hminus_rate_from_bands(u_opt, u_nuv36, u_fuv_star);
        in->G0_hm_isrf = DMAX(G0_tot - u_fuv_star / u_Hab_FUV, 0.);
    }
#endif

#ifdef COSMIC_RAY_FLUID
    chem_zeta_from_crfluid(target, in);
#elif defined(CR_SCALE_WITH_G0)
    in->cosmic_ray_ion_rate = DMAX(1e-21, DMIN(2e-16, (in->G0 / 1.7) * All.CosmicRayIonRate));
#endif
    CellP[target].CR_ionization_rate = in->cosmic_ray_ion_rate;
#endif /* GALSF_RESOLVEDISM_G0_VARIABLE */

    /* [orig sgchem.cc:382-384] Default RT photoionization rates to zero */
    in->rt_phot_HI = in->rt_phot_HeI = in->rt_phot_HeII = 0;
    in->rt_heat_HI = in->rt_heat_HeI = in->rt_heat_HeII = 0;
    in->rt_phot_H2 = in->rt_heat_H2 = 0;
    /* Mirror of the init-time COOLIC.irad_heat default (sgchem_init sets 0; the
     * pre-refactor per-cell path only ever wrote it in the cosmological branch
     * below, so in non-cosmological runs the committed 0 == the value the COMMON
     * block held anyway — bit-identical). */
    in->irad_heat = 0;

#if defined(RADTRANSFER)
    /* [orig sgchem.cc:386-483] */
    { /* M1 RT active: compute G0, G0_LW, and photoionization rates from radiation field */
        double rho_code = CellP[target].Density * All.cf_a3inv;
        /* Habing normalizations for M1 RT bands [erg/cm^3].
           FUV = 8-13.6 eV (narrower than tree-ray 6-13.6), LW = 11.2-13.6 eV */
        double u_Hab_FUV_M1 = HABING_EGY_DENSITY_8_13P6EV_CGS, u_Hab_LW = HABING_EGY_DENSITY_11P2_13P6EV_CGS;

        /* Convert Rad_E_gamma (extensive: total energy per particle) to physical energy density (erg/cm^3):
           u_rad = Rad_E_gamma / V_i = Rad_E_gamma * Density / Mass  [code energy/volume]
           u_rad_cgs = u_rad * UNIT_PRESSURE_IN_CGS */
        double fac_to_cgs = (rho_code / P[target].Mass) * UNIT_PRESSURE_IN_CGS;

#if defined(RT_PHOTOELECTRIC)
        double u_PE_cgs  = CellP[target].Rad_E_gamma[RT_FREQ_BIN_PHOTOELECTRIC] * fac_to_cgs;
#else
        double u_PE_cgs  = 0;
#endif
#if defined(RT_LYMAN_WERNER)
        double u_LW_cgs  = CellP[target].Rad_E_gamma[RT_FREQ_BIN_LYMAN_WERNER] * fac_to_cgs;
#else
        double u_LW_cgs  = 0;
#endif
#if defined(RT_NUV)
        double u_NUV_cgs = CellP[target].Rad_E_gamma[RT_FREQ_BIN_NUV] * fac_to_cgs;
#else
        double u_NUV_cgs = 0;
#endif
#ifdef RT_TREECOL_STELLAR_PIXELS_PREATTENUATED
        /* Stella M1 hand-off as TREE_RAD: G0 = u(6-13.6 eV)/u_Hab, G0_LW = u_LW/u_Hab_LW, same per-pixel floors (G0_FLOOR_BACKGROUND); stellar pixels arrive attenuated (pix_att=0) */
        double u_Hab_FUV = HABING_EGY_DENSITY_6_13P6EV_CGS;
        struct ChemFUVField fuv = chem_fuv_field_from_band_energy(u_NUV_cgs + u_PE_cgs, u_Hab_FUV, u_LW_cgs, 0, 0, 0, 0, 0); /* stellar field unscaled; the fixed floor */
        double G0_star = fuv.G0;
        double G0_LW_star = fuv.G0_LW;
        /* direction split: (1-f) isotropic + f from the pixel facing the M1 flux source */
        double f_beam = 0; long ipix_src = 0;
#if defined(RT_EVOLVE_FLUX)
        {
            Vec3<double> F_fuv = CellP[target].Rad_Flux[RT_FREQ_BIN_PHOTOELECTRIC];
            double E_fuv = CellP[target].Rad_E_gamma[RT_FREQ_BIN_PHOTOELECTRIC];
#if defined(RT_NUV)
            F_fuv += CellP[target].Rad_Flux[RT_FREQ_BIN_NUV]; E_fuv += CellP[target].Rad_E_gamma[RT_FREQ_BIN_NUV];
#endif
            double Fmag = sqrt(F_fuv.norm_sq());
            if(Fmag > 0 && E_fuv > 0) {
                f_beam = DMIN(1., Fmag / (C_LIGHT_CODE_REDUCED * E_fuv));
                double v_src[3] = {-F_fuv[0], -F_fuv[1], -F_fuv[2]}; /* radiation flows away from its source */
                vec2pix_ring(NSIDE, v_src, &ipix_src);
            }
        }
#endif
        double G0_floor_pix = G0_FLOOR_BACKGROUND / NPIX;
        double G0_LW_floor_pix = 0.1 * G0_floor_pix * (u_Hab_FUV / u_Hab_LW); /* TREE_RAD: LW_flux_min_pix = 0.1 UV_flux_min_pix */
        double G0_tot = 0, G0_LW_tot = 0, g_pix[NPIX];
        for(i = 0; i < NPIX; i++) {
            double w_dir = (1. - f_beam) / NPIX + ((i == ipix_src) ? f_beam : 0.);
            double s_uv = G0_star * w_dir, s_lw = G0_LW_star * w_dir;
            in->pix_att[i] = (s_uv < G0_floor_pix) ? 1. : 0.;
            g_pix[i] = DMAX(s_uv, G0_floor_pix);
            G0_tot += g_pix[i];
            G0_LW_tot += DMAX(s_lw, G0_LW_floor_pix);
        }
        for(i = 0; i < NPIX; i++) {in->fac_uv[i] = (G0_tot > 0) ? g_pix[i] / G0_tot : 1. / NPIX;} /* zero field: uniform weights */
        in->G0 = G0_tot;
        in->G0_LW = G0_LW_tot;
#if defined(RT_OPTICAL_NIR)
        in->G0_dust = chem_grain_heating_g0(G0_tot, 0, CellP[target].Rad_E_gamma[RT_FREQ_BIN_OPTICAL_NIR] * fac_to_cgs, 0, 1, G0_FLOOR_BACKGROUND); /* M1 NUV bin is 6-8 eV: 3.4-6 eV ISRF-shaped */
#else
        in->G0_dust = G0_tot; /* no 3.4-6 eV or optical band: ISRF-shaped grain heating */
#endif
        CellP[target].G0    = in->G0;
        CellP[target].G0_LW = in->G0_LW;
#else
        /* G0: FUV field (8-13.6 eV, already includes LW) in Habing units — drives the
           molecular photochemistry (H2/CO dissociation, C ionization).
           FLOOR (2026-07-04, Uli): use the SAME floor as the tree-column/G0_VARIABLE path
           (G0_FLOOR_BACKGROUND = 0.324e-2; see UV_flux_min_pix above), so
           M1 and subgrid share one far-field floor. RT_ISRF_BACKGROUND must be OFF —
           the diffuse field is represented by this floor, identically in both schemes. */
        double G0_floor_treerad = G0_FLOOR_BACKGROUND;
#if defined(RT_OPTICAL_NIR)
        double u_OPT_cgs = CellP[target].Rad_E_gamma[RT_FREQ_BIN_OPTICAL_NIR] * fac_to_cgs;
#else
        double u_OPT_cgs = 0;
#endif
        double u_nuv36 = DMAX(u_NUV_cgs - u_PE_cgs / u_Hab_FUV_M1 * HABING_EGY_DENSITY_6_8EV_CGS, 0.); /* NUV bin 3.4-8 eV minus a Draine-shaped 6-8 eV part */
#if defined(RT_NUV)
        int has_nuv36 = 1;
#else
        int has_nuv36 = 0;
#endif
#if defined(RT_OPTICAL_NIR)
        int has_opt = 1;
#else
        int has_opt = 0;
#endif
        struct ChemFUVField fuv = chem_fuv_field_from_band_energy(u_PE_cgs, u_Hab_FUV_M1, u_LW_cgs, u_nuv36, u_OPT_cgs, has_nuv36, has_opt, G0_floor_treerad);
        in->G0    = DMAX(fuv.G0, G0_floor_treerad);
        /* G0_LW: LW field (11.2-13.6 eV) in its own Habing units; the tree path floors LW at 10% of the FUV floor */
        in->G0_LW = DMAX(fuv.G0_LW, 0.1 * G0_floor_treerad);
        /* G0_dust: dust-temperature field only (chem_cool_util.cc ISRF grain heating); gas PE heating uses G0 (chem_calc_photo.cc G_dust) */
        in->G0_dust = DMAX(fuv.G0_dust, G0_floor_treerad); /* same tree-path floor (G0_dust=G0_tot there) */

        /* Store the M1 FUV/LW field back to the cell so it is OUTPUT and inspectable,
           mirroring the subgrid G0_VARIABLE path (CellP.G0/.G0_LW at orig lines 345/347).
           Without this the M1 G0/G0_LW were computed, fed to the chemistry, and thrown
           away — invisible in snapshots and impossible to validate against the tree path
           (2026-07-04). Fields live under G0_VARIABLE||RADTRANSFER (cell_data.h). */
        CellP[target].G0    = in->G0;
        CellP[target].G0_LW = in->G0_LW;
#endif /* RT_TREECOL_STELLAR_PIXELS_PREATTENUATED */

#if defined(RT_CHEM_PHOTOION)
        /* Compute per-band photoionization rates [s^-1] and heating rates [erg s^-1 per atom]
           Gamma_X = c * (u_rad / E_photon) * sigma_X   where all quantities in CGS */
        double fac_sigma = UNIT_LENGTH_IN_CGS * UNIT_LENGTH_IN_CGS; /* convert code sigma to cm^2 */
        { /* HI band */
            double u_cgs = CellP[target].Rad_E_gamma[RT_FREQ_BIN_H0] * fac_to_cgs;
            double E_phot = rt_nu_eff_eV[RT_FREQ_BIN_H0] * ELECTRONVOLT_IN_ERGS;
            double sigma  = rt_ion_sigma_HI[RT_FREQ_BIN_H0] * fac_sigma;
            double Gamma  = C_LIGHT_CGS * (u_cgs / E_phot) * sigma;
            in->rt_phot_HI = Gamma;
            in->rt_heat_HI = Gamma * (rt_nu_eff_eV[RT_FREQ_BIN_H0] - 13.6) * ELECTRONVOLT_IN_ERGS;
#if defined(SGCHEM_EUV_H2)
            double r_h2 = sgchem_h2_euv_ratio(rt_nu_eff_eV[RT_FREQ_BIN_H0], RT_H0_BAND_TOP_EV); /* same ratio as rt_kappa */
            in->rt_phot_H2 = r_h2 * Gamma;
            in->rt_heat_H2 = r_h2 * Gamma * DMAX(rt_nu_eff_eV[RT_FREQ_BIN_H0] - 15.2, 0.0) * ELECTRONVOLT_IN_ERGS;
#endif
        }
#if defined(RT_PHOTOION_MULTIFREQUENCY)
        { /* HeI band */
            double u_cgs = CellP[target].Rad_E_gamma[RT_FREQ_BIN_He0] * fac_to_cgs;
            double E_phot = rt_nu_eff_eV[RT_FREQ_BIN_He0] * ELECTRONVOLT_IN_ERGS;
            double sigma  = rt_ion_sigma_HeI[RT_FREQ_BIN_He0] * fac_sigma;
            double Gamma  = C_LIGHT_CGS * (u_cgs / E_phot) * sigma;
            in->rt_phot_HeI = Gamma;
            in->rt_heat_HeI = Gamma * (rt_nu_eff_eV[RT_FREQ_BIN_He0] - 24.6) * ELECTRONVOLT_IN_ERGS;
        }
        { /* HeII band */
            double u_cgs = CellP[target].Rad_E_gamma[RT_FREQ_BIN_He1] * fac_to_cgs;
            double E_phot = rt_nu_eff_eV[RT_FREQ_BIN_He1] * ELECTRONVOLT_IN_ERGS;
            double sigma  = rt_ion_sigma_HeII[RT_FREQ_BIN_He1] * fac_sigma;
            double Gamma  = C_LIGHT_CGS * (u_cgs / E_phot) * sigma;
            in->rt_phot_HeII = Gamma;
            in->rt_heat_HeII = Gamma * (rt_nu_eff_eV[RT_FREQ_BIN_He1] - 54.4) * ELECTRONVOLT_IN_ERGS;
        }
#endif /* RT_PHOTOION_MULTIFREQUENCY */
#endif /* RT_CHEM_PHOTOION */

        /* CR ionization in M1 mode: the GALSF_RESOLVEDISM_G0_VARIABLE block that
           normally couples the CR fluid to the chemistry is compiled OUT under
           RADTRANSFER (mutually exclusive), so it MUST be replicated here — otherwise
           the network silently falls back to the fixed default CosmicRayIonRate. */
#if defined(COSMIC_RAY_FLUID)
        chem_zeta_from_crfluid(target, in);
#elif defined(CR_SCALE_WITH_G0)
        in->cosmic_ray_ion_rate = DMAX(1e-21, DMIN(2e-16, (in->G0 / 1.7) * All.CosmicRayIonRate));
#endif
        CellP[target].CR_ionization_rate = in->cosmic_ray_ion_rate;
    }
#endif /* RADTRANSFER */

#ifdef TREE_RAY_PI
    /* [orig sgchem.cc:485-550]
     * TreeRay-PI: photoionization rates from the tree-transported ionizing bands.
     * Mirrors the M1 consumption above: Gamma_X = sigma_X * F_b / E_b per band,
     * summed over bands; heating = excess energy above threshold per ionization.
     * F_b = Sum_pix Ion_flux (stored as L[erg/s]/r_code^2) / (4pi * UNIT_LENGTH^2)
     * -> erg/s/cm^2 (a2inv for comoving). The cosmological UVB floor below still
     * applies on top, exactly as for M1. */
    {
        int b_pi, p_pi;
        double gHI = 0, hHI = 0, gH2 = 0, hH2 = 0;
#ifdef TREERAY_PI_HE
        double gHeI = 0, hHeI = 0, gHeII = 0, hHeII = 0;
#endif
        if(TRPI_bands_ready) {
            double fconv = All.cf_a2inv / (4.0 * M_PI * UNIT_LENGTH_IN_CGS * UNIT_LENGTH_IN_CGS);
            /* photon-conserving limiter (Abel & Wandelt 99): a tau>>1 cell may not ionize
             * more atoms than the photons entering it. The tree path has no source
             * depletion, so without this an over-ionized front cell strips its own
             * shielding and the front runs away (measured tau_cell ~ 400 at 1.4 pc). */
            double rho_c  = CellP[target].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS;
            double L_c    = pow(P[target].Mass * UNIT_MASS_IN_CGS / rho_c, 1.0/3.0);
            double nH_c   = HYDROGEN_MASSFRAC * rho_c / PROTONMASS_CGS;
#if defined(SGCHEM_EUV_H2) && (N_TRPI_BANDS == 1)
            double xH2_c  = CellP[target].TracAbund[IH2];
            double nHI_c  = (DMAX(0.0, 1.0 - CellP[target].TracAbund[IHP] - 2.0 * xH2_c) + TRPI_H2_per_HI * xH2_c) * nH_c; /* HI-equivalent, as the tree column */
#else
            double nHI_c  = DMAX(0.0, 1.0 - CellP[target].TracAbund[IHP]) * nH_c;
#endif
#ifdef TREERAY_PI_HE
            double nHeII_c  = CellP[target].TracAbund[IHEP]  * nH_c;
            double nHeIII_c = CellP[target].TracAbund[IHEPP] * nH_c;
            double nHe_c    = (1.0 - HYDROGEN_MASSFRAC - P[target].Metallicity[0]) * rho_c / (4.0 * PROTONMASS_CGS);
            double nHeI_c   = DMAX(0.0, nHe_c - nHeII_c - nHeIII_c);
#endif
            for(b_pi = 0; b_pi < N_TRPI_BANDS; b_pi++) {
                double F_b = 0; for(p_pi = 0; p_pi < NPIX; p_pi++) {F_b += CellP[target].Ion_flux[b_pi*NPIX + p_pi];}
                F_b *= fconv;                                   /* erg/s/cm^2 */
                if(F_b <= 0) continue;
                double tau_c = TRPI_sigma_HI[b_pi] * nHI_c * L_c;
#ifdef TREERAY_PI_HE
                tau_c += (TRPI_sigma_HeI[b_pi] * nHeI_c + TRPI_sigma_HeII[b_pi] * nHeII_c) * L_c;
#endif
                double fpc = (tau_c > 1.0e-4) ? (1.0 - exp(-tau_c)) / tau_c : 1.0;
                double E_b = TRPI_Eev[b_pi] * ELECTRONVOLT_IN_ERGS;
                double G_b = fpc * TRPI_sigma_HI[b_pi] * F_b / E_b;   /* s^-1 per HI atom */
                gHI += G_b; hHI += G_b * DMAX(TRPI_Eev[b_pi] - 13.6, 0.0) * ELECTRONVOLT_IN_ERGS;
#if defined(SGCHEM_EUV_H2) && (N_TRPI_BANDS == 1)
                gH2 += TRPI_H2_per_HI * G_b; hH2 += TRPI_H2_per_HI * G_b * DMAX(TRPI_Eev[b_pi] - 15.2, 0.0) * ELECTRONVOLT_IN_ERGS;
#endif
#ifdef TREERAY_PI_HE
                double GheI = fpc * TRPI_sigma_HeI[b_pi] * F_b / E_b;
                gHeI += GheI; hHeI += GheI * DMAX(TRPI_Eev[b_pi] - 24.6, 0.0) * ELECTRONVOLT_IN_ERGS;
                double GheII = fpc * TRPI_sigma_HeII[b_pi] * F_b / E_b;
                gHeII += GheII; hHeII += GheII * DMAX(TRPI_Eev[b_pi] - 54.4, 0.0) * ELECTRONVOLT_IN_ERGS;
#endif
            }
        }
        in->rt_phot_HI = gHI; in->rt_heat_HI = hHI;
        in->rt_phot_H2 = gH2; in->rt_heat_H2 = hH2;
#ifdef TREERAY_PI_HE
        in->rt_phot_HeI = gHeI; in->rt_heat_HeI = hHeI;
        in->rt_phot_HeII = gHeII; in->rt_heat_HeII = hHeII;
#endif
#if defined(GALSF_RESOLVEDISM_ISOLATED_FB_TEST)
        /* single-cell time series: the definitive He ratchet-vs-reset probe */
        if(P[target].ID == 61225) {
            printf("TRPICELL t=%.6e mode=%d gHI=%.3e gHeI=%.3e xHP_in=%.6e xHeP_in=%.6e\n",
                   All.Time, in->mode, gHI,
#ifdef TREERAY_PI_HE
                   gHeI,
#else
                   0.0,
#endif
                   (double)CellP[target].TracAbund[IHP], (double)CellP[target].TracAbund[IHEP]); fflush(stdout);
        }
        static int trpidbg_n = 0;
        if(gHI > 1e-13 && trpidbg_n < 250 && (trpidbg_n++, 1)) {  /* cells INSIDE the ionized zone only */
            double F0=0,F1=0; for(p_pi=0;p_pi<NPIX;p_pi++){F0+=CellP[target].Ion_flux[0*NPIX+p_pi];
#if (N_TRPI_BANDS > 1)
                F1+=CellP[target].Ion_flux[1*NPIX+p_pi];
#endif
            }
            printf("TRPIDBG id=%llu pos=%.5f,%.5f,%.5f gHI=%.3e gHeI=%.3e F0=%.3e F1=%.3e ready=%d\n",
                   (unsigned long long)P[target].ID, P[target].Pos[0], P[target].Pos[1], P[target].Pos[2], gHI,
#ifdef TREERAY_PI_HE
                   gHeI,
#else
                   0.0,
#endif
                   F0, F1, TRPI_bands_ready); fflush(stdout);
        }
#endif
    }
#endif /* TREE_RAY_PI */

    /* [orig sgchem.cc:552-566]
       Cosmological UVB floor: applied AFTER RT and G0_VARIABLE so it acts as a minimum.
       Adds metagalactic photoionization + photoheating rates from TREECOOL (FG2020).
       Compatible with RT (additive) and G0_VARIABLE (floor). */
    if(All.ComovingIntegrationOn) {
        double uvb_gJH0=0, uvb_gJHe0=0, uvb_gJHep=0, uvb_epsH0=0, uvb_epsHe0=0, uvb_epsHep=0;
        get_uvb_rates(&uvb_gJH0, &uvb_gJHe0, &uvb_gJHep, &uvb_epsH0, &uvb_epsHe0, &uvb_epsHep);
#ifdef SGCHEM_UVB_TREECOL_SHIELDING
        {
            double f_gamma[3], f_heat[3];
            chem_uvb_treecol_shielding(target, f_gamma, f_heat);
            uvb_gJH0 *= f_gamma[0]; uvb_gJHe0 *= f_gamma[1]; uvb_gJHep *= f_gamma[2];
            uvb_epsH0 *= f_heat[0]; uvb_epsHe0 *= f_heat[1]; uvb_epsHep *= f_heat[2];
        }
#endif
        /* Photoionization: add UVB as floor (RT may have set higher local values) */
        if(in->rt_phot_HI   < uvb_gJH0)  in->rt_phot_HI   = uvb_gJH0;
        if(in->rt_phot_HeI  < uvb_gJHe0) in->rt_phot_HeI  = uvb_gJHe0;
        if(in->rt_phot_HeII < uvb_gJHep) in->rt_phot_HeII = uvb_gJHep;
        if(in->rt_heat_HI   < uvb_epsH0)  in->rt_heat_HI   = uvb_epsH0;
        if(in->rt_heat_HeI  < uvb_epsHe0) in->rt_heat_HeI  = uvb_epsHe0;
        if(in->rt_heat_HeII < uvb_epsHep) in->rt_heat_HeII = uvb_epsHep;
        in->irad_heat = 1;
    }

    /* [orig sgchem.cc:568-575] Set correct dust temperature in coolr common block */
#if defined(RT_INFRARED)
    /* M1 solver owns the dust temperature — feed it into SGCHEM so gas-dust
       coupling (R1) and H2 formation on dust use the transported value */
    in->tdust = CellP[target].Dust_Temperature;
#else
    in->tdust = CellP[target].DustTemp;
#endif

    /* [orig sgchem.cc:577-581]
       'energy' is internal energy density, NOT specific internal energy [in code units] */
    energy = rho * in->u_code;
    if(energy < rho * All.MinEgySpec) {
        energy = rho * All.MinEgySpec;
    }

    /* [orig sgchem.cc:583-591] Convert to cgs units */
    rho      *= UNIT_DENSITY_IN_CGS;
    timestep *= UNIT_TIME_IN_CGS;
    energy   *= UNIT_ENERGY_IN_CGS / pow(UNIT_LENGTH_IN_CGS, 3);
    dl       *= UNIT_LENGTH_IN_CGS;
    divv     *= UNIT_VEL_IN_CGS / UNIT_LENGTH_IN_CGS;
    for(i = 0; i < TRAC_NUM; i++) {
        in->abundances[i] = CellP[target].TracAbund[i];
    }
#ifdef GALSF_SGCHEM_VARIABLE_XH_AND_ABHE
    /* [orig sgchem.cc:592-599] */
    {
        double X_H_local  = DMAX(P[target].Metallicity[MET_OF(ELEM_H)],  1e-10);
        double X_He_local = DMAX(P[target].Metallicity[MET_OF(ELEM_He)], 0.0);
        in->X_H_chem = X_H_local;
        in->abhe     = X_He_local / (4.0 * X_H_local);
        yn = rho * X_H_local / PROTONMASS_CGS;
    }
#else
    /* [orig sgchem.cc:601] fixed composition: CHEM_COMP is Fortran-owned
     * (coolinmo default from the ABHE macro).  Mirror it READ-ONLY into the
     * struct for the He/D pool clamps in do_sgchem_step; commit does NOT
     * write it back in this configuration. */
#ifndef SGCHEM_FORTRAN
    in->abhe     = chem_cxx_abhe_default();
    in->X_H_chem = chem_cxx_xh_default();
#else
    in->abhe     = CHEM_COMP.abhe;
    in->X_H_chem = CHEM_COMP.X_H_chem;
#endif
    yn = rho / ((1.0 + 4.0 * ABHE) * PROTONMASS_CGS); /* number density of hydrogen only */
#endif
#ifdef RT_TREECOL_STELLAR_PIXELS_PREATTENUATED
    in->NH_cell = 0;
#if defined(RADTRANSFER)
    in->NH_cell = 0.5 * yn * cbrt(P[target].Mass / (CellP[target].Density * All.cf_a3inv)) * UNIT_LENGTH_IN_CGS; /* half-cell column: unresolved in-cell attenuation */
#endif
#endif

    /* [orig sgchem.cc:604-618]  NOTE: rpar[3..6] are deliberately left
     * unset, exactly as the pre-refactor stack array was — with iphoto=6 the
     * Fortran loads rpar(5) into column_est/NH2 locals but never uses them
     * (calc_photo.F:140,391; only iphoto=4/5 or H2_FORM_TEST consume it). */
    in->rpar[0] = yn;
    in->rpar[1] = dl;
    in->rpar[2] = divv;
    abh2 = in->abundances[IH2];
#if CHEMISTRYNETWORK == 1 || CHEMISTRYNETWORK == 17
    abhd = in->abundances[IHD];
#else
    abhd = 0.0;
#endif
#if CHEMISTRYNETWORK != 4
    abco = in->abundances[ICO];
#else
    abco = 0.0;
#endif
    abe = in->abundances[IHP];

    /* [orig sgchem.cc:620-621] entry temperature (CALC_TEMP is a pure
     * lookup: init-time temp/gamma tables + explicit arguments only) */
    ekn = energy / (BOLTZMANN_CGS * (1.0 + ABHE - abh2 + abe) * yn);
#if CHEMISTRYNETWORK == 18
    temp = chem_cxx_net18_temp(in->abundances, energy, yn, in->abhe);  /* all ions and electrons */
#elif !defined(SGCHEM_FORTRAN)
    temp = chem_cxx_calc_temp(abh2, in->abhe, ekn);  /* this cell's abhe (Fortran reads the last committed one) */
#else
    CALC_TEMP(&abh2, &ekn, &temp);
#endif
    /* (the mode==2 early return [orig sgchem.cc:622] is taken by
     *  do_sgchem_step right after this function returns; the remaining
     *  gathering below only fills the struct — no observable state — so
     *  computing it unconditionally is bit-identical) */

    /* --- Hot-gas dust zero (2026-07-04, Uli) --------------------------------
     * [orig sgchem.cc:624-634]
     * The DGR~Z proxy is an ISM (high-column) relation and must not hand the
     * network dust in HOT gas: fresh SN/PISN ejecta has no condensed dust yet,
     * and in the hot phase grains are sputtered/sublimated away.  Zero the
     * chemistry-input DGR for T > 1e5 K (matches the network's own temp<1d5
     * dust-block gate).  NOTE deliberately a GAS-temperature threshold in the
     * sputtering regime, NOT T_sub~1.5e3 K: WNM at ~8e3 K carries COLD dust
     * (T_dust~15 K; sublimation is a dust-temperature criterion), and its
     * grain-assisted recombination must survive.  Below 1e5 K the 10x-MW
     * certified-domain cap above still applies.  Stored fields untouched. */
    if(temp > 1.0e5) {in->dust_to_gas_ratio = 0;}
    STELLA_CHECK("dgr_consistent", !(temp > 1.0e5 && CellP[target].Temp > 1.0e5) || resolvedism_cell_DGR_solar(target) == 0,
                 "ID=%llu T=%g Temp_stored=%g DGR_shared=%g", (unsigned long long)P[target].ID, temp, (double)CellP[target].Temp, resolvedism_cell_DGR_solar(target));
#ifdef STELLA_SELFCHECK
    if(temp > 1.0e5 && CellP[target].Temp > 1.0e5) STELLA_CHECK_RAN("dgr_consistent", 1);
#endif


#ifdef RT_TREECOL_DUST_WEIGHTED
    /* [orig sgchem.cc:637-684] */
    for(i = 0; i < NPIX; i++) {
        columni = TREECOL_BINS(target)[TREECOL_GAS][i] * UNIT_DENSITY_IN_CGS * UNIT_LENGTH_IN_CGS * All.cf_a2inv;
#ifdef GALSF_SGCHEM_VARIABLE_XH_AND_ABHE
        NH = columni * in->X_H_chem / PROTONMASS_CGS;
#else
        NH = columni / ((1.0 + 4.0 * ABHE) * PROTONMASS_CGS);
#endif
#if defined(RADTRANSFER) && !(defined(RT_TREECOL_STELLAR_PIXELS_PREATTENUATED) && !defined(SGCHEM_FORTRAN)) /* legacy Fortran keeps the zeroed column */
        /* M1 RT: the radiation transport already applies dust attenuation to the FUV/LW
           bands, so the field handed to the chemistry (Rad_E_gamma -> G0) is ALREADY
           dust-attenuated. The total-H column drives ONLY the dust f_dust in calc_photo
           (iphoto=6, lines 304/307); zero it here so dust is not double-counted. The H2
           and CO self-shielding columns (populated below) are KEPT — M1 continuum
           transport does not capture line self-shielding, so the chemistry must still do it.
           NOTE (TREE_RAY lesson, 2026-07-07): TreeRay does NOT zero these columns — it
           overrides only the per-rate dust factors inside calc_photo (f_dust/f_simp/df25/
           df30 -> 1) and KEEPS chi_isrf(AV): the tree transports stellar sources only,
           so the ISRF background must stay target-side attenuated. Zeroing the columns
           under TREE_RAY broke net-17 chemistry from step zero. */
        in->column_density_projection[i] = 0.0;
#else
        /* VARIABLE-DGR FIX (Uli 2026-07-28): calc_photo computes AV = conv x
         * dust_to_gas_ratio x N -- but the LOCAL DGR cannot multiply the PATH
         * column when DGR varies along the ray (it stays inside the integral).
         * The tree now accumulates the DGR-weighted column (TREECOL_DUST,
         * solar-DGR units, same per-cell DGR recipe as this file via
         * resolvedism_cell_DGR_solar); passing N_eff = N_dust/DGR_local makes
         * the Fortran product exactly conv x N_dust. When the T>1e5 sputter
         * gate (or zero dust) disables dust terms, the value is inert. */
        if(in->dust_to_gas_ratio > 1.0e-10) {
            double coldust_ = TREECOL_BINS(target)[TREECOL_DUST][i] * UNIT_DENSITY_IN_CGS * UNIT_LENGTH_IN_CGS * All.cf_a2inv;
            double NH_dust_;
#ifdef GALSF_SGCHEM_VARIABLE_XH_AND_ABHE
            NH_dust_ = coldust_ * in->X_H_chem / PROTONMASS_CGS;
#else
            NH_dust_ = coldust_ / ((1.0 + 4.0 * ABHE) * PROTONMASS_CGS);
#endif
            in->column_density_projection[i] = NH_dust_ / in->dust_to_gas_ratio;
        } else {
            in->column_density_projection[i] = NH;
        }
#endif
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && !defined(RADTRANSFER)
        in->fac_uv[i] = (UV_flux_tot > 0) ? CellP[target].UV_flux[i] / UV_flux_tot : 1. / NPIX; /* zero field: uniform weights */
#endif
    }
#endif

#ifdef CR_BACKGROUND_IONRATE_ATTENUATED
    { /* background zeta (chemistry only) attenuated by the TreeCol gas column as STARFORGE: 1 below 1e21 cm^-2, then exp(-Sigma/100 g cm^-2) (1e21 cm^-2 / N_H), pixel mean */
        double f_cr = 0, sigma_0 = 2.23e-3; /* N_H = 1e21 cm^-2 in g cm^-2 */
        for(i = 0; i < NPIX; i++) {
            double sigma = TREECOL_BINS(target)[TREECOL_GAS][i] * UNIT_DENSITY_IN_CGS * UNIT_LENGTH_IN_CGS * All.cf_a2inv;
            f_cr += (sigma < sigma_0) ? 1. : exp(DMAX(-sigma/100., -90.)) * sigma_0 / sigma;
        }
        f_cr /= NPIX;
#ifdef COSMIC_RAY_FLUID
        in->cosmic_ray_ion_rate += All.CosmicRayIonRate * f_cr; /* the CR fluid zeta comes on top */
#else
        in->cosmic_ray_ion_rate = All.CosmicRayIonRate * f_cr;
#endif
#ifdef METALS
        in->cosmic_ray_ion_rate += 1.e-21 * P[target].Metallicity[0] / All.SolarAbundances[0]; /* unshielded radioactive floor, as Get_CosmicRayIonizationRate_cgs */
#if defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
        in->cosmic_ray_ion_rate += 1.e-19 * P[target].Metallicity[MET_OF(ELEM_Fe)] / resolvedism_solar_massfrac[ELEM_Fe];
#endif
#endif
        CellP[target].CR_ionization_rate = in->cosmic_ray_ion_rate;
    }
#endif

#if defined(RT_TREECOL_H2_CO) && !defined(RT_TREECOL_DUST_WEIGHTED)
    /* [orig sgchem.cc:686-693]
       M1 (RADTRANSFER) + standalone H2/CO line self-shielding: there is NO total-H
       TreeCol dust column (off -- the FUV-G0 dust walk is M1's job, and M1 already
       dust-attenuated the continuum). Zero the dust column so calc_photo's f_dust and
       the df* dust factors compute at AV=0 (no double-counting). The H2/CO line-shield
       columns are populated below and DO drive the target-side self-shielding. */
    for(i = 0; i < NPIX; i++) { in->column_density_projection[i] = 0.0; }
#endif

#ifdef RT_TREECOL_H2_CO
    /* [orig sgchem.cc:695-713] */
    for(i = 0; i < NPIX; i++) {
        columni = TREECOL_BINS(target)[TREECOL_H2][i] * UNIT_DENSITY_IN_CGS * UNIT_LENGTH_IN_CGS * All.cf_a2inv;
        NH2 = columni / (2.0 * PROTONMASS_CGS);
        in->column_density_projection_h2[i] = NH2;
    }

#if CHEMISTRYNETWORK != 1 && CHEMISTRYNETWORK != 4
    for(i = 0; i < NPIX; i++) {
        columni = TREECOL_BINS(target)[TREECOL_CO][i] * UNIT_DENSITY_IN_CGS * UNIT_LENGTH_IN_CGS * All.cf_a2inv;
        NCO = columni / (28.0 * PROTONMASS_CGS);
        in->column_density_projection_co[i] = NCO;
    }
#else
    for(i = 0; i < NPIX; i++) {
        in->column_density_projection_co[i] = 0.0;
    }
#endif
#endif /* RT_TREECOL_H2_CO */


    /* [orig sgchem.cc:716-721] Switch off chemistry for high-density particles */
    in->no_chem = 0;

    in->column_est = 0.0;

    in->pdv_term = 0.;

    /* ---- store the remaining per-cell scalars into the seam struct ---- */
    in->rho_cgs      = rho;
    in->timestep_cgs = timestep;
    in->divv_cgs     = divv;
    in->energy_cgs   = energy;
    in->dl_cgs       = dl;
    in->yn           = yn;
    in->ekn          = ekn;
    in->temp         = temp;
    in->abh2         = abh2;
    in->abhd         = abhd;
    in->abco         = abco;
    in->abe          = abe;
#if defined(SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR) && !defined(COSMIC_RAY_FLUID)
    if(!All.StarFormationHasSetIn) /* no cosmic rays before the first star: exactly zero, not the lower limit of the scaled rate */
    {
        in->cosmic_ray_ion_rate = 0;
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) || defined(RADTRANSFER)
        CellP[target].CR_ionization_rate = 0;
#endif
    }
#endif
}


/* =========================================================================
 * chem_commit_to_fortran: the ONLY writer of per-cell COMMON-block state.
 * Field-by-field copy of the final values computed by chem_fill_inputs;
 * the compile guards reproduce EXACTLY the set of COMMON members the
 * pre-refactor per-cell path wrote under each configuration (fields the
 * original never wrote — e.g. CHEM_COMP without VARIABLE_XH_AND_ABHE, or
 * G0_dust without G0_VARIABLE/RADTRANSFER — stay Fortran-owned).
 * ========================================================================= */
#ifdef SGCHEM_FORTRAN
/* per-cell COMMON values after sgchem_init; every cell starts from them on every thread (no copyin needed) */
static struct chem_coolrc_t chem_coolrc_init;
static struct chem_coolic_t chem_coolic_init;

void chem_percell_snapshot(void) {chem_coolrc_init = COOLRC; chem_coolic_init = COOLIC;}

void chem_commit_to_fortran(const struct ChemInputs *in)
{
    int i;

    COOLRC = chem_coolrc_init;
    COOLIC = chem_coolic_init;

    COOLRC.redshift = in->redshift;                       /* [orig sgchem.cc:174/176] */

    COOLRC.abundc  = in->abundc;                          /* [orig sgchem.cc:208-214/263-265] */
    COOLRC.abundo  = in->abundo;
    COOLRC.abundsi = in->abundsi;
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
    COOLRC.abundN  = in->abundN;                          /* [orig sgchem.cc:216] */
#ifdef WSS_CIE_COOL
    for(i = 0; i < 12; i++) {COOLRC.Zmass[i] = in->Zmass[i];}  /* [orig sgchem.cc:220-231,253-256] */
#endif
#endif
    COOLRC.abundD = in->abundD;                           /* [orig sgchem.cc:267] */
    COOLRC.abundM = in->abundM;

    COOLRC.G0    = in->G0;
    COOLRC.G0_LW = in->G0_LW;
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) || defined(GHOSDT_G0_CR) || defined(RADTRANSFER)
    COOLRC.G0_dust = in->G0_dust;
#endif

    COOLRC.cosmic_ray_ion_rate = in->cosmic_ray_ion_rate;
#if defined(COSMIC_RAY_FLUID) && (defined(GALSF_RESOLVEDISM_G0_VARIABLE) || defined(GHOSDT_G0_CR) || defined(RADTRANSFER))
    COOLRC.cr_energy_density = in->cr_energy_density;
#endif

    COOLRC.rt_phot_HI   = in->rt_phot_HI;                 /* [orig sgchem.cc:383-384,447-465,515-518,559-564] */
    COOLRC.rt_phot_HeI  = in->rt_phot_HeI;
    COOLRC.rt_phot_HeII = in->rt_phot_HeII;
    COOLRC.rt_heat_HI   = in->rt_heat_HI;
    COOLRC.rt_heat_HeI  = in->rt_heat_HeI;
    COOLRC.rt_heat_HeII = in->rt_heat_HeII;

    COOLRC.dust_to_gas_ratio = in->dust_to_gas_ratio;     /* [orig sgchem.cc:279-308,634] */
    COOLRC.tdust             = in->tdust;                 /* [orig sgchem.cc:572/574] */
    COOLRC.pdv_term          = in->pdv_term;              /* [orig sgchem.cc:721] */

    COOLIC.id_current = in->id_current;                   /* [orig sgchem.cc:272] */
    COOLIC.no_chem    = in->no_chem;                      /* [orig sgchem.cc:717] */
    COOLIC.irad_heat  = in->irad_heat;                    /* [orig sgchem.cc:565 + init default] */

#ifdef GALSF_SGCHEM_VARIABLE_XH_AND_ABHE
    CHEM_COMP.X_H_chem = in->X_H_chem;                   /* [orig sgchem.cc:596-597] */
    CHEM_COMP.abhe     = in->abhe;
#endif

#if defined(RT_TREECOL_DUST_WEIGHTED) || defined(RT_TREECOL_H2_CO)
    for(i = 0; i < NPIX; i++) {PROJECT.column_density_projection[i] = in->column_density_projection[i];}  /* [orig sgchem.cc:657/675/677/692] */
#if defined(RT_TREECOL_DUST_WEIGHTED) && defined(GALSF_RESOLVEDISM_G0_VARIABLE)
    for(i = 0; i < NPIX; i++) {PROJECT.fac_uv[i] = in->fac_uv[i];}                                        /* [orig sgchem.cc:681] */
#endif
#endif
#ifdef RT_TREECOL_H2_CO
    for(i = 0; i < NPIX; i++) {PROJECT.column_density_projection_h2[i] = in->column_density_projection_h2[i];}  /* [orig sgchem.cc:699] */
    for(i = 0; i < NPIX; i++) {PROJECT.column_density_projection_co[i] = in->column_density_projection_co[i];}  /* [orig sgchem.cc:706/710] */
#endif
}


/* =========================================================================
 * chem_read_outputs: read back the COMMON fields updated by the Fortran
 * solve (CALC_PHOTO_WRAPPER / EVOLVE_ABUNDANCES).  energy + abundances come
 * back through the EVOLVE_ABUNDANCES argument list, not through here.
 * ========================================================================= */
void chem_read_outputs(struct ChemOutputs *out)
{
    int i;
    out->tdust = COOLRC.tdust;                            /* [orig sgchem.cc:924] */
    out->cr_ion_heat = 0;                                 /* not tallied by the Fortran backend */
    for(i = 0; i < 28; i++) {out->lambda[i] = COOLRC.lambda[i];}                  /* [orig sgchem.cc:869-871,956-985] */
    for(i = 0; i < NRATES_CHEM; i++) {out->lambda_chem[i] = COOLRC.lambda_chem[i];}  /* [orig sgchem.cc:875-877] */
#ifdef OUTPUT_SHIELD_FAC
    out->fac_shield_h2   = COOLRC.fac_shield_h2;
    out->fac_shield_dust = COOLRC.fac_shield_dust;        /* [orig sgchem.cc:931] */
#endif
}


#endif /* SGCHEM_FORTRAN */
#endif /* SGCHEM */
