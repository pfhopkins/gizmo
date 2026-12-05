/* C++ implementation: Ulrich Steinwandel (uli@mpa-garching.mpg.de).
   Based on the SGChem Fortran networks by Simon Glover (GNU GPL, as distributed in Arepo). */
// chem_types.h -- shared interface of the SGCHEM C++/CVODE chemistry.
//
// Design:
//  - All per-cell COMMON state is the explicit ChemCell struct,
//    passed to every kernel.  Immutable global tables live in ChemTables (built
//    once at init; thread-safe to share).
//  - Index conventions: species use the 0-based C macros (IH2, IHP, ...); the ODE
//    vector is y[0..TRAC_NUM-1] species + y[TRAC_NUM] = internal energy DENSITY
//    [erg cm^-3].  Rate-table ids keep the Fortran 1-based numbering through the
//    CH(k)/CL(k) accessors so the code reads like the .F source.
//  - All values are double (Fortran REAL*8 everywhere).
#ifndef CHEM_TYPES_H
#define CHEM_TYPES_H

#include <cmath>
#include <math.h>   /* isfinite in the global namespace (GIZMO device code may define it as a macro) */
#ifndef KOKKOS_INLINE_FUNCTION   /* as declarations/macros.h, for the standalone drivers that include these headers alone */
#if defined(__CUDACC__) || defined(__HIPCC__)
#define KOKKOS_INLINE_FUNCTION __host__ __device__ inline
#else
#define KOKKOS_INLINE_FUNCTION inline
#endif
#endif
#ifndef GIZMO_config_H
#include "../../../GIZMO_config.h"   /* CHEMISTRYNETWORK sets the chtab/crphot/cst widths below */
#endif
#include "../sgchem_config.h"   /* NPIX and the chemistry-private switches */

// ---- dimensions (mirror cooling/sgchem/sgchem_consts.h) ----
#define CHEM_NMD     10000
#define CHEM_NCLTAB  76
#if CHEMISTRYNETWORK == 16  /* Gong+17 adds chtab 174-181, crphot 13, cst 92-94 */
#define CHEM_NCHTAB  181
#define CHEM_NCRPHOT 13
#define CHEM_NCONST  94
#else
#define CHEM_NCHTAB  173
#define CHEM_NCRPHOT 12
#define CHEM_NCONST  91
#endif
#define CHEM_NCRTAB  13
#define CHEM_NPHTAB  54
#define CHEM_NRATES  28      /* cool_func radiative rates */
#ifdef NPIX
#define CHEM_NPIX    NPIX    /* the walk's HEALPix pixels (12, 48, 192) */
#else
#define CHEM_NPIX    12      /* one-zone drivers: 12 HEALPix pixels */
#endif
#define CHEM_NETAB_X 21      /* energy table blocks in x = abh2/(1+abhe-abh2) (gamma.h netab_x) */
#define CHEM_ISIZE   (50000 * CHEM_NETAB_X)  /* energy/gamma table rows (gamma.h) */
#define CHEM_ISIZE2  50000   /* eh2 table rows */
#define CHEM_NABN    16      /* ABUND_NUM: cool_func abundance vector */

/* ---- molecular-coolant table dimensions (cool.h:267-341) ---- */
#define CHEM_NTCO        1996
#define CHEM_NCDCO       46
#define CHEM_NTCO_VIB    3901
#define CHEM_NCDCO_VIB   61
#define CHEM_NTH2O       3991
#define CHEM_NCDH2O      91
#define CHEM_NTH2O_VIB   3901
#define CHEM_NCDH2O_VIB  61
#define CHEM_NH2OP       101    /* H2-cooling-ratios.dat is 101 x 101 */
#define CHEM_NWSS        352    /* wss_z_collis.txt rows */
#define CHEM_NHE_TBL     51     /* HeI_tbl / HeII_tbl */
#define CHEM_IMAX_COSS   161
#define CHEM_IMAX_COH2   181
#define CHEM_NCHI        200    /* isrf.h chi tables */
#define CHEM_NHNG        125    /* highn_gamma.h */
#define CHEM_N20_NCIE    201    /* chem_net20_cie.h CHEM20_NCIE */

// ---- physical constants ----
// NOT the decimal values in sgchem_consts.h: those macros are spelled
// `1.38066e-16` etc., i.e. Fortran DEFAULT REAL (single-precision) literals.
// cool.h does `REAL kboltz; parameter (kboltz = BOLTZMANN)`, so the constant is
// rounded to float32 and only then widened to real*8 -- the build carries no
// -fdefault-real-8.  What the running Fortran holds is therefore the float32
// value, up to 5e-8 relative away from the decimal.  Using the exact decimal
// here would silently differ from the Fortran; the values below are
// float32(decimal) widened to double, which is bit-exactly what the Fortran uses.
// Decimal originals: 1.60219e-12, 1.38066e-16, 1.6726e-24, 6.672e-8.
#define CHEM_EV         1.6021899518908755e-12
#define CHEM_KBOLTZ     1.3806599982553653e-16
#define CHEM_PROTONMASS 1.6726000836652178e-24
#define CHEM_GRAVITY    6.6719998415010195e-08
#define CHEM_PI        ((double)3.14159265358979323846f)  /* Fortran PI is a default-REAL literal */
#define CHEM_COOL_EPS  1e-6
#define CHEM_EPS_MAX   1e-4     /* validate_input reject threshold */

// network-dependent compile-time constants are passed at runtime instead:
// net 5: abhe=0.10, TRAC_NUM=3, NRATES_CHEM=6
// net 17: abhe=0.10, TRAC_NUM=7, NRATES_CHEM=22
// nets 15/16: abhe=0.10, TRAC_NUM=9, NRATES_CHEM=6
// net 3: abhe=0.10, TRAC_NUM=19, NRATES_CHEM=23
#define CHEM_NRATES_CHEM_MAX 23

// species slots (0-based, sgchem_consts.h nets 5/17)
#define CIH2   0
#define CIHP   1
#define CICO   2
#define CIHEP  3   /* net 17 only */
#define CIHEPP 4
#define CIDP   5
#define CIHD   6

// nets 15 (NL99) and 16 (Gong+17) species slots (0-based); energy is slot 9
#define C15_IH2   0
#define C15_IHP   1
#define C15_IC    2   /* C+ */
#define C15_ICHX  3
#define C15_IOHX  4
#define C15_ICO   5
#define C15_IHCOP 6
#define C15_IHEP  7
#define C15_IMP   8   /* M+ (net 16: Si+) */

// net 3 (Glover+10, rate_eq_mol.F) species slots (0-based); energy is slot 19
#define C3_IH2   0
#define C3_IHP   1
#define C3_IC    2   /* C+ */
#define C3_ISI   3   /* Si+ */
#define C3_IO    4   /* O+ */
#define C3_IDP   5
#define C3_IHD   6
#define C3_IHEP  7
#define C3_IHEPP 8
#define C3_ICO   9
#define C3_IC2   10
#define C3_IOH   11
#define C3_IH2O  12
#define C3_IO2   13
#define C3_IHCOP 14
#define C3_ICH   15
#define C3_ICH2  16
#define C3_ISIPP 17
#define C3_ICH3P 18
#define CHEM_NSPEC_MAX 20

// nets 15 and 16 share species slots, driver policy and pools
KOKKOS_INLINE_FUNCTION int chem_net_nl99(int net) { return net == 15 || net == 16; }

// tracked species per network (sgchem_consts.h TRAC_NUM)
KOKKOS_INLINE_FUNCTION int chem_trac_num(int net)
{ return (net == 5) ? 3 : chem_net_nl99(net) ? 9 : (net == 3) ? 19 : (net == 20) ? 2 : 7; }
// net 20 ODE slots (H2, H+; energy is slot 2); GIZMO TracAbund adds CO (slot 2, equilibrium value)
#define C20_IH2   0
#define C20_IHP   1
#define C20_NRATES_CHEM 7

// ---------------------------------------------------------------------------
// Immutable table state.  This is a *view* over the rate/cooling tables, NOT a
// copy: it can point at the tables COOLINMO/CHEMINMO built in the
// Fortran /coolr/ COMMON (chem_bind_tables()) or at the C++-built ones.
//
// LAYOUT (verified against cool.h:244,255):
//     Fortran  chtab(nchtab, nmd)   -- species index FAST
//  => C        chtab[itemp-1][k-1]  with row stride CHEM_NCHTAB
// ---------------------------------------------------------------------------
struct ChemTables {
    const double* temptab;                       // [CHEM_NMD]
    const double (*chtab )[CHEM_NCHTAB];         // [CHEM_NMD][CHEM_NCHTAB]
    const double (*dtchtab)[CHEM_NCHTAB];
    const double (*cltab )[CHEM_NCLTAB];         // [CHEM_NMD][CHEM_NCLTAB]
    const double (*dtcltab)[CHEM_NCLTAB];
    const double* crtab;                         // [CHEM_NCRTAB]
    const double* crphot;                        // [CHEM_NCRPHOT]
    const double* phtab;                         // [CHEM_NPHTAB]
    const double* cst;                           // [CHEM_NCONST]
    double dtlog, tmin, tmax;

    // ---- everything the leaf kernels read from COMMON ----
    // CO rotational cooling (/co_data/).  Fortran co_lte(ncdco,nTco) => column
    // index FAST: element (iN,iT) lives at (iT-1)*CHEM_NCDCO + (iN-1).
    const double* co_temptab;      // [CHEM_NTCO]
    const double* co_colntab;      // [CHEM_NCDCO]
    const double* co_L0;           // [CHEM_NTCO]
    const double* dTco_L0;         // [CHEM_NTCO]
    const double* co_lte;          // [CHEM_NTCO * CHEM_NCDCO]
    const double* co_n05;
    const double* co_alp;
    const double* dTco_lte;
    const double* dTco_n05;
    const double* dTco_alp;
    // CO vibrational cooling
    const double* co_vib_temptab;  // [CHEM_NTCO_VIB]
    const double* co_vib_colntab;  // [CHEM_NCDCO_VIB]
    const double* co_vib_LTE_final;// [CHEM_NTCO_VIB * CHEM_NCDCO_VIB]
    const double* dTco_vib_LTE;
    // H2O rotational cooling (/h2o_data/)
    const double* h2o_temptab;     // [CHEM_NTH2O]
    const double* h2o_colntab;     // [CHEM_NCDH2O]
    const double* h2o_L0_ortho;    const double* dTh2o_L0_ortho;
    const double* h2o_L0_para;     const double* dTh2o_L0_para;
    const double* h2o_LTE_ortho;   const double* dTh2o_LTE_ortho;
    const double* h2o_n05_ortho;   const double* dTh2o_n05_ortho;
    const double* h2o_alp_ortho;   const double* dTh2o_alp_ortho;
    const double* h2o_LTE_para;    const double* dTh2o_LTE_para;
    const double* h2o_n05_para;    const double* dTh2o_n05_para;
    const double* h2o_alp_para;    const double* dTh2o_alp_para;
    // H2O vibrational cooling
    const double* h2o_vib_temptab; // [CHEM_NTH2O_VIB]
    const double* h2o_vib_colntab; // [CHEM_NCDH2O_VIB]
    const double* h2o_vib_LTE_final;
    const double* dTh2o_vib_LTE;
    // H2 opacity table (/h2_opac_data/, loaded from H2-cooling-ratios.dat).
    // Fortran h2_opac(nh2op,nh2op): first index FAST.
    const double* h2_opac_temp;    // [CHEM_NH2OP]
    const double* h2_opac_column;  // [CHEM_NH2OP]
    const double* h2_opac;         // [CHEM_NH2OP * CHEM_NH2OP]
    // WSS CIE metal-line cooling (wss_z_collis.txt, log10 of the rates)
    const double* wss_C;  const double* wss_N;  const double* wss_O;
    const double* wss_Ne; const double* wss_Mg; const double* wss_Si;
    const double* wss_S;  const double* wss_Ca; const double* wss_Fe;
    const double* HeI_tbl;   // [CHEM_NHE_TBL]
    const double* HeII_tbl;  // [CHEM_NHE_TBL]
    // CO / H2 shielding curves (/co_shield/, built in cheminmo)
    const double* CO_self_shielding;  // [CHEM_IMAX_COSS]
    const double* CO_H2_shielding;    // [CHEM_IMAX_COH2]
    // ISRF attenuation curves (isrf.h)
    const double* chi_tab_mathis;     // [CHEM_NCHI]
    const double* chi_tab_black;      // [CHEM_NCHI]
    // temperature / gamma lookup (gamma.h, from energy-table.txt, eh2-table.txt)
    const double* temp_table;         // [CHEM_ISIZE]
    const double* gamma_table;        // [CHEM_ISIZE]
    const double* eh2_table;          // [CHEM_ISIZE2]
    // high-n gamma (highn_gamma.h)
    const double* hng;                // [CHEM_NHNG]
    // fixed data the kernels read (chem_tables_data.h), copied here so the device reads them too
    const double* h2_rv_heat;         // compute_h2_heating_fraction grid
    const double* vis_co_columns;     // Visser+09 CO shielding: N_CO [47], N_H2 [42], factors [47 x 42]
    const double* vis_h2_columns;
    const double* vis_co_factors;
    // network 20 CIE tables (chem_net20_cie.h): log10 T, He and metal cooling, electrons
    const double* n20_cie_log10T; const double* n20_cie_log10_lam_he; const double* n20_cie_log10_lam_met;
    const double* n20_cie_xe_he; const double* n20_cie_xe_met;

    // opaque owner (non-null only for C++-built tables; see chem_tables_build.cc)
    void* owner;
};

// Fortran (i,j) with the FIRST index fast, leading dimension ld.
KOKKOS_INLINE_FUNCTION double chem_f2(const double* a, int ld, int i1, int j1)
{ return a[(size_t)(j1 - 1) * ld + (i1 - 1)]; }

// REAL**INTEGER with EXACTLY gfortran's expansion (gfc_conv_cst_int_power):
// powi(n) = powi(n/2)*powi(n-n/2).  Same helper as rates_gen.cc; kept here so
// the hand-written kernels associate their integer powers identically.
KOKKOS_INLINE_FUNCTION double chem_fpowi(double x, int n)
{
    const int neg = (n < 0);
    if (neg) n = -n;
    if (n == 0) return 1.0;
    /* the recursion visits at most two consecutive exponents per level (lo, lo + 1): record them top-down, then
       evaluate bottom-up with the same products (no recursion: a fixed device stack) */
    int lo[32], nlev = 0, m = n;
    while (m > 1) { lo[nlev++] = m; m = m / 2; }
    /* level values: p0 = powi(m), p1 = powi(m + 1), starting at m = 1 (powi(1) = x, powi(2) = x * x) */
    double p0 = x, p1 = x * x; int base = 1;
    for (int L = nlev - 1; L >= 0; L--) {
        const int t = lo[L];   /* this level needs powi(t) and powi(t + 1), from base = t / 2 */
        const int a = t / 2, b = t - t / 2;          /* powi(t) = powi(a) * powi(b) */
        const int c = (t + 1) / 2, d = (t + 1) - (t + 1) / 2;
        const double pa = (a == base) ? p0 : p1, pb = (b == base) ? p0 : p1;
        const double pc = (c == base) ? p0 : p1, pd = (d == base) ? p0 : p1;
        p0 = pa * pb; p1 = pc * pd; base = t;
    }
    return neg ? 1.0 / p0 : p0;
}

// temperature index into the rate tables -- EXACT Fortran semantics
// (rate_eq_simple.F:150-168 / rate_eq_ulli.F:230-248).  flag_bad=1 replicates
// the temp<=0 -> ipar(1)=1 poisoned-input path (temp is then treated at tmin).
struct ChemTIdx {
    int itemp;      // 1-based, [1..CHEM_NMD]
    double dtemp;
    double temp;    // clamped temperature actually used
    int flag_bad;
};

KOKKOS_INLINE_FUNCTION ChemTIdx chem_temp_index(double temp, const ChemTables& T)
{
    ChemTIdx r; r.flag_bad = 0;
    if (temp <= 0.0)          { r.itemp = 1; r.dtemp = 0.0; r.temp = T.tmin; r.flag_bad = 1; }
    else if (temp <= T.tmin)  { r.itemp = 1; r.dtemp = 0.0; r.temp = temp; }
    else if (temp >= T.tmax)  { r.itemp = CHEM_NMD; r.dtemp = 0.0; r.temp = temp; }
    else {
        r.itemp = (int)(std::log10(temp) / T.dtlog) + 1;
        if (r.itemp <= 0) r.itemp = 1;               // unreachable; ABORT(1) in Fortran
        if (r.itemp > CHEM_NMD) r.itemp = CHEM_NMD;
        r.dtemp = temp - T.temptab[r.itemp - 1];
        r.temp = temp;
    }
    return r;
}

// Fortran-style 1-based accessors: ch(k) = chtab(k,itemp) + dtemp*dtchtab(k,itemp)
KOKKOS_INLINE_FUNCTION double chem_CH(const ChemTables& T, int k, const ChemTIdx& ti)
{ return T.chtab[ti.itemp-1][k-1] + ti.dtemp * T.dtchtab[ti.itemp-1][k-1]; }
KOKKOS_INLINE_FUNCTION double chem_CL(const ChemTables& T, int k, const ChemTIdx& ti)
{ return T.cltab[ti.itemp-1][k-1] + ti.dtemp * T.dtcltab[ti.itemp-1][k-1]; }

// ---------------------------------------------------------------------------
// Per-cell context: everything do_sgchem_step writes into the COMMONs,
// as one explicit struct.  Passed as CVODE user_data.
// ---------------------------------------------------------------------------
// solver statistics of one cell call (the caller sums them)
struct ChemStats {
    long calls, substeps, retries, rhs_evals, cvode_steps, floor_hits;
    long nan_states, excess_states, excess_species[CHEM_NSPEC_MAX], clip_excess_fail[CHEM_NSPEC_MAX];
    long failure_retries, tnochem_finishes;     // D-59: solver failures retried, failed retries finished via TNOCHEM
    long dust_iters, dust_bisections, dust_bisect_evals;   // D-61 dust-temperature solves
    long equilib_warnings;                       // net 17 comp_equilib warnings (the caller prints them)
    int equilib_first_kind, equilib_first_id;    // the first: 1 creation without destruction, 2 impossible abundance; species
    double equilib_first_num, equilib_first_denom;
};

struct ChemCell {
    int net;               // 3, 5, 15, 16 or 17
    int trac_num;          // 3, 9 (15/16), 19 (3) or 7
    int nspec;             // trac_num + 1
    double abhe;           // 0.10 (nets 3/5/15/16/17)

    // rpar equivalents
    double yn;             // H-nuclei number density [cm^-3]
    double dl;             // local shielding length [cm] (0 in production)
    double divv;           // velocity divergence [s^-1]
    double column_est;     // rpar(5): external column estimate (iphoto 4/5)

    // elemental pools (number abundances rel. to H nuclei)
    double abundc, abundo, abundsi, abundN, abundD;
    double abundM;         // NL99 low-IP metal "M" (net 15)

    // radiation / grains / CR (per-cell inputs)
    double G0, G0_LW, G0_dust;
#ifdef SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS
    double hm_detach_stellar = 0, G0_hm_isrf = 0; // H- photodetachment by the stellar bands [s^-1]; ISRF-shaped part of G0 [Habing]
#endif
    double dust_to_gas_ratio;
    double cosmic_ray_ion_rate;
    double cr_energy_density;
    double cr_ion_heat;       // CR ionisation heating of the last RHS evaluation [erg cm^-3 s^-1]
    double cr_ion_heat_int;   // CR ionisation heating integrated over the accepted solve [erg cm^-3]
    double heat_unreported;   // heating in the energy equation but in neither lambda nor lambda_chem, last RHS evaluation [erg cm^-3 s^-1]
    double id_diff, id_gross; // sum over this solve's RHS evaluations of |energy RHS + reported net cooling| and of the gross rates [erg cm^-3 s^-1]
    long id_n;                // RHS evaluations counted
    double redshift;
    double AV_ext;

    // constants normally set once by sgchem_init (kept per-cell for simplicity)
    double deff, phi_pah, h2_form_ex, h2_form_kin, f_rsc, AV_conversion_factor;
    int iphoto, isrf_option, no_dchem;
    int iflag_mn, iflag_ad, iflag_atom, iflag_3bh2a, iflag_3bh2b, iflag_h3pra, iflag_h2opc;
    int irad_heat;
    long id_current;

    // WSS metal mass fractions (sgchem.cc Zmass mapping)
    double Zmass[12];

    // photo state (calc_photo output, fixed for the cell call)
    double phrates[CHEM_NPHTAB];
    double G_dust, chi_isrf;
    double fshield_CO;           // calc_photo output, fixed for the cell call
    double fac_shield_h2, fac_shield_dust;  // calc_photo diagnostics (OUTPUT_SHIELD_FAC)

    // TREECOL pixel columns for the LIVE H2 self-shielding evaluated inside
    // the RHS (calc_H2_shielding_factor); fixed for the cell call.
    int    npix;                 // 12*NSIDE^2 (0 => no pixel data)
    double col_h2[CHEM_NPIX];    // per-pixel N_H2 [cm^-2]
    double col_tot[CHEM_NPIX];   // per-pixel N_H  [cm^-2] (dust attenuation)
    double col_co[CHEM_NPIX];    // per-pixel N_CO [cm^-2]
    double fac_uv[CHEM_NPIX];    // per-pixel UV weights (sum 1)
    double pix_att[CHEM_NPIX];   // 1: chemistry applies the pixel dust column; 0: flux arrived attenuated
    double NH_cell;              // unresolved in-cell column [cm^-2] (M1)

    // heating from the surrounding dust (DIFFUSE_DUST_EMISSION; /project/)
    double diffuse_dust_heat;

    // M1 per-cell photoionization / photoheating rates (0 unless RADTRANSFER)
    double rt_phot_HI, rt_phot_HeI, rt_phot_HeII;
    double rt_heat_HI, rt_heat_HeI, rt_heat_HeII;
    double rt_phot_H2, rt_heat_H2;   // EUV H2 -> H2+ -> 2H, per H2 (net 5)

    // algebraic state riding outside the ODE vector:
    // mutated by calc_dust_temp inside every RHS eval; snapshot/restored by
    // the driver on substep retries.
    double tdust;
    int dust_iter_failed;   // calc_dust_temp Newton budget exhausted (was ABORT(10))
    int cool_func_failed;   // cool_func hit an ABORT case (bad T index / H2 > 0.5)
    int fatal_code;         // RHS ABORT code the driver returns (net 3 comp_equilib / index)

    // net-17 equilibrium-species previous-iterate memory (rate_eq_ulli locals;
    // persist across RHS evals within a cell call in the Fortran because they
    // are recomputed each call from scratch -- kept here only for diagnostics)
    // (not needed for correctness: the fixed-point loop reinitializes each eval)

    // diagnostics: last-RHS-eval rate breakdowns (this code keeps the
    // Fortran "last evaluation wins" semantics)
    double lambda[CHEM_NRATES];
    double lambda_chem[CHEM_NRATES_CHEM_MAX];

    // ---- network 20 (TIGRESS-NCR) inputs and fixed photo state ----
    double dvdr;                 // mean |dv_i/dx_i| for the CO LVG column [s^-1]
    double Zg;                   // gas metallicity / solar (nebular, CIE, MH+)
    double col_c[CHEM_NPIX];     // per-pixel N_C [cm^-2] (C self-shielding)
    int    n20_kgr_const;        // 1: H2 formation coefficient without T dependence
    double n20_tbb;              // dust-heating blackbody temperature [K]
    double n20_sig_lw;           // LW dust cross section per H at Z'_d = 1 [cm^2]
    double n20_chi_pe, n20_chi_lw, n20_chi_fuv;  // dust-attenuated fields [Draine]
    double n20_wlw[CHEM_NPIX];   // per-pixel chi_LW contribution (dust-attenuated)
    double n20_xi;               // attenuated primary CR ionization rate per H [s^-1]
    double n20_gd_uv, n20_gd_ext;  // dust heating per H: UV, optical + blackbody [erg s^-1]
    double n20_xe;               // last solved x_e (fixed-point start and output)
    double n20_T, n20_xcp, n20_xc, n20_xco, n20_xo, n20_xop, n20_xmhp;  // last solved state

    // ---- network 18 (RTZ metal ions) ----
    double n18_pool[10];         // gas-phase element pools per H: H He C N O Ne Mg Si S Fe
    int    n18_flags;            // N18_* switches (chem_net18.h)
    int    n18_ref[10];          // per element: stage derived from the pool (ODE holds the others)
    double n18_fixT;             // T held under N18_FIXT [K]
    double n18_rtol, n18_atol;   // CVODE rtol; atol per unit element pool
    double n18_df25;             // pixel-averaged exp(-2.5 A_V) for the FUV field
    double n18_T, n18_xe;        // last evaluated T and x_e

    ChemStats st;                // this call's statistics
#ifdef TEST_SGCHEM_FORCED_SOLVER_FAILURE
    // test hooks: per attempt 1 = substep budget of one, 100 = every substep rejected; flagged RHS evaluations
    // (substep-start number [0], final [1], at recover [2], first bypass [3], first substep starts [4]); retry start state
    int    test_force_failure[2];
    long   test_flag_rhs[5];
    double test_retry_start_y[CHEM_NSPEC_MAX], test_retry_start_t, test_retry_start_tdust;
#endif
    const ChemTables* tab;
};

// call of a dumped cell (chem_driver_functions.h chem_dump_cell, chem_backend_cxx.cc chem_cell_parse)
struct ChemCellEntry {
    double time, t_start, t_end, tdust_entry, tdust_now, n20_xe_entry;
    int attempt, code;
    double y_entry[CHEM_NSPEC_MAX], y_now[CHEM_NSPEC_MAX];
};
int chem_cell_parse(const char* text, ChemCell& c, ChemCellEntry& e);

// ---------------------------------------------------------------------------
// Kernel interfaces
// ---------------------------------------------------------------------------

// C++ version of cool_func.F.  abundances[16] slot mapping (1-based Fortran
// slots 1..16 -> C 0..15): 0=H2,1=O,2=OH,3=H2O,4=CO,5=CI,6=C+,7=SiI,8=Si+,
// 9=e-,10=H+,11=HI,12=HD,13=HeI,14=HeII,15=HeIII.
// Returns 0 ok; nonzero = the Fortran ABORT cases (bad T index / H2>0.5+eps),
// which the caller maps to a recoverable RHS failure.
KOKKOS_INLINE_FUNCTION int cxx_cool_func(double temp, double yn, double dl, double divv, double G_dust,
                  const double abundances[16], double* ylam, double rates[CHEM_NRATES],
                  int iflag_cmb, ChemCell& c);

// dust energy balance and its Newton slope at tdust (shared by the solve and the test)
KOKKOS_INLINE_FUNCTION void cxx_dust_newton_terms(double yn, double temp, double abHI, double isrf_heat, double cl14, double ch7, double tdust,
                           const ChemCell& c, double* F_nr, double* dF_nr, double* Rdust, double* RH2,
                           double* dust_cool, double* gas_dust, double* dust_h2_heat);
// calc_dust_temp port (cool_util.F:802-1007).  Mutates c.tdust; outputs the H2
// grain-formation rates.  nocalc=1 skips the Newton solve (RT_INFRARED path).
KOKKOS_INLINE_FUNCTION void cxx_calc_dust_temp(double yn, double chi_isrf, double temp, double abHI,
                        double* RH2, double* Rdust, int nocalc, ChemCell& c);

// DB96 H2 self-shielding with live abh2/temp (calc_photo.F:745-823, iphoto=6
// TreeCol path; iphoto=0 handled by caller with fshield=1).
KOKKOS_INLINE_FUNCTION double cxx_calc_H2_shielding_factor(double temp, double abh2, double NH, ChemCell& c);

// ---- cool_util.F kernels (chem_cool_util.cc) ------------------------------
struct CoCool  { double L0, lte, alpha, n05, vib_lte; };
struct H2oCool { double L0, lte, alpha, n05; };
KOKKOS_INLINE_FUNCTION void cxx_co_cool (const ChemTables& T, double temp, double N_co_eff,
                  double N_co_eff_vib, CoCool* out);
KOKKOS_INLINE_FUNCTION void cxx_h2o_rot_cool(const ChemTables& T, double temp, double N_h2o_eff,
                      int iop_flag, H2oCool* out);
KOKKOS_INLINE_FUNCTION double cxx_h2o_vib_cool(const ChemTables& T, double temp, double N_h2o_eff);
KOKKOS_INLINE_FUNCTION void cxx_three_level_pops(double r01, double r02, double r12,
                          double r10, double r20, double r21,
                          double* n0, double* n1, double* n2);
KOKKOS_INLINE_FUNCTION double cxx_compute_stim(double a10, double e10, double rad_temp);
KOKKOS_INLINE_FUNCTION double cxx_compute_h2_opacity(const ChemTables& T, double temp, double N_H2_eff);
KOKKOS_INLINE_FUNCTION double cxx_compute_h2_heating_fraction(const ChemTables& tab, double T, double n, double xh2);

// WSS CIE metal-line cooling (wss_z_collis.F get_coolrates_wssCIE)
KOKKOS_INLINE_FUNCTION double cxx_wss_cie_rate(const ChemTables& T, double temp, const double Zm[12]);

// ---- calc_photo.F (chem_calc_photo.cc) -----------------------------------
KOKKOS_INLINE_FUNCTION double cxx_chi(const ChemTables& T, double AV, int isrf_option);
KOKKOS_INLINE_FUNCTION double cxx_calc_HD_shielding_factor(double temp, double abh2, double abhd,
                                    double NH, ChemCell& c);
// Fills c.phrates / c.G_dust / c.chi_isrf / c.fshield_CO (once per
// cell call).  yn and dl come from c.
KOKKOS_INLINE_FUNCTION void cxx_calc_photo(double temp, double abh2, double abhd, double abco,
                    ChemCell& c);

// ---- calc_temp.F / compute_gamma.F (chem_calc_temp.cc) -------------------
KOKKOS_INLINE_FUNCTION void cxx_lookup_temp_gamma(double abh2, double abhe, double ekn, double* temp, double* gamma,
                           const ChemTables& T);
KOKKOS_INLINE_FUNCTION double cxx_calc_spec(const ChemTables& T, double temp);
KOKKOS_INLINE_FUNCTION double cxx_calc_gamma_temp(const ChemTables& T, double abh2, double temp,
                           double abhe);
KOKKOS_INLINE_FUNCTION double cxx_compute_gamma(const ChemTables& T, double abh2, double ekn);

// memory for the tables that the host and the device read (GIZMO: Kokkos shared space, chem_gizmo_backend.cc;
// the standalone drivers give plain host memory)
void* chem_table_alloc(size_t bytes);
void  chem_table_free(void* p);

// ---- table construction (chem_tables_build.cc) ---------------------------
// Builds every table above in C++ (coolinmo + cheminmo + photoinit +
// const_rates + wss reader + H2 opacity loader + temp/gamma loader).
// `datadir` is the directory the Fortran opened relative to CWD, i.e.
// "gizmo/cooling/sgchem".  Returns 0 on success.
struct ChemBuildConfig {
    int net;                 // CHEMISTRYNETWORK (5 or 17)
    int iflag_atom, iflag_mn, iflag_ad;
    int iflag_3bh2a, iflag_3bh2b, iflag_h3pra;
    int wss_cie;             // WSS_CIE_COOL
    double deff, phi_pah, dust_to_gas_ratio, cosmic_ray_ion_rate;
    double abhe;             // /chem_comp/ abhe at table build (cheminmo chtab 17/18)
};
int  chem_tables_build(ChemTables& T, const ChemBuildConfig& cfg,
                       const char* datadir);
void chem_tables_free(ChemTables& T);
size_t chem_tables_total_aligned_doubles(size_t align_doubles);

// ---- pure-C++ backend (chem_backend_cxx.cc) ------------------------------
// Process-global immutable tables + a per-cell context helper.  No COMMON, no
// Fortran, no shared mutable state: see the file header for the thread-safety note.
const ChemTables& chem_cxx_tables();
int  chem_cxx_tables_ready();
int  chem_cxx_tables_init(const ChemBuildConfig& cfg, const char* datadir);
void chem_cxx_tables_bind(const ChemTables& T);
void chem_cxx_tables_shutdown();
void chem_cxx_cell_defaults(ChemCell& c, const ChemTables& T, int net);

// RHS routines.  y has c.nspec entries (species + energy density LAST).
// Contract: y is CONST -- validate_input clips act on an
// internal local copy; gross violations return CHEM_RHS_RECOVERABLE instead of
// mutating the integrator state.
//   return 0                    -> ydot valid
//   return CHEM_RHS_RECOVERABLE -> recoverable bad input (CVODE retries)
#define CHEM_RHS_OK 0
#define CHEM_RHS_RECOVERABLE 1
#define CHEM_RHS_FATAL (-1)   /* Fortran ABORT: c.fatal_code holds the code */
KOKKOS_INLINE_FUNCTION int chem_rhs_net5 (double t, const double* y, double* ydot, ChemCell& c);
KOKKOS_INLINE_FUNCTION int chem_rhs_net17(double t, const double* y, double* ydot, ChemCell& c);
KOKKOS_INLINE_FUNCTION int chem_rhs_net15(double t, const double* y, double* ydot, ChemCell& c);
KOKKOS_INLINE_FUNCTION int chem_rhs_net16(double t, const double* y, double* ydot, ChemCell& c);
KOKKOS_INLINE_FUNCTION int chem_rhs_net3 (double t, const double* y, double* ydot, ChemCell& c);
KOKKOS_INLINE_FUNCTION int chem_rhs_net20(double t, const double* y, double* ydot, ChemCell& c);

// ---------------------------------------------------------------------------
// Binding to the Fortran /coolr/ COMMON, for use with the Fortran leaf kernels
// (cool_func, calc_dust_temp, calc_H2_shielding_factor, lookup_temp_gamma) and
// table builders (coolinmo/cheminmo).
// ---------------------------------------------------------------------------

// Point a ChemTables at the Fortran /coolr/ tables (call AFTER COOLINMO/CHEMINMO).
void chem_bind_tables(ChemTables& T);

// Fill the per-cell context from the current /coolr/, /cooli/, /chem_comp/ and
// /current_photo/ COMMON contents (call after CALC_PHOTO_WRAPPER, before the
// solve).  `net` is 5 or 17.
void chem_bind_cell(ChemCell& c, const ChemTables& T, int net);

// driver entry point (chem_driver_functions.h) -- signature mirrors EVOLVE_ABUNDANCES
KOKKOS_INLINE_FUNCTION int cxx_evolve_abundances(double time, double dl, double yn, double divv,
                          double* energy, double* non_eq_abundances, ChemCell& c);

#endif
