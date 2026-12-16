/* C++ implementation: Ulrich Steinwandel (uli@mpa-garching.mpg.de).
   Based on the SGChem Fortran networks by Simon Glover (terms and credits: cooling/sgchem/NOTICE). */
// chem_tables_build.cc -- Gate-3 port of the SGCHEM table layer:
//
//   coolinmo.F              -> cltab / dtcltab, the CO+H2O spline tables,
//                              the cl6 atomic-cooling spline, HeI/HeII tables
//   cheminmo.F              -> chtab / dtchtab, crtab, crphot, the CO/H2
//                              shielding curves; calls photoinit + const_rates
//   photoinit_ism.F         -> phtab, f_rsc
//   const_rates.F           -> cst
//   wss_z_collis.F (reader) -> the 9 WSS CIE metal tables (SAME data file)
//   cool_util.F load_H2_table        -> h2_opac* (SAME data file)
//   calc_temp.F init_temperature_lookup -> temp/gamma/eh2 (SAME data files)
//
// The 346 analytic rate coefficients themselves are NOT re-typed here: they
// are the machine-extracted rates_gen.cc functions from Gate 1, which are
// golden-tested 346/346 at 1e-12 against the Fortran-built tables.  This file
// only reproduces the *table assembly* -- the temperature grid, the spline
// chains, the residual/zeroing loops and the finite-difference derivatives.
//
// EXCEPTION: cl52, cl59, cl60, cl61 have no rates_gen entry.  RATE_AUDIT.md
// classified them kind=TABLE (they appear in coolinmo's residual zeroing loop)
// so the generator skipped them, and DEVIATIONS.md D-9 then established that in
// the production config (iflag_atom=2 + WSS_CIE_COOL) they are NOT zeroed and
// keep their ANALYTIC main-loop values.  D-9's parenthetical claim that they
// are "covered by the Gate-1 rate goldens" was wrong -- they were skipped by
// the generator, so nothing covered them.  They are written out by hand below
// from coolinmo.F:1028-1071 and are covered by the Gate-3 table golden.

#include "../../../GIZMO_config.h"
#include "chem_types.h"
#include "chem_tables_data.h"
#include "rates_gen.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifndef SGCHEM_NO_MPI
#if defined(__has_include)
#if !__has_include(<mpi.h>)
#define SGCHEM_NO_MPI 1
#endif
#endif
#endif
#ifndef SGCHEM_NO_MPI
#include <mpi.h>
extern MPI_Comm GizmoNodeComm;
extern int GizmoNodeRankOfTask;
void gizmo_node_comm_init(void);
#endif

// from chem_spline.cc (spline.F port)
void chem_spline_eval(int nval, const double* positions, const double* values,
                      int nnew, const double* new_positions, double* new_values);
void chem_build_cl_tables(const double* temptab, int nmd,
                          double* cl1, double* cl2, double* cl3, double* cl6,
                          int iflag_atom);

// registry of the machine-generated rate functions
struct RateEntry { const char* name; const char* kind; int idx;
                   double (*fn)(double, const ChemGlobals&); int flags; };
static const RateEntry chem_rate_registry[] = {
#include "rates_registry.inc"
};
static const int chem_rate_registry_n =
    (int)(sizeof(chem_rate_registry) / sizeof(chem_rate_registry[0]));
#if CHEMISTRYNETWORK == 16
// entries whose CHEMISTRYNETWORK == 16 branch differs or is net-16 only
static const RateEntry chem_rate_registry16[] = {
#include "rates_registry16.inc"
};
static const int chem_rate_registry16_n =
    (int)(sizeof(chem_rate_registry16) / sizeof(chem_rate_registry16[0]));
#endif

// ---------------------------------------------------------------------------
// owned storage
// ---------------------------------------------------------------------------
struct ChemTableStore {
    double* temptab = nullptr;
    double* cltab = nullptr;
    double* dtcltab = nullptr;
    double* chtab = nullptr;
    double* dtchtab = nullptr;
    double* crtab = nullptr;
    double* crphot = nullptr;
    double* phtab = nullptr;
    double* cst = nullptr;
    double* co_temptab = nullptr;
    double* co_colntab = nullptr;
    double* co_L0 = nullptr;
    double* dTco_L0 = nullptr;
    double* co_lte = nullptr;
    double* co_n05 = nullptr;
    double* co_alp = nullptr;
    double* dTco_lte = nullptr;
    double* dTco_n05 = nullptr;
    double* dTco_alp = nullptr;
    double* co_vib_temptab = nullptr;
    double* co_vib_colntab = nullptr;
    double* co_vib_LTE = nullptr;
    double* dTco_vib_LTE = nullptr;
    double* h2o_temptab = nullptr;
    double* h2o_colntab = nullptr;
    double* h2o_L0_o = nullptr;
    double* dTh2o_L0_o = nullptr;
    double* h2o_L0_p = nullptr;
    double* dTh2o_L0_p = nullptr;
    double* h2o_LTE_o = nullptr;
    double* h2o_n05_o = nullptr;
    double* h2o_alp_o = nullptr;
    double* h2o_LTE_p = nullptr;
    double* h2o_n05_p = nullptr;
    double* h2o_alp_p = nullptr;
    double* dTh2o_LTE_o = nullptr;
    double* dTh2o_n05_o = nullptr;
    double* dTh2o_alp_o = nullptr;
    double* dTh2o_LTE_p = nullptr;
    double* dTh2o_n05_p = nullptr;
    double* dTh2o_alp_p = nullptr;
    double* h2o_vib_temptab = nullptr;
    double* h2o_vib_colntab = nullptr;
    double* h2o_vib_LTE = nullptr;
    double* dTh2o_vib_LTE = nullptr;
    double* h2_opac_temp = nullptr;
    double* h2_opac_column = nullptr;
    double* h2_opac = nullptr;
    double* wss[9] = {};
    double* HeI = nullptr;
    double* HeII = nullptr;
    double* CO_ss = nullptr;
    double* CO_H2 = nullptr;
    double* chi_mathis = nullptr;
    double* chi_black = nullptr;
    double* temp_table = nullptr;
    double* gamma_table = nullptr;
    double* eh2_table = nullptr;
    double* hng = nullptr;

    double* slab = nullptr;
    size_t slab_ndouble = 0;
    bool use_mpi_win = false;
#ifndef SGCHEM_NO_MPI
    MPI_Win win = MPI_WIN_NULL;
#endif
};

static size_t chem_table_store_bind(ChemTableStore& S, double* base)
{
    size_t off = 0;
    auto take = [&](double*& ptr, size_t n) {
        ptr = base ? (base + off) : nullptr;
        off += n;
    };
    const size_t nmd = CHEM_NMD;
    take(S.temptab, nmd);
    take(S.cltab, nmd * CHEM_NCLTAB);
    take(S.dtcltab, nmd * CHEM_NCLTAB);
    take(S.chtab, nmd * CHEM_NCHTAB);
    take(S.dtchtab, nmd * CHEM_NCHTAB);
    take(S.crtab, CHEM_NCRTAB);
    take(S.crphot, CHEM_NCRPHOT);
    take(S.phtab, CHEM_NPHTAB);
    take(S.cst, CHEM_NCONST);
    take(S.co_temptab, CHEM_NTCO);
    take(S.co_colntab, CHEM_NCDCO);
    take(S.co_L0, CHEM_NTCO);
    take(S.dTco_L0, CHEM_NTCO);
    take(S.co_lte, (size_t)CHEM_NTCO * CHEM_NCDCO);
    take(S.co_n05, (size_t)CHEM_NTCO * CHEM_NCDCO);
    take(S.co_alp, (size_t)CHEM_NTCO * CHEM_NCDCO);
    take(S.dTco_lte, (size_t)CHEM_NTCO * CHEM_NCDCO);
    take(S.dTco_n05, (size_t)CHEM_NTCO * CHEM_NCDCO);
    take(S.dTco_alp, (size_t)CHEM_NTCO * CHEM_NCDCO);
    take(S.co_vib_temptab, CHEM_NTCO_VIB);
    take(S.co_vib_colntab, CHEM_NCDCO_VIB);
    take(S.co_vib_LTE, (size_t)CHEM_NTCO_VIB * CHEM_NCDCO_VIB);
    take(S.dTco_vib_LTE, (size_t)CHEM_NTCO_VIB * CHEM_NCDCO_VIB);
    take(S.h2o_temptab, CHEM_NTH2O);
    take(S.h2o_colntab, CHEM_NCDH2O);
    take(S.h2o_L0_o, CHEM_NTH2O);
    take(S.dTh2o_L0_o, CHEM_NTH2O);
    take(S.h2o_L0_p, CHEM_NTH2O);
    take(S.dTh2o_L0_p, CHEM_NTH2O);
    take(S.h2o_LTE_o, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.h2o_n05_o, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.h2o_alp_o, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.h2o_LTE_p, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.h2o_n05_p, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.h2o_alp_p, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.dTh2o_LTE_o, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.dTh2o_n05_o, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.dTh2o_alp_o, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.dTh2o_LTE_p, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.dTh2o_n05_p, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.dTh2o_alp_p, (size_t)CHEM_NTH2O * CHEM_NCDH2O);
    take(S.h2o_vib_temptab, CHEM_NTH2O_VIB);
    take(S.h2o_vib_colntab, CHEM_NCDH2O_VIB);
    take(S.h2o_vib_LTE, (size_t)CHEM_NTH2O_VIB * CHEM_NCDH2O_VIB);
    take(S.dTh2o_vib_LTE, (size_t)CHEM_NTH2O_VIB * CHEM_NCDH2O_VIB);
    take(S.h2_opac_temp, CHEM_NH2OP);
    take(S.h2_opac_column, CHEM_NH2OP);
    take(S.h2_opac, (size_t)CHEM_NH2OP * CHEM_NH2OP);
    for (int k = 0; k < 9; k++) take(S.wss[k], CHEM_NWSS);
    take(S.HeI, CHEM_NHE_TBL);
    take(S.HeII, CHEM_NHE_TBL);
    take(S.CO_ss, CHEM_IMAX_COSS);
    take(S.CO_H2, CHEM_IMAX_COH2);
    take(S.chi_mathis, CHEM_NCHI);
    take(S.chi_black, CHEM_NCHI);
    take(S.temp_table, CHEM_ISIZE);
    take(S.gamma_table, CHEM_ISIZE);
    take(S.eh2_table, CHEM_ISIZE2);
    take(S.hng, CHEM_NHNG);
    return off;
}

static void chem_table_store_free(ChemTableStore* S)
{
    if (!S) return;
    if (S->use_mpi_win) {
#ifndef SGCHEM_NO_MPI
        if (S->win != MPI_WIN_NULL) {
            int mpi_fin = 0;
            MPI_Finalized(&mpi_fin);
            if (!mpi_fin) MPI_Win_free(&S->win);
            S->win = MPI_WIN_NULL;
        }
#endif
    } else {
        std::free(S->slab);
    }
    delete S;
}

// Fortran a(i,j) with i fast, leading dimension ld -> writable reference
static inline double& F2(double* v, int ld, int i1, int j1)
{ return v[(size_t)(j1 - 1) * ld + (i1 - 1)]; }

// ---------------------------------------------------------------------------
// 2-D spline chain shared by the CO / H2O tables (coolinmo.F:1184-1249 etc.):
// spline in T for each raw column, then spline in N for each output T.
// ---------------------------------------------------------------------------
static void build_2d_table(int nT_raw, const double* T_raw,
                           int nN_raw, const double* N_raw,
                           const double* data_raw,   // [nN_raw*nT_raw], T fast
                           int nT, const double* Ttab,
                           int nN, const double* Ntab,
                           double* out)   // [nT*nN], N fast
{
    std::vector<double> smalltab((size_t)nN_raw * nT);   // (i_Nraw, j_T)
    std::vector<double> raw(nT_raw), fit(nT);
    for (int i = 1; i <= nN_raw; i++) {
        for (int j = 1; j <= nT_raw; j++) raw[j-1] = data_raw[nT_raw*(i-1) + (j-1)];
        chem_spline_eval(nT_raw, T_raw, raw.data(), nT, Ttab, fit.data());
        for (int j = 1; j <= nT; j++) smalltab[(size_t)(j-1)*nN_raw + (i-1)] = fit[j-1];
    }
    std::memset(out, 0, (size_t)nT * nN * sizeof(double));
    std::vector<double> fxT(nN_raw), fit2(nN);
    for (int j = 1; j <= nT; j++) {
        for (int i = 1; i <= nN_raw; i++) fxT[i-1] = smalltab[(size_t)(j-1)*nN_raw + (i-1)];
        chem_spline_eval(nN_raw, N_raw, fxT.data(), nN, Ntab, fit2.data());
        for (int i = 1; i <= nN; i++) out[(size_t)(j-1)*nN + (i-1)] = fit2[i-1];
    }
}

// forward difference in T, last row copied (coolinmo.F:1235-1249 pattern)
static void tderiv_2d(const double* v, int nT, int nN, double* d)
{
    std::memset(d, 0, (size_t)nT * nN * sizeof(double));
    for (int j = 1; j <= nT - 1; j++)
        for (int i = 1; i <= nN; i++)
            d[(size_t)(j-1)*nN + (i-1)] = v[(size_t)j*nN + (i-1)]
                                        - v[(size_t)(j-1)*nN + (i-1)];
    for (int i = 1; i <= nN; i++)
        d[(size_t)(nT-1)*nN + (i-1)] = d[(size_t)(nT-2)*nN + (i-1)];
}

static void tderiv_1d(const double* v, int nT, double* d)
{
    std::memset(d, 0, (size_t)nT * sizeof(double));
    for (int j = 0; j < nT - 1; j++) d[j] = v[j+1] - v[j];
    d[nT-1] = d[nT-2];
}

// ---------------------------------------------------------------------------
// file readers -- the SAME data files the Fortran opened
// ---------------------------------------------------------------------------
static int read_wss(const std::string& dir, ChemTableStore& S)
{
    std::string path = dir + "/wss_z_collis.txt";
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) { std::printf("SGCHEM: cannot open %s\n", path.c_str()); return 1; }
    for (int k = 0; k < 9; k++) std::memset(S.wss[k], 0, CHEM_NWSS * sizeof(double));
    for (int I = 0; I < CHEM_NWSS; I++) {
        double v[25];
        for (int k = 0; k < 25; k++)
            if (std::fscanf(f, "%lf", &v[k]) != 1) {
                std::printf("SGCHEM: short read in %s at row %d\n",
                            path.c_str(), I); std::fclose(f); return 1;
            }
        // columns: Temp, (l,n)x7, metal_only, C, N, O, Ne, Mg, Si, S, Ca, Fe
        double Temp = v[0];
        // exp(-(1e4/Temp)**2): 1e4 is a default-REAL literal but 10000.0 is
        // exactly representable, so this is plain double arithmetic.
        double fac = std::exp(-chem_fpowi(1e4 / Temp, 2));
        // `1e-20` in wss_z_collis.F:45-47 is a Fortran DEFAULT-REAL literal
        // (no D exponent) -> float32(1e-20) = 1.00000002004e-20.  Using the
        // exact decimal shifts every FLOORED row's log10 by 1.378e-8, which is
        // precisely the offset the Gate-3 golden measured on 59/352 rows.
        // Same trap as DEVIATIONS.md D-10.
        const double one_em20 = (double)1e-20f;
        if (fac < one_em20) fac = one_em20;
        for (int k = 0; k < 9; k++)
            S.wss[k][I] = std::log10(std::fabs(v[16 + k] * fac));
    }
    std::fclose(f);
    return 0;
}

static int read_h2_opac(const std::string& dir, ChemTableStore& S)
{
    std::string path = dir + "/H2-cooling-ratios.dat";
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) { std::printf("SGCHEM: cannot open %s\n", path.c_str()); return 1; }
    const int n = CHEM_NH2OP;
    std::memset(S.h2_opac_temp, 0, n * sizeof(double));
    std::memset(S.h2_opac_column, 0, n * sizeof(double));
    std::memset(S.h2_opac, 0, (size_t)n * n * sizeof(double));
    for (int I = 1; I <= n; I++)
        for (int J = 1; J <= n; J++) {
            double a, b, cval;
            if (std::fscanf(f, "%lf %lf %lf", &a, &b, &cval) != 3) {
                std::printf("SGCHEM: short read in %s\n", path.c_str());
                std::fclose(f); return 1;
            }
            S.h2_opac_temp[I-1] = a;
            S.h2_opac_column[J-1] = b;
            F2(S.h2_opac, n, I, J) = cval;
        }
    std::fclose(f);
    return 0;
}

static int read_temp_gamma(const std::string& dir, ChemTableStore& S)
{
    std::memset(S.temp_table, 0, CHEM_ISIZE * sizeof(double));
    std::memset(S.gamma_table, 0, CHEM_ISIZE * sizeof(double));
    std::memset(S.eh2_table, 0, CHEM_ISIZE2 * sizeof(double));

    std::string p1 = dir + "/energy-table-x.txt";
    FILE* f = std::fopen(p1.c_str(), "r");
    if (!f) { std::printf("SGCHEM: cannot open %s\n", p1.c_str()); return 1; }
    for (int I = 0; I < CHEM_ISIZE; I++) {
        double foo;
        if (std::fscanf(f, "%lf %lf %lf", &foo, &S.temp_table[I],
                        &S.gamma_table[I]) != 3) {
            std::printf("SGCHEM: short read in %s at %d\n", p1.c_str(), I);
            std::fclose(f); return 1;
        }
    }
    std::fclose(f);

    std::string p2 = dir + "/eh2-table.txt";
    f = std::fopen(p2.c_str(), "r");
    if (!f) { std::printf("SGCHEM: cannot open %s\n", p2.c_str()); return 1; }
    for (int I = 0; I < CHEM_ISIZE2; I++) {
        double foo;
        if (std::fscanf(f, "%lf %lf", &foo, &S.eh2_table[I]) != 2) {
            std::printf("SGCHEM: short read in %s at %d\n", p2.c_str(), I);
            std::fclose(f); return 1;
        }
    }
    std::fclose(f);
    return 0;
}

// ---------------------------------------------------------------------------
// photoinit_ism.F (phtab, f_rsc)
// ---------------------------------------------------------------------------
static void build_phtab(double* p)
{
    std::memset(p, 0, CHEM_NPHTAB * sizeof(double));
    p[0]  = 3.3e-11;    // H2 photodissociation (DB96 table 2, 3:1 o:p)
    p[1]  = 1.765e-10;  // CI ionization
    p[2]  = 2.647e-9;   // SiI ionization
    p[3]  = 4.2e-7;     // H- photodissociation
    p[4]  = 6.5e-10;    // H2+ photodissociation
    p[5]  = 0.0; p[6] = 0.0; p[7] = 0.0; p[8] = 0.0;   // heating rates: unset
    p[9]  = 1.411e-10;  // CO photodissociation (Heays+17)
    p[10] = 2.235e-10;  // OH  -> O + H
    p[11] = 3.47e-10;   // H2O -> OH + H
    p[13] = 1.47e-10;   // CH+ photodissociation
    p[14] = 2.71e-11;   // CH2+ -> CH+ + H
    p[15] = 5.88e-10;   // CH3+ -> CH2+ + H
    p[17] = 5.06e-10;   // CH -> C + H
    p[18] = 4.47e-10;   // CH -> CH+ + e-
    p[19] = 4.235e-10;  // CH2 -> CH + H
    p[20] = 5.88e-10;   // CH2 -> CH2+ + e-
    p[21] = 5.88e-13;   // OH+ -> O + H+
    p[22] = 9.41e-13;   // OH -> OH+ + e-
    p[23] = 1.94e-11;   // H2O -> H2O+ + e-
    p[24] = 8.82e-11;   // C2 -> C + C
    p[26] = 4.06e-10;   // O2 -> O + O
    p[27] = 3.29e-11;   // O2 -> O2+ + e-
    p[28] = 1.41e-7;    // C- photodetachment
    p[29] = 1.41e-7;    // O- photodetachment
    p[30] = 1.21e-9;    // SiH+ -> Si+ + H
    p[31] = 1.279e-10;  // SiH+ -> Si  + H+
    p[32] = 1.765e-10;  // H2O+ photodissociation
    p[33] = 4.85e-11;   // H3O+ photodissociation
    p[34] = 3.3e-11;    // HD photodissociation
    p[35] = 5.88e-13;   // H3+ photodissociation (total)
    // p[37..44] HI/HeI/HeII/H2 ionization + heating: set by external code
    // p[45], p[46] OI / SiI photoionization: zero
    p[47] = 1e-9;       // CHx  [NL99]
    p[48] = 5e-10;      // OHx  [NL99]
    p[49] = 1.5e-10;    // HCO+ [NL99]
    p[50] = 2.0e-10;    // M    [NL99]
    p[51] = 1.353e-10;  // N2 photodissociation [vD88]
    p[52] = 2.53e-10;   // NO photodissociation
    p[53] = 1.53e-10;   // NO photoionization
#if CHEMISTRYNETWORK == 16
    p[1]  = 2.059e-10;  // CI ionization (Heays+17)
    p[47] = 5.35e-10;   // CHx
    p[48] = 2.235e-10;  // OHx
    p[49] = 0.0;        // HCO+
#endif
}

// ---------------------------------------------------------------------------
// cheminmo.F:1922-1948 -- the CO self-shielding / CO-by-H2 shielding curves
// ---------------------------------------------------------------------------
static void build_co_shielding(ChemTableStore& S)
{
    const double NCO_shield_min = 1e12, NH2_shield_min = 1e13;
    std::memset(S.CO_ss, 0, CHEM_IMAX_COSS * sizeof(double));
    std::memset(S.CO_H2, 0, CHEM_IMAX_COH2 * sizeof(double));

    for (int I = 1; I <= CHEM_IMAX_COSS; I++) {
        double NCO = std::log10(NCO_shield_min) + 0.05 * (I - 1);
        int J = 51;
        for (J = 51; J >= 1; J--) if (NCO >= dat_CO_shield_columns[J-1]) break;
        if (J > 50) J = 50;
        // The Fortran DO loop leaves J = 0 if the test never fires; the
        // subsequent code then indexes CO_shield_columns(0).  Unreachable for
        // this grid (NCO starts at 12.0 == column(1)), and we clamp to J = 1.
        if (J < 1) J = 1;
        double dN = (NCO - dat_CO_shield_columns[J-1])
                  / (dat_CO_shield_columns[J] - dat_CO_shield_columns[J-1]);
        S.CO_ss[I-1] = dN * dat_CO_shield_factors[J]
                     + (1.0 - dN) * dat_CO_shield_factors[J-1];
    }
    for (int I = 1; I <= CHEM_IMAX_COH2; I++) {
        double NH2 = std::log10(NH2_shield_min) + 0.05 * (I - 1);
        int J = 43;
        for (J = 43; J >= 1; J--) if (NH2 >= dat_H2_shield_columns[J-1]) break;
        if (J > 42) J = 42;
        if (J < 1) J = 1;
        double dN = (NH2 - dat_H2_shield_columns[J-1])
                  / (dat_H2_shield_columns[J] - dat_H2_shield_columns[J-1]);
        S.CO_H2[I-1] = dN * dat_H2_shield_factors[J]
                     + (1.0 - dN) * dat_H2_shield_factors[J-1];
    }
}

// ---------------------------------------------------------------------------
// coolinmo.F:1028-1071 -- the four cl entries the Gate-1 generator skipped.
// ---------------------------------------------------------------------------
static double cl52_of(double temp)
{
    if (temp < 1e3) return 0.0;
    return 7.5e-19 * std::exp(-1.18348e5 / temp) / (1.0 + std::sqrt(temp / 1e5));
}
static double cl59_of(double temp)
{
    if (temp < 2e3) return 0.0;
    return 1.1e-19 * std::pow(temp, 0.082) * std::exp(-2.3e5 / temp);
}
static double cl60_of(double temp)
{
    if (temp < 1e2) return 0.0;
    return 9.1e-27 * std::exp(-1.3179e4 / temp)
         / (std::pow(temp, 0.1687) * (1.0 + std::sqrt(temp / 1e5)));
}
static double cl61_of(double temp)
{
    if (temp < 4e3) return 0.0;
    return 5.54e-17 * std::exp(-4.73638e5 / temp)
         / (std::pow(temp, 0.397) * (1.0 + std::sqrt(temp / 1e5)));
}

// evaluate one generated rate into its table slot
static void store_rate(ChemTableStore& S, const RateEntry& e, const ChemGlobals& g,
                       int nmd)
{
    if (!e.fn) return;
    if (std::strcmp(e.kind, "cl") == 0) {
        for (int i = 0; i < nmd; i++)
            S.cltab[(size_t)i * CHEM_NCLTAB + (e.idx - 1)] =
                e.fn(S.temptab[i], g);
    } else if (std::strcmp(e.kind, "ch") == 0) {
        for (int i = 0; i < nmd; i++)
            S.chtab[(size_t)i * CHEM_NCHTAB + (e.idx - 1)] =
                e.fn(S.temptab[i], g);
    } else if (std::strcmp(e.kind, "cr") == 0) {
        S.crtab[e.idx - 1] = e.fn(0.0, g);
    } else if (std::strcmp(e.kind, "crphot") == 0) {
        S.crphot[e.idx - 1] = e.fn(0.0, g);
    } else if (std::strcmp(e.kind, "cst") == 0) {
        S.cst[e.idx - 1] = e.fn(0.0, g);
    }
}

// ===========================================================================
// chem_tables_build
// ===========================================================================
static int chem_tables_populate_slab(ChemTableStore* S, const ChemBuildConfig& cfg, const std::string& dir)
{
    ChemGlobals g;
    g.iflag_mn = cfg.iflag_mn; g.iflag_ad = cfg.iflag_ad;
    g.iflag_atom = cfg.iflag_atom;
    g.iflag_3bh2a = cfg.iflag_3bh2a; g.iflag_3bh2b = cfg.iflag_3bh2b;
    g.iflag_h3pra = cfg.iflag_h3pra;
    g.deff = cfg.deff; g.dust_to_gas_ratio = cfg.dust_to_gas_ratio;
    g.phi_pah = cfg.phi_pah; g.cosmic_ray_ion_rate = cfg.cosmic_ray_ion_rate;
    g.abhe = cfg.abhe;

    // ---- temperature grid (coolinmo.F:209-215) ----
    const int nmd = CHEM_NMD;
    double tmin = 1.0, tmax = 1e8;
    double dtlog = std::log10(tmax) / (nmd - 1);
    g.dtlog = dtlog; g.tmin = tmin; g.tmax = tmax;
    for (int i = 0; i < nmd; i++) S->temptab[i] = std::pow(10.0, i * dtlog);

    // ---- cltab / chtab / crtab / crphot / cst from the generated rates ----
    std::memset(S->cltab, 0, (size_t)nmd * CHEM_NCLTAB * sizeof(double));
    std::memset(S->chtab, 0, (size_t)nmd * CHEM_NCHTAB * sizeof(double));
    std::memset(S->crtab, 0, CHEM_NCRTAB * sizeof(double));
    std::memset(S->crphot, 0, CHEM_NCRPHOT * sizeof(double));
    std::memset(S->cst, 0, CHEM_NCONST * sizeof(double));

    for (int r = 0; r < chem_rate_registry_n; r++)
        store_rate(*S, chem_rate_registry[r], g, nmd);
#if CHEMISTRYNETWORK == 16
    for (int r = 0; r < chem_rate_registry16_n; r++)
        store_rate(*S, chem_rate_registry16[r], g, nmd);
#endif
#if CHEMISTRYNETWORK == 3 || CHEMISTRYNETWORK == 5 || CHEMISTRYNETWORK == 15 || CHEMISTRYNETWORK == 17
    S->crtab[1] = 1.0; // H2 -> H2+ + e-: zeta per H2 as SGChem (cheminmo.F crtab(2))
#endif
    // the four entries with no generated function (see file header)
    for (int i = 0; i < nmd; i++) {
        double t = S->temptab[i];
        S->cltab[(size_t)i * CHEM_NCLTAB + 51] = cl52_of(t);
        S->cltab[(size_t)i * CHEM_NCLTAB + 58] = cl59_of(t);
        S->cltab[(size_t)i * CHEM_NCLTAB + 59] = cl60_of(t);
        S->cltab[(size_t)i * CHEM_NCLTAB + 60] = cl61_of(t);
    }

    // ---- cl1, cl2, cl3, cl6 (spline entries; chem_spline.cc) ----
    {
        std::vector<double> c1(nmd), c2(nmd), c3(nmd), c6(nmd);
        chem_build_cl_tables(S->temptab, nmd, c1.data(), c2.data(),
                             c3.data(), c6.data(), cfg.iflag_atom);
        for (int i = 0; i < nmd; i++) {
            S->cltab[(size_t)i * CHEM_NCLTAB + 0] = c1[i];
            S->cltab[(size_t)i * CHEM_NCLTAB + 1] = c2[i];
            S->cltab[(size_t)i * CHEM_NCLTAB + 2] = c3[i];
            S->cltab[(size_t)i * CHEM_NCLTAB + 5] = c6[i];
        }
    }

    // ---- residual zeroing loops (coolinmo.F:1523-1592) ----
    if (cfg.iflag_atom == 1) {
        // cl6 already includes HI/HeI/HeII excitation cooling
        for (int i = 0; i < nmd; i++) {
            S->cltab[(size_t)i * CHEM_NCLTAB + 51] = 0.0;
            S->cltab[(size_t)i * CHEM_NCLTAB + 58] = 0.0;
            S->cltab[(size_t)i * CHEM_NCLTAB + 59] = 0.0;
            S->cltab[(size_t)i * CHEM_NCLTAB + 60] = 0.0;
        }
    } else if (cfg.iflag_atom == 2 && !cfg.wss_cie) {
        // #ifndef WSS_CIE_COOL -- HeI/HeII excitation + bremsstrahlung are
        // already inside the ca2 fit
        for (int i = 0; i < nmd; i++) {
            S->cltab[(size_t)i * CHEM_NCLTAB + 58] = 0.0;
            S->cltab[(size_t)i * CHEM_NCLTAB + 59] = 0.0;
            S->cltab[(size_t)i * CHEM_NCLTAB + 60] = 0.0;
            S->cltab[(size_t)i * CHEM_NCLTAB + 61] = 0.0;
            S->cltab[(size_t)i * CHEM_NCLTAB + 62] = 0.0;
        }
    }

    // ---- HeI / HeII ionization-fraction tables (coolinmo.F:1595-1619) ----
    std::memcpy(S->HeI, dat_HeI_tbl, CHEM_NHE_TBL * sizeof(double));
    std::memcpy(S->HeII, dat_HeII_tbl, CHEM_NHE_TBL * sizeof(double));

    // ---- approximate temperature derivatives (coolinmo.F:1625-1639) ----
    std::memset(S->dtcltab, 0, (size_t)nmd * CHEM_NCLTAB * sizeof(double));
    for (int i = 0; i < nmd - 1; i++) {
        double dt = 1.0 / (S->temptab[i+1] - S->temptab[i]);
        for (int j = 0; j < CHEM_NCLTAB; j++)
            S->dtcltab[(size_t)i*CHEM_NCLTAB + j] =
                (S->cltab[(size_t)(i+1)*CHEM_NCLTAB + j]
               - S->cltab[(size_t)i*CHEM_NCLTAB + j]) * dt;
    }
    for (int j = 0; j < CHEM_NCLTAB; j++)
        S->dtcltab[(size_t)(nmd-1)*CHEM_NCLTAB + j] =
            S->dtcltab[(size_t)(nmd-2)*CHEM_NCLTAB + j];

    std::memset(S->dtchtab, 0, (size_t)nmd * CHEM_NCHTAB * sizeof(double));
    for (int i = 0; i < nmd - 1; i++) {
        double dt = 1.0 / (S->temptab[i+1] - S->temptab[i]);
        for (int k = 0; k < CHEM_NCHTAB; k++)
            S->dtchtab[(size_t)i*CHEM_NCHTAB + k] =
                (S->chtab[(size_t)(i+1)*CHEM_NCHTAB + k]
               - S->chtab[(size_t)i*CHEM_NCHTAB + k]) * dt;
    }
    for (int k = 0; k < CHEM_NCHTAB; k++)
        S->dtchtab[(size_t)(nmd-1)*CHEM_NCHTAB + k] =
            S->dtchtab[(size_t)(nmd-2)*CHEM_NCHTAB + k];

    // ======================================================================
    // CO rotational cooling (coolinmo.F:1172-1249)
    // ======================================================================
    for (int I = 1; I <= CHEM_NTCO; I++) S->co_temptab[I-1] = 4.0 + 1.0 * I;
    for (int I = 1; I <= CHEM_NCDCO; I++) S->co_colntab[I-1] = 14.4 + 0.1 * I;

    std::memset(S->co_L0, 0, CHEM_NTCO * sizeof(double));
    chem_spline_eval(12, dat_co_temp, dat_co_data_L0, CHEM_NTCO,
                     S->co_temptab, S->co_L0);
    build_2d_table(12, dat_co_temp, 10, dat_co_column, dat_co_data_LTE,
                   CHEM_NTCO, S->co_temptab, CHEM_NCDCO,
                   S->co_colntab, S->co_lte);
    build_2d_table(12, dat_co_temp, 10, dat_co_column, dat_co_data_n05,
                   CHEM_NTCO, S->co_temptab, CHEM_NCDCO,
                   S->co_colntab, S->co_n05);
    build_2d_table(12, dat_co_temp, 10, dat_co_column, dat_co_data_alp,
                   CHEM_NTCO, S->co_temptab, CHEM_NCDCO,
                   S->co_colntab, S->co_alp);
    tderiv_1d(S->co_L0, CHEM_NTCO, S->dTco_L0);
    tderiv_2d(S->co_lte, CHEM_NTCO, CHEM_NCDCO, S->dTco_lte);
    tderiv_2d(S->co_n05, CHEM_NTCO, CHEM_NCDCO, S->dTco_n05);
    tderiv_2d(S->co_alp, CHEM_NTCO, CHEM_NCDCO, S->dTco_alp);

    // ---- CO vibrational cooling (coolinmo.F:1257-1302) ----
    for (int I = 1; I <= CHEM_NTCO_VIB; I++) S->co_vib_temptab[I-1] = 99.0 + 1.0 * I;
    for (int I = 1; I <= CHEM_NCDCO_VIB; I++) S->co_vib_colntab[I-1] = 12.9 + 0.1 * I;
    build_2d_table(6, dat_co_vib_temp, 8, dat_co_vib_column, dat_co_vib_LTE,
                   CHEM_NTCO_VIB, S->co_vib_temptab, CHEM_NCDCO_VIB,
                   S->co_vib_colntab, S->co_vib_LTE);
    tderiv_2d(S->co_vib_LTE, CHEM_NTCO_VIB, CHEM_NCDCO_VIB, S->dTco_vib_LTE);

    // ======================================================================
    // H2O rotational cooling (coolinmo.F:1304-1464)
    // ======================================================================
    for (int I = 1; I <= CHEM_NTH2O; I++) S->h2o_temptab[I-1] = 9.0 + 1.0 * I;
    for (int I = 1; I <= CHEM_NCDH2O; I++) S->h2o_colntab[I-1] = 9.9 + 0.1 * I;

    const int nlow = 6, nhigh = 5, nh2o_temp = 11, nh2o_col = 10;
    double h2o_temp[11], L0_o[11], L0_p[11];
    for (int I = 1; I <= nlow; I++) {
        L0_o[I-1] = dat_h2o_L0_low_ortho[I-1];
        L0_p[I-1] = dat_h2o_L0_low_para[I-1];
        h2o_temp[I-1] = dat_h2o_temp_low[I-1];
    }
    for (int I = nlow + 1; I <= nh2o_temp; I++) {
        L0_o[I-1] = dat_h2o_L0_high[I - nlow - 1];
        L0_p[I-1] = dat_h2o_L0_high[I - nlow - 1];
        h2o_temp[I-1] = dat_h2o_temp_high[I - nlow - 1];
    }

    // merge low/high into the (nh2o_temp x nh2o_column) raw blocks
    std::vector<double> LTE_o(110), LTE_p(110), ALP_o(110), ALP_p(110),
                        N05_o(110), N05_p(110);
    for (int J = 1; J <= nh2o_col; J++)
        for (int I = 1; I <= nh2o_temp; I++) {
            int idx1 = I + (J - 1) * nh2o_temp;
            if (I <= nlow) {
                int idx2 = I + (J - 1) * nlow;
                LTE_o[idx1-1] = dat_h2o_LTE_low_ortho[idx2-1];
                LTE_p[idx1-1] = dat_h2o_LTE_low_para[idx2-1];
                ALP_o[idx1-1] = dat_h2o_alp_low_ortho[idx2-1];
                ALP_p[idx1-1] = dat_h2o_alp_low_para[idx2-1];
                N05_o[idx1-1] = dat_h2o_n05_low_ortho[idx2-1];
                N05_p[idx1-1] = dat_h2o_n05_low_para[idx2-1];
            } else {
                int idx2 = (I - nlow) + (J - 1) * nhigh;
                LTE_o[idx1-1] = dat_h2o_LTE_high[idx2-1];
                LTE_p[idx1-1] = dat_h2o_LTE_high[idx2-1];
                ALP_o[idx1-1] = dat_h2o_alp_high[idx2-1];
                ALP_p[idx1-1] = dat_h2o_alp_high[idx2-1];
                N05_o[idx1-1] = dat_h2o_n05_high[idx2-1];
                N05_p[idx1-1] = dat_h2o_n05_high[idx2-1];
            }
        }

    std::memset(S->h2o_L0_o, 0, CHEM_NTH2O * sizeof(double));
    std::memset(S->h2o_L0_p, 0, CHEM_NTH2O * sizeof(double));
    chem_spline_eval(nh2o_temp, h2o_temp, L0_o, CHEM_NTH2O,
                     S->h2o_temptab, S->h2o_L0_o);
    chem_spline_eval(nh2o_temp, h2o_temp, L0_p, CHEM_NTH2O,
                     S->h2o_temptab, S->h2o_L0_p);

    build_2d_table(nh2o_temp, h2o_temp, nh2o_col, dat_h2o_column, LTE_o.data(),
                   CHEM_NTH2O, S->h2o_temptab, CHEM_NCDH2O,
                   S->h2o_colntab, S->h2o_LTE_o);
    build_2d_table(nh2o_temp, h2o_temp, nh2o_col, dat_h2o_column, N05_o.data(),
                   CHEM_NTH2O, S->h2o_temptab, CHEM_NCDH2O,
                   S->h2o_colntab, S->h2o_n05_o);
    build_2d_table(nh2o_temp, h2o_temp, nh2o_col, dat_h2o_column, ALP_o.data(),
                   CHEM_NTH2O, S->h2o_temptab, CHEM_NCDH2O,
                   S->h2o_colntab, S->h2o_alp_o);
    build_2d_table(nh2o_temp, h2o_temp, nh2o_col, dat_h2o_column, LTE_p.data(),
                   CHEM_NTH2O, S->h2o_temptab, CHEM_NCDH2O,
                   S->h2o_colntab, S->h2o_LTE_p);
    build_2d_table(nh2o_temp, h2o_temp, nh2o_col, dat_h2o_column, N05_p.data(),
                   CHEM_NTH2O, S->h2o_temptab, CHEM_NCDH2O,
                   S->h2o_colntab, S->h2o_n05_p);
    build_2d_table(nh2o_temp, h2o_temp, nh2o_col, dat_h2o_column, ALP_p.data(),
                   CHEM_NTH2O, S->h2o_temptab, CHEM_NCDH2O,
                   S->h2o_colntab, S->h2o_alp_p);

    tderiv_1d(S->h2o_L0_o, CHEM_NTH2O, S->dTh2o_L0_o);
    tderiv_1d(S->h2o_L0_p, CHEM_NTH2O, S->dTh2o_L0_p);
    tderiv_2d(S->h2o_LTE_o, CHEM_NTH2O, CHEM_NCDH2O, S->dTh2o_LTE_o);
    tderiv_2d(S->h2o_n05_o, CHEM_NTH2O, CHEM_NCDH2O, S->dTh2o_n05_o);
    tderiv_2d(S->h2o_alp_o, CHEM_NTH2O, CHEM_NCDH2O, S->dTh2o_alp_o);
    tderiv_2d(S->h2o_LTE_p, CHEM_NTH2O, CHEM_NCDH2O, S->dTh2o_LTE_p);
    tderiv_2d(S->h2o_n05_p, CHEM_NTH2O, CHEM_NCDH2O, S->dTh2o_n05_p);
    tderiv_2d(S->h2o_alp_p, CHEM_NTH2O, CHEM_NCDH2O, S->dTh2o_alp_p);

    // ---- H2O vibrational cooling (coolinmo.F:1466-1517) ----
    for (int I = 1; I <= CHEM_NTH2O_VIB; I++) S->h2o_vib_temptab[I-1] = 99.0 + 1.0 * I;
    for (int I = 1; I <= CHEM_NCDH2O_VIB; I++) S->h2o_vib_colntab[I-1] = 12.9 + 0.1 * I;
    build_2d_table(6, dat_h2o_vib_temp, 8, dat_h2o_vib_column, dat_h2o_vib_LTE,
                   CHEM_NTH2O_VIB, S->h2o_vib_temptab, CHEM_NCDH2O_VIB,
                   S->h2o_vib_colntab, S->h2o_vib_LTE);
    tderiv_2d(S->h2o_vib_LTE, CHEM_NTH2O_VIB, CHEM_NCDH2O_VIB, S->dTh2o_vib_LTE);

    // ---- photoinit + CO shielding + ISRF + hng ----
    build_phtab(S->phtab);
    build_co_shielding(*S);
    std::memcpy(S->chi_mathis, dat_chi_tab_mathis, CHEM_NCHI * sizeof(double));
    std::memcpy(S->chi_black,  dat_chi_tab_black,  CHEM_NCHI * sizeof(double));
    std::memcpy(S->hng,        dat_hng,            CHEM_NHNG * sizeof(double));

    // ---- data files ----
    if (cfg.wss_cie && read_wss(dir, *S))    return 1;
    if (read_h2_opac(dir, *S))               return 1;
    if (read_temp_gamma(dir, *S))            return 1;
    if (!cfg.wss_cie) for (int k = 0; k < 9; k++) std::memset(S->wss[k], 0, CHEM_NWSS * sizeof(double));
    return 0;
}

int chem_tables_build(ChemTables& T, const ChemBuildConfig& cfg,
                      const char* datadir)
{
    ChemTableStore* S = new ChemTableStore();
    std::string dir(datadir);
    const size_t ndouble = chem_table_store_bind(*S, nullptr);
    S->slab_ndouble = ndouble;

    int mpi_active = 0;
#ifndef SGCHEM_NO_MPI
    MPI_Initialized(&mpi_active);
    if (mpi_active) {
        int mpi_fin = 0;
        MPI_Finalized(&mpi_fin);
        if (mpi_fin) mpi_active = 0;
    }
#endif

    if (mpi_active) {
#ifndef SGCHEM_NO_MPI
        S->use_mpi_win = true;
        gizmo_node_comm_init();
        int world_rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

        MPI_Info win_info = MPI_INFO_NULL;
        MPI_Info_create(&win_info);
        MPI_Info_set(win_info, "alloc_shared_noncontig", "false");
#if defined(MPI_VERSION) && MPI_VERSION >= 4
        MPI_Info_set(win_info, "mpi_assert_memory_alloc_kinds", "system");
#endif
        double* seg = nullptr;
        MPI_Aint segsize = (GizmoNodeRankOfTask == 0) ? (MPI_Aint)(ndouble * sizeof(double)) : 0;
        MPI_Win_allocate_shared(segsize, (int)sizeof(double), win_info, GizmoNodeComm, &seg, &S->win);
        MPI_Info_free(&win_info);
        {
            MPI_Aint qsz = 0; int disp_unit = 0;
            MPI_Win_shared_query(S->win, 0, &qsz, &disp_unit, &seg);
        }
        S->slab = seg;
        chem_table_store_bind(*S, S->slab);
        if (GizmoNodeRankOfTask == 0) std::memset(S->slab, 0, ndouble * sizeof(double));
        MPI_Barrier(GizmoNodeComm);

        int err = 0;
        if (world_rank == 0) {
            err = chem_tables_populate_slab(S, cfg, dir);
        }
        MPI_Bcast(&err, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (err) {
            chem_table_store_free(S);
            return 1;
        }

        MPI_Comm leaders = MPI_COMM_NULL;
        MPI_Comm_split(MPI_COMM_WORLD, (GizmoNodeRankOfTask == 0) ? 0 : MPI_UNDEFINED, world_rank, &leaders);
        if (leaders != MPI_COMM_NULL) {
            const size_t chunk = 4000000; /* 4M doubles (~32 MB < INT_MAX) */
            for (size_t off = 0; off < ndouble; off += chunk) {
                size_t this_chunk = (off + chunk > ndouble) ? (ndouble - off) : chunk;
                MPI_Bcast(S->slab + off, (int)this_chunk, MPI_DOUBLE, 0, leaders);
            }
            MPI_Comm_free(&leaders);
        }
        MPI_Win_fence(0, S->win); MPI_Barrier(GizmoNodeComm); MPI_Win_fence(0, S->win);
#endif
    } else {
        S->slab = static_cast<double*>(std::calloc(ndouble, sizeof(double)));
        if (!S->slab) { delete S; return 1; }
        chem_table_store_bind(*S, S->slab);
        if (chem_tables_populate_slab(S, cfg, dir)) {
            chem_table_store_free(S);
            return 1;
        }
    }

    const double tmin = 1.0, tmax = 1e8;
    const double dtlog = std::log10(tmax) / (CHEM_NMD - 1);

    // ---- publish ----
    std::memset(&T, 0, sizeof(T));
    T.owner = S;
    T.temptab = S->temptab;
    T.cltab   = reinterpret_cast<const double (*)[CHEM_NCLTAB]>(S->cltab);
    T.dtcltab = reinterpret_cast<const double (*)[CHEM_NCLTAB]>(S->dtcltab);
    T.chtab   = reinterpret_cast<const double (*)[CHEM_NCHTAB]>(S->chtab);
    T.dtchtab = reinterpret_cast<const double (*)[CHEM_NCHTAB]>(S->dtchtab);
    T.crtab = S->crtab; T.crphot = S->crphot;
    T.phtab = S->phtab; T.cst = S->cst;
    T.dtlog = dtlog; T.tmin = tmin; T.tmax = tmax;

    T.co_temptab = S->co_temptab; T.co_colntab = S->co_colntab;
    T.co_L0 = S->co_L0;           T.dTco_L0 = S->dTco_L0;
    T.co_lte = S->co_lte;         T.dTco_lte = S->dTco_lte;
    T.co_n05 = S->co_n05;         T.dTco_n05 = S->dTco_n05;
    T.co_alp = S->co_alp;         T.dTco_alp = S->dTco_alp;
    T.co_vib_temptab = S->co_vib_temptab;
    T.co_vib_colntab = S->co_vib_colntab;
    T.co_vib_LTE_final = S->co_vib_LTE;
    T.dTco_vib_LTE = S->dTco_vib_LTE;

    T.h2o_temptab = S->h2o_temptab; T.h2o_colntab = S->h2o_colntab;
    T.h2o_L0_ortho = S->h2o_L0_o;   T.dTh2o_L0_ortho = S->dTh2o_L0_o;
    T.h2o_L0_para  = S->h2o_L0_p;   T.dTh2o_L0_para  = S->dTh2o_L0_p;
    T.h2o_LTE_ortho = S->h2o_LTE_o; T.dTh2o_LTE_ortho = S->dTh2o_LTE_o;
    T.h2o_n05_ortho = S->h2o_n05_o; T.dTh2o_n05_ortho = S->dTh2o_n05_o;
    T.h2o_alp_ortho = S->h2o_alp_o; T.dTh2o_alp_ortho = S->dTh2o_alp_o;
    T.h2o_LTE_para  = S->h2o_LTE_p; T.dTh2o_LTE_para  = S->dTh2o_LTE_p;
    T.h2o_n05_para  = S->h2o_n05_p; T.dTh2o_n05_para  = S->dTh2o_n05_p;
    T.h2o_alp_para  = S->h2o_alp_p; T.dTh2o_alp_para  = S->dTh2o_alp_p;
    T.h2o_vib_temptab = S->h2o_vib_temptab;
    T.h2o_vib_colntab = S->h2o_vib_colntab;
    T.h2o_vib_LTE_final = S->h2o_vib_LTE;
    T.dTh2o_vib_LTE = S->dTh2o_vib_LTE;

    T.h2_opac_temp = S->h2_opac_temp;
    T.h2_opac_column = S->h2_opac_column;
    T.h2_opac = S->h2_opac;

    T.wss_C = S->wss[0]; T.wss_N = S->wss[1];
    T.wss_O = S->wss[2]; T.wss_Ne = S->wss[3];
    T.wss_Mg = S->wss[4]; T.wss_Si = S->wss[5];
    T.wss_S = S->wss[6]; T.wss_Ca = S->wss[7];
    T.wss_Fe = S->wss[8];
    T.HeI_tbl = S->HeI; T.HeII_tbl = S->HeII;
    T.CO_self_shielding = S->CO_ss;
    T.CO_H2_shielding = S->CO_H2;
    T.chi_tab_mathis = S->chi_mathis;
    T.chi_tab_black = S->chi_black;
    T.temp_table = S->temp_table;
    T.gamma_table = S->gamma_table;
    T.eh2_table = S->eh2_table;
    T.hng = S->hng;
    return 0;
}

void chem_tables_free(ChemTables& T)
{
    if (T.owner) { chem_table_store_free(static_cast<ChemTableStore*>(T.owner)); }
    std::memset(&T, 0, sizeof(T));
}
