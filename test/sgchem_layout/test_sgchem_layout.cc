/* Checks of the SGCHEM species layout, element clamps, electron count and temperature index for one network.
   Compiled by test_sgchem_layout.py with -DCHEMISTRYNETWORK=5 or 17. All expected values are written out here by hand from the
   definition of the networks, not computed with the functions under test. */
#include "../../src/cooling/sgchem/sgchem_network.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

static int npass = 0, nfail = 0;
static void check(const char *name, bool ok, double got = 0, double want = 0)
{
    if(ok) {npass++; return;}
    nfail++; printf("FAILED %s: got %.17g, expected %.17g\n", name, got, want);
}
static void close_to(const char *name, double got, double want, double tol = 1e-14)
{
    check(name, std::fabs(got - want) <= tol * std::fabs(want), got, want);
}

static void fill_cell(ChemCell &c)
{
    c = ChemCell();
    c.abhe = ABHE; c.abundc = 1.4e-4; c.abundo = 3.2e-4; c.abundsi = 1.5e-5; c.abundD = 2.6e-5;
}

/* atoms of each element held by the species, counted from the chemical formulas */
struct Atoms {double h, he, c, o, d;};
static Atoms count_atoms(const double *ab)
{
    Atoms a;
#if (CHEMISTRYNETWORK == 17)
    a.h = 2 * ab[0] + ab[1] + ab[6]; a.he = ab[3] + ab[4]; a.d = ab[5] + ab[6];
#else
    a.h = 2 * ab[0] + ab[1]; a.he = 0; a.d = 0;
#endif
    a.c = a.o = ab[2];
    return a;
}

static void test_slots()
{
    check("energy slot is the last variable", ITMP == NSPEC - 1, ITMP, NSPEC - 1);
    check("H2 H+ CO slots", IH2 == 0 && IHP == 1 && ICO == 2);
#if (CHEMISTRYNETWORK == 17)
    check("species count", TRAC_NUM == 7, TRAC_NUM, 7);
    check("He+ He++ D+ HD slots", IHEP == 3 && IHEPP == 4 && IDP == 5 && IHD == 6);
    const double w[] = {2, 1, 28, 4, 4, 2, 3};
#else
    check("species count", TRAC_NUM == 3, TRAC_NUM, 3);
    const double w[] = {2, 1, 28};
#endif
    for(int k = 0; k < TRAC_NUM; k++) {close_to("molecular weight", sgchem_trac_molwt(k), w[k]);}
#ifdef SGCHEM_PRIMORDIAL_HELIUM
    close_to("helium mass fraction", 4 * ABHE / (1 + 4 * ABHE), 0.24, 1e-2);
#else
    close_to("helium mass fraction", 4 * ABHE / (1 + 4 * ABHE), 0.286, 1e-2);
#endif
}

static void test_clamps()
{
    ChemCell c; fill_cell(c);
    const double pool_co = 1.4e-4; /* carbon is the scarcer of the two */
    srand(1);
    int limited = 0, untouched = 0;
    for(int trial = 0; trial < 20000; trial++)
    {
        double ab[TRAC_NUM], in[TRAC_NUM];
        const double scale = (trial % 2) ? 0.2 : 3.0; /* below and above the element abundances */
        const double top[] = {0.5, 1.0, pool_co, ABHE, ABHE, 2.6e-5, 2.6e-5};
        for(int k = 0; k < TRAC_NUM; k++) {in[k] = ab[k] = scale * top[k] * (rand() / (double)RAND_MAX);}
        const Atoms a = count_atoms(in);
        const bool allowed = a.h <= 1 && a.c <= pool_co && a.he <= ABHE && a.d <= 2.6e-5;
        sgchem_clamp_pools(ab, c);
        const Atoms b = count_atoms(ab); const double e = 1 + 1e-13;
        check("hydrogen within its abundance", b.h <= e, b.h, 1);
        check("carbon within its abundance", b.c <= pool_co * e, b.c, pool_co);
        check("helium within its abundance", b.he <= ABHE * e, b.he, ABHE);
        check("deuterium within its abundance", b.d <= 2.6e-5 * e, b.d, 2.6e-5);
        if(allowed) {untouched++; for(int k = 0; k < TRAC_NUM; k++) {check("allowed state unchanged", ab[k] == in[k], ab[k], in[k]);}}
        else
        {
            limited++;
            for(int k = 0; k < TRAC_NUM; k++) {check("species only lowered, not negative", ab[k] >= 0 && ab[k] <= in[k] * e, ab[k], in[k]);}
            if(a.c > pool_co) {close_to("CO at the limit", ab[2], pool_co, 1e-13);}
            if(a.he > ABHE) {close_to("helium at the limit", b.he, ABHE, 1e-13);}
            if(a.h > 1 + 1e-4) {close_to("hydrogen at the limit", b.h, 1, 1e-13);} /* 1e-4: the deuterium limit may already have lowered HD */
            close_to("H2 to H+ ratio kept", ab[0] * in[1], ab[1] * in[0], 1e-13);
        }
    }
    check("both kinds of states were tried", limited > 1000 && untouched > 1000, limited, untouched);
    /* oxygen scarcer than carbon */
    fill_cell(c); c.abundo = 1e-5;
    double ab[TRAC_NUM] = {0}; ab[ICO] = 1e-4;
    sgchem_clamp_pools(ab, c); close_to("CO limited by oxygen", ab[ICO], 1e-5);
    /* a negative element abundance, round-off of the caller, counts as none */
    c.abundc = -1e-5; ab[ICO] = 1e-4;
    sgchem_clamp_pools(ab, c); check("negative carbon, no CO", ab[ICO] == 0, ab[ICO], 0);
    /* no metals: no CO */
    c.abundc = 0; ab[ICO] = 1e-4;
    sgchem_clamp_pools(ab, c); check("no carbon, no CO", ab[ICO] == 0, ab[ICO], 0);
}

static void test_electrons()
{
    ChemCell c; fill_cell(c);
    double ab[TRAC_NUM] = {0};
    ab[IH2] = 0.3; ab[IHP] = 0.01; ab[ICO] = 4e-5;
    double want = 0.01 + (1.4e-4 - 4e-5) + 1.5e-5;
#if (CHEMISTRYNETWORK == 17)
    ab[IHEP] = 0.002; ab[IHEPP] = 0.003; ab[IDP] = 1e-6; ab[IHD] = 2e-6;
    want += 0.002 + 2 * 0.003 + 1e-6;
#endif
    close_to("electrons per hydrogen nucleus", sgchem_electrons(ab, c), want);
    ab[ICO] = 2e-4; /* more CO than carbon: no negative C+ */
    close_to("electrons with no free carbon", sgchem_electrons(ab, c), want - (1.4e-4 - 4e-5));
#if (CHEMISTRYNETWORK == 17)
    c.abundD = 0; /* a cell without deuterium: no electrons from D+ */
    close_to("electrons without deuterium", sgchem_electrons(ab, c), want - (1.4e-4 - 4e-5) - 1e-6);
#endif
}

static void test_temperature_index()
{
    std::vector<double> T(CHEM_NMD); ChemTables t = ChemTables();
    t.dtlog = 8.0 / (CHEM_NMD - 1);
    for(int i = 0; i < CHEM_NMD; i++) {T[i] = std::pow(10.0, i * t.dtlog);}
    t.temptab = T.data(); t.tmin = T[0]; t.tmax = T[CHEM_NMD - 1];
    ChemTIdx r = chem_temp_index(1.0, t); check("first temperature", r.itemp == 1 && r.dtemp == 0 && !r.flag_bad, r.itemp, 1);
    r = chem_temp_index(0.5, t); check("below the table", r.itemp == 1 && r.dtemp == 0 && r.temp == 0.5 && !r.flag_bad, r.itemp, 1);
    r = chem_temp_index(t.tmax, t); check("last temperature", r.itemp == CHEM_NMD && r.dtemp == 0, r.itemp, CHEM_NMD);
    r = chem_temp_index(1e12, t); check("above the table", r.itemp == CHEM_NMD && r.dtemp == 0, r.itemp, CHEM_NMD);
    const double bad[] = {0.0, -5.0, std::nan("")};
    for(double b : bad) {r = chem_temp_index(b, t); check("unusable temperature is flagged", r.flag_bad == 1 && r.itemp == 1 && r.temp == t.tmin, r.itemp, 1);}
    /* linear function of T in the table: the interpolation returns it exactly at any temperature in between */
    std::vector<double> ch((size_t)CHEM_NMD * CHEM_NCHTAB, 0.0), dch((size_t)CHEM_NMD * CHEM_NCHTAB, 0.0);
    const int k = 25;
    for(int i = 0; i < CHEM_NMD; i++) {ch[(size_t)i * CHEM_NCHTAB + k - 1] = 3.0 * T[i] + 7.0; dch[(size_t)i * CHEM_NCHTAB + k - 1] = 3.0;}
    t.chtab = (const double (*)[CHEM_NCHTAB])ch.data(); t.dtchtab = (const double (*)[CHEM_NCHTAB])dch.data();
    std::vector<double> cl((size_t)CHEM_NMD * CHEM_NCLTAB, 0.0), dcl((size_t)CHEM_NMD * CHEM_NCLTAB, 0.0);
    for(int i = 0; i < CHEM_NMD; i++) {cl[(size_t)i * CHEM_NCLTAB + k - 1] = 5.0 * T[i] + 11.0; dcl[(size_t)i * CHEM_NCLTAB + k - 1] = 5.0;}
    t.cltab = (const double (*)[CHEM_NCLTAB])cl.data(); t.dtcltab = (const double (*)[CHEM_NCLTAB])dcl.data();
    for(int j = 0; j < 100000; j++)
    {
        const double temp = std::pow(10.0, 8.0 * (j + 0.5) / 100000);
        r = chem_temp_index(temp, t);
        check("row brackets the temperature", T[r.itemp-1] <= temp * (1 + 1e-12) && temp <= T[r.itemp < CHEM_NMD ? r.itemp : CHEM_NMD - 1] * (1 + 1e-12), r.itemp, temp);
        close_to("interpolated value", chem_CH(t, k, r), 3.0 * temp + 7.0, 1e-13);
        close_to("interpolated cooling value", chem_CL(t, k, r), 5.0 * temp + 11.0, 1e-13);
    }
}

static void test_constants() /* the decimals of the original, rounded once to single precision */
{
    close_to("electron volt", CHEM_EV, 1.60219e-12, 6e-8);
    close_to("Boltzmann constant", CHEM_KBOLTZ, 1.38066e-16, 6e-8);
    close_to("proton mass", CHEM_PROTONMASS, 1.6726e-24, 6e-8);
    check("constants are single-precision values", (double)(float)CHEM_EV == CHEM_EV && (double)(float)CHEM_KBOLTZ == CHEM_KBOLTZ && (double)(float)CHEM_PROTONMASS == CHEM_PROTONMASS);
}

int main()
{
    test_slots(); test_clamps(); test_electrons(); test_temperature_index(); test_constants();
    printf("network %d: %d checks passed, %d failed; ChemCell %d bytes\n", CHEMISTRYNETWORK, npass, nfail, (int)sizeof(ChemCell));
    return nfail ? 1 : 0;
}
