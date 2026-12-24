// SGChem network 5 (src/cooling/sgchem) in single cells against closed-form solutions. In each test all processes but one or two are off through
// the inputs of the cell (no dust, no light, no cosmic rays, no metals, low density), so that the rate equations have an exact solution. The rate
// coefficients of the expected solution are those of the rate functions (rates_gen.h) and of the photochemical table, not numbers written here; the few
// constants that the network itself writes out (Nelson & Langer 1997, 20 eV per cosmic-ray ionization, Compton cooling) are named where they are used.
//
// Two ways to run a cell:
//   Isothermal: the right-hand side chem_network5 with the integrator ChemBdf at a fixed temperature. The network has no such switch: it computes the
//     temperature from the energy, so the energy is set to (3/2) k T times the particles of each state. Relative tolerance 1e-8; the solutions must hold
//     to 1e-6, a hundred tolerances, which is what a multistep integrator gathers over some hundred steps (measured: up to 4e-7).
//   chem_solve: the solver that GIZMO calls, with its substeps and the energy equation, where the solution does not depend on the temperature or is the
//     temperature. Built with CHEM_RTOL 1e-6 (the default 1e-4 is for runs); bounds are given with each test.
// Nothing here needs data files or a GIZMO build: the three files of the tables are written to a temporary directory (monatomic energies, transparent H2
// lines, no metal cooling).
#define CHEMISTRYNETWORK 5
#define CHEM_RTOL 1e-6
#include "test_harness.h"
#include "../../src/cooling/sgchem/chem_tables_build.cc" // the tables and the rate functions: test_unit.py compiles this one file
#include "../../src/cooling/sgchem/rates_gen.cc"
#include "../../src/cooling/sgchem/chem_solve.h"
#include <algorithm>
#include <string>
#include <unistd.h>
#include <vector>

// ---- tables ----
struct Tables {
    ChemTables T; ChemGlobals g; std::vector<double> memory; std::string error;
    Tables() : T(), g(), memory(chem_tables_size()) {
        const char* tmp = std::getenv("TMPDIR");
        std::string d = std::string(tmp ? tmp : "/tmp") + "/sgchem_analytic_XXXXXX";
        if (!mkdtemp(&d[0])) {error = "no temporary directory"; return;}
        const std::string names[3] = {d + "/energy-table-x.txt", d + "/H2-cooling-ratios.dat", d + "/wss_z_collis.txt"};
        FILE* f = std::fopen(names[0].c_str(), "w"); // energy per particle over k [K] -> temperature, adiabatic index: monatomic at every H2 share
        for (int block = 0; block < CHEM_NENERGY_X; block++) for (int i = 1; i <= CHEM_NENERGY; i++) std::fprintf(f, "%d %.17g %.17g\n", i, 2. * i / 3., 5. / 3.);
        std::fclose(f);
        f = std::fopen(names[1].c_str(), "w"); // log10 T, log10 column density, log10 of the escaping share of the H2 lines: all escape
        for (int i = 0; i < CHEM_NH2OP; i++) for (int j = 0; j < CHEM_NH2OP; j++) std::fprintf(f, "%.2f %.1f 0.0\n", 1.5 + 0.03 * i, 17 + 0.1 * j);
        std::fclose(f);
        f = std::fopen(names[2].c_str(), "w"); // T and 24 cooling rates of hot gas: none
        for (int i = 0; i < CHEM_NTMETAL; i++) {
            std::fprintf(f, "%.8g", std::pow(10., 2 + 6.98185 * i / (CHEM_NTMETAL - 1)));
            for (int k = 0; k < 15 + CHEM_NMETAL; k++) std::fprintf(f, " 1e-40");
            std::fprintf(f, "\n");
        }
        std::fclose(f);
        const ChemTableInput input = {d.c_str(), 1, 0.5, ABHE};
        chem_tables_build(T, input, memory.data(), error);
        for (const std::string& name : names) std::remove(name.c_str());
        rmdir(d.c_str());
        g.deff = input.deff; g.phi_pah = input.phi_pah; g.abhe = input.abhe; g.dtlog = T.dtlog; g.tmin = T.tmin;
    }
};
static Tables& tables() {static Tables t; return t;}

// temperature of the table row nearest to `temp`: there the table holds the value of the rate function, without interpolation
static double row_temperature(double temp) {return tables().T.temptab[(int)std::lround(std::log10(temp) / tables().T.dtlog)];}

// a cell in the dark without dust, cosmic rays and metals, with the options of sgchem_fill_cell (sgchem_gas.h). The shielding length of 1 cm leaves no column
static ChemCell dark_cell(double n) {
    ChemCell c = {};
    c.tab = &tables().T; c.yn = n; c.dl = 1; c.divv = 1e-15; c.abhe = ABHE; c.tdust = 10;
    c.deff = 1; c.phi_pah = 0.5; c.h2_form_ex = 0.84; c.h2_form_kin = 0.12; c.f_rsc = 1; c.AV_conversion_factor = 5.348e-22;
    return c;
}

// energy density [erg cm^-3] of monatomic gas at the temperature `temp`, with the particles that the network counts
static double energy_at(const ChemCell& c, const double* ab, double temp) {return 1.5 * CHEM_KBOLTZ * temp * c.yn * (1 + c.abhe - ab[IH2] + sgchem_electrons(ab, c));}

// ---- the species at a fixed temperature ----
struct Isothermal {
    ChemCell c; double temp, t; ChemBdf<TRAC_NUM> bdf;
    Isothermal(const ChemCell& cell, double temperature, const double* ab) : c(cell), temp(temperature), t(0), bdf() {
        const double atol[TRAC_NUM] = {1e-30, 1e-30, 1e-30};
        chem_photo_rates(c, ab[IH2], ab[ICO]);
        bdf.create();
        bdf.reinit(0., ab, 1e-8, atol, 100000);
    }
    int to(double time, double* ab) { // 0 or the integrator's failure
        auto rhs = [this](double, const double* x, double* dx) {
            double y[NSPEC], ydot[NSPEC];
            for (int i = 0; i < TRAC_NUM; i++) y[i] = x[i];
            y[ITMP] = energy_at(c, x, temp);
            const int refused = chem_network5(c, y, ydot);
            for (int i = 0; i < TRAC_NUM; i++) dx[i] = ydot[i];
            return refused;
        };
        const int flag = bdf.solve(rhs, time, ab, &t);
        return (flag < 0) ? flag : 0;
    }
};

static double relative(double a, double b) {return std::fabs(a - b) / std::fabs(b);}
static const double TOL = 1e-6; // of the isothermal solutions: see the top of the file

// x(H+) for dx/dt = n (x + m) (k (1 - x) - alpha x): ionization by electron collisions (k) and radiative recombination (alpha) at the density n, with
// m electrons per hydrogen nucleus from metals. Separable: (x + m) / (x_eq - x) grows as exp(n (k + alpha) (x_eq + m) t), x_eq = k / (k + alpha).
static double ionization(double x0, double m, double k, double alpha, double n, double t) {
    const double x_eq = k / (k + alpha), inverse = (x_eq - x0) / (x0 + m) * std::exp(-n * (k + alpha) * (x_eq + m) * t);
    return (x_eq - m * inverse) / (1 + inverse);
}

TEST_CASE("radiative recombination alone: x = x0 / (1 + alpha n x0 t); with electrons from C+ and Si+ it turns into an exponential decay") {
    CHECK(tables().error.empty());
    const double temp = row_temperature(1e3), n = 1, alpha = rate_ch13(temp, tables().g);
    CHECK(rate_ch11(temp, tables().g) < 1e-40 * alpha); // no collisional ionization at 1000 K
    double worst = 0;
    {
        ChemCell c = dark_cell(n);
        double ab[TRAC_NUM] = {0, 1, 0};
        Isothermal run(c, temp, ab);
        for (double tau : {0.1, 1., 10., 1e3, 1e5}) { // alpha n x0 t
            CHECK(run.to(tau / (alpha * n), ab) == 0);
            worst = std::max(worst, relative(ab[IHP], 1 / (1 + tau)));
            CHECK(ab[IH2] == 0 && ab[ICO] == 0);
        }
    }
    std::printf("RESULT recombination of pure hydrogen: largest relative error %.1e\n", worst);
    CHECK(worst < TOL);
    worst = 0;
    {
        ChemCell c = dark_cell(n);
        c.abundc = 1.4e-4; c.abundo = 3.2e-4; c.abundsi = 1.5e-5;
        const double m = c.abundc + c.abundsi; // CO cannot form without H2: all carbon stays C+
        double ab[TRAC_NUM] = {0, 1, 0};
        Isothermal run(c, temp, ab);
        for (double tau : {0.1, 1., 10., 1e3, 1e4, 3e4}) { // at 1e4 the hydrogen has as many electrons as the metals; later x falls as exp(-alpha n m t)
            CHECK(run.to(tau / (alpha * n), ab) == 0);
            worst = std::max(worst, relative(ab[IHP], ionization(1, m, 0, alpha, n, tau / (alpha * n))));
            CHECK(ab[IH2] == 0 && ab[ICO] == 0);
        }
        CHECK(ab[IHP] < 0.1 * m && ab[IHP] > 1e-3 * m); // the exponential part was reached
    }
    std::printf("RESULT recombination with metal electrons: largest relative error %.1e\n", worst);
    CHECK(worst < TOL);
}

TEST_CASE("collisional ionization and recombination in the dark: logistic growth to the equilibrium x = k / (k + alpha)") {
    const double n = 1e-2;
    double worst = 0, worst_growth = 0, worst_eq = 0, low = 1, high = 0;
    for (double near_temp : {1.2e4, 1.5e4, 2e4, 5e4, 3e5}) {
        const double temp = row_temperature(near_temp), k = rate_ch11(temp, tables().g), alpha = rate_ch13(temp, tables().g), x_eq = k / (k + alpha);
        low = std::min(low, x_eq); high = std::max(high, x_eq);
        for (double x0 : {1e-6, 1.}) { // from below: exponential growth by the electrons of the gas itself, then saturation. From above: recombination
            for (double m : {0., 1.55e-4}) {
                ChemCell c = dark_cell(n);
                c.abundc = m * 1.4 / 1.55; c.abundo = 2 * m; c.abundsi = m * 0.15 / 1.55;
                double ab[TRAC_NUM] = {0, x0, 0};
                Isothermal run(c, temp, ab);
                const double rate = n * (k + alpha) * (x_eq + m);
                for (double tau : {0.3, 1., 3., 10., 20., 60.}) {
                    CHECK(run.to(tau / rate, ab) == 0);
                    double& w = (x0 < x_eq && m == 0) ? worst_growth : worst;
                    w = std::max(w, relative(ab[IHP], ionization(x0, m, k, alpha, n, tau / rate)));
                }
                worst_eq = std::max(worst_eq, relative(ab[IHP], x_eq));
            }
        }
    }
    std::printf("RESULT ionization and recombination: largest relative error %.1e, in the growth without metals %.1e, at the end from the equilibrium %.1e; equilibria from %.1e to %.6f\n",
                worst, worst_growth, worst_eq, low, high);
    CHECK(low < 0.05 && high > 0.999); // the temperatures cover nearly neutral to fully ionized gas
    CHECK(worst < TOL);
    CHECK(worst_growth < 10 * TOL); // x grows by e in each of 14 times 1 / (n k): the relative errors of the 400 steps add up (measured: 4e-6)
    CHECK(worst_eq < TOL);
}

// rate coefficient of H2 formation on grains [cm^3 s^-1] at the dust temperature in balance, for the atomic share h. It depends on h only through the
// 4 per cent of the formation energy that stay in the grain and warm it (by 1e-4 of the rate here): the tests below give all of it to the molecule
static double grain_rate(const ChemCell& cell, double temp, double h) {
    ChemCell c = cell; double R, RH2;
    chem_photo_rates(c, 0, 0);
    chem_dust_temperature(c, temp, h, &R, &RH2);
    return R;
}

TEST_CASE("H2 formation on grains: x(H2) = (1 - exp(-2 R n t)) / 2; with photodissociation at the rate D it saturates at R n / (D + 2 R n)") {
    const double temp = row_temperature(1e2);
    double worst = 0;
    {
        ChemCell c = dark_cell(1e2);
        c.dust_to_gas_ratio = 1; c.h2_form_ex = 0.75; c.h2_form_kin = 0.25;
        const double R = grain_rate(c, temp, 1);
        CHECK(R > 1e-18);
        CHECK(grain_rate(c, temp, 1e-3) == R);
        double ab[TRAC_NUM] = {0, 0, 0};
        Isothermal run(c, temp, ab);
        for (double tau : {0.01, 0.1, 1., 3., 10.}) { // 2 R n t
            CHECK(run.to(tau / (2 * R * c.yn), ab) == 0);
            worst = std::max(worst, relative(ab[IH2], 0.5 * (1 - std::exp(-tau))));
            CHECK(ab[IHP] == 0 && ab[ICO] == 0);
        }
        std::printf("RESULT H2 formation: R = %.3e cm^3/s, largest relative error %.1e, final 2 x(H2) = %.6f\n", R, worst, 2 * ab[IH2]);
        CHECK(worst < TOL);
    }
    worst = 0;
    {
        ChemCell c = dark_cell(1e4);
        c.dust_to_gas_ratio = 1; c.h2_form_ex = 0.75; c.h2_form_kin = 0.25; c.G0 = c.G0_LW = c.G0_dust = 1e-2;
        const double R = grain_rate(c, temp, 1), D = tables().T.phtab[0] * c.G0_LW, x_eq = R * c.yn / (D + 2 * R * c.yn);
        CHECK(grain_rate(c, temp, 1e-3) == R);
        CHECK(x_eq > 0.05 && x_eq < 0.45); // neither process is negligible
        double ab[TRAC_NUM] = {0, 0, 0};
        Isothermal run(c, temp, ab);
        for (double tau : {0.01, 0.1, 1., 3., 10., 40.}) { // (D + 2 R n) t
            CHECK(run.to(tau / (D + 2 * R * c.yn), ab) == 0);
            worst = std::max(worst, relative(ab[IH2], x_eq * (1 - std::exp(-tau))));
        }
        std::printf("RESULT H2 formation against photodissociation: largest relative error %.1e, equilibrium x(H2) = %.4f\n", worst, x_eq);
        CHECK(worst < TOL);
    }
}

TEST_CASE("CO (Nelson & Langer 1997): in the dark all carbon ends in CO as 1 - exp(-k0 n x(H2) t); in light the equilibrium solves a quadratic") {
    // d x(CO)/dt = k0 n x(H2) b (C - x) - D x: C+ + H2 -> CHx at k0 = 5e-16 cm^3/s is the slow step; of the CHx the share
    // b = k1 (O - x) / (k1 (O - x) + G / n) reacts with oxygen to CO (k1 = 5e-10 cm^3/s), the rest is destroyed by light (G = 2.94e-10 G0 s^-1).
    const double temp = row_temperature(20), n = 1e3, k0 = 5e-16, k1 = 5e-10, C = 1.4e-4, O = 3.2e-4, h2 = 0.5;
    double worst = 0;
    {
        ChemCell c = dark_cell(n);
        c.abundc = C; c.abundo = O;
        double ab[TRAC_NUM] = {h2, 0, 0};
        Isothermal run(c, temp, ab);
        for (double tau : {0.01, 0.1, 1., 3., 10., 40.}) {
            CHECK(run.to(tau / (k0 * n * h2), ab) == 0);
            worst = std::max(worst, relative(ab[ICO], C * (1 - std::exp(-tau))));
            CHECK(ab[IH2] == h2 && ab[IHP] == 0); // no grains, no light, 20 K: the H2 stays
        }
        CHECK(relative(ab[ICO], C) < TOL);
        std::printf("RESULT CO formation in the dark: largest relative error %.1e\n", worst);
        CHECK(worst < TOL);
    }
    {
        ChemCell c = dark_cell(n);
        c.abundc = C; c.abundo = O; c.G0 = c.G0_dust = 1e-2; c.G0_LW = 0; // no light in the band that dissociates H2
        double ab[TRAC_NUM] = {h2, 0, 0};
        Isothermal run(c, temp, ab);
        const double D = tables().T.phtab[9] * c.G0, G = 2.94e-10 * c.G0, A = k0 * n * h2;
        // A k1 (O - x) (C - x) = D x (k1 (O - x) + G / n)
        const double a = (A + D) * k1, b = -(A * k1 * (O + C) + D * (k1 * O + G / n)), q = A * k1 * O * C, x_eq = 2 * q / (-b + std::sqrt(b * b - 4 * a * q));
        CHECK(run.c.fshield_CO == 1 && run.c.phrates[9] == D); // no column: no shielding
        CHECK(run.to(60 / (A + D), ab) == 0);
        std::printf("RESULT CO in light: equilibrium %.4f of the carbon, relative error %.1e\n", x_eq / C, relative(ab[ICO], x_eq));
        CHECK(x_eq > 0.05 * C && x_eq < 0.5 * C);
        CHECK(relative(ab[ICO], x_eq) < TOL);
        CHECK(ab[IH2] == h2 && ab[IHP] == 0);
    }
}

// ---- chem_solve ----
static const double TOL_SOLVE = 1e-4; // a hundred tolerances of chem_solve, which restarts the integrator in every substep (measured: up to 3e-5)

TEST_CASE("chem_solve, photodissociation: H2 and CO decay exponentially at the rates of the table, behind the extinction A_V as exp(-3.5 A_V) and exp(-2.5 A_V)") {
    const double G0 = 1.7;
    double worst_h2 = 0, worst_co = 0;
    for (double AV : {0., 1.}) {
        ChemCell c = dark_cell(1e-3);
        c.G0 = c.G0_LW = c.G0_dust = G0; c.AV_ext = AV;
        const double D = tables().T.phtab[0] * G0 * std::exp(-3.5 * AV); // Draine & Bertoldi 1996
        double ab[TRAC_NUM] = {0.25, 0, 0}, energy = energy_at(c, ab, 50), t = 0;
        for (double tau : {0.3, 1., 2., 3.}) {
            CHECK(chem_solve(c, tau / D - t, ab, &energy) == CHEM_OK);
            t = tau / D;
            worst_h2 = std::max(worst_h2, relative(ab[IH2], 0.25 * std::exp(-tau)));
            CHECK(ab[IHP] == 0 && ab[ICO] == 0);
        }
        CHECK(energy < energy_at(c, ab, 2e3)); // the heat of the dissociations leaves the gas far too cold to dissociate H2 by collisions
    }
    for (double AV : {0., 1.}) {
        ChemCell c = dark_cell(1e-3);
        c.G0 = c.G0_LW = c.G0_dust = G0; c.AV_ext = AV; c.abundc = 1.4e-4; c.abundo = 3.2e-4;
        const double D = tables().T.phtab[9] * G0 * std::exp(-2.5 * AV); // van Dishoeck & Black 1988
        double ab[TRAC_NUM] = {0, 0, 1e-4}, energy = energy_at(c, ab, 50), t = 0;
        for (double tau : {0.3, 1., 3., 6.}) {
            CHECK(chem_solve(c, tau / D - t, ab, &energy) == CHEM_OK);
            t = tau / D;
            worst_co = std::max(worst_co, relative(ab[ICO], 1e-4 * std::exp(-tau)));
            CHECK(ab[IHP] == 0 && ab[IH2] == 0);
        }
        CHECK(c.fshield_CO == 1);
    }
    std::printf("RESULT photodissociation with chem_solve: largest relative error of H2 %.1e, of CO %.1e\n", worst_h2, worst_co);
    CHECK(worst_h2 < TOL_SOLVE);
    CHECK(worst_co < TOL_SOLVE);
}

TEST_CASE("chem_solve, cosmic rays in thin atomic gas: x(H+) = 1 - exp(-zeta t), and every ionization heats the gas by 20 eV") {
    // at 1e-12 cm^-3 and 1e-10 ionizations per second every process of two particles is slower than the ionization by a factor below 1e-9
    // (recombination: alpha n / zeta), and so is the Compton cooling against the heating. The rate is not that of any real gas: it sets the unit of time
    ChemCell c = dark_cell(1e-12);
    c.cosmic_ray_ion_rate = 1e-10;
    const double zeta = rate_cr1(0, tables().g) * c.cosmic_ray_ion_rate;
    double ab[TRAC_NUM] = {0, 0, 0}, t = 0, worst_x = 0, worst_e = 0;
    const double start = energy_at(c, ab, 100);
    double energy = start;
    for (double tau : {0.01, 0.1, 0.5, 1.}) {
        CHECK(chem_solve(c, tau / zeta - t, ab, &energy) == CHEM_OK);
        t = tau / zeta;
        worst_x = std::max(worst_x, relative(ab[IHP], -std::expm1(-tau)));
        worst_e = std::max(worst_e, relative((energy - start) / (c.yn * ab[IHP]), 20 * CHEM_EV));
        CHECK(ab[IH2] == 0 && ab[ICO] == 0);
    }
    std::printf("RESULT cosmic rays: largest relative error of x(H+) %.1e, of the heat per ionization %.1e\n", worst_x, worst_e);
    CHECK(worst_x < TOL_SOLVE);
    CHECK(worst_e < 2e-3); // the network rounds 20 eV to 3.2e-11 erg, 1.4e-3 less
}

TEST_CASE("chem_solve, Compton scattering off the CMB: T - T_cmb decays as exp(-t / t_C), from above and from below") {
    // ionized hydrogen at 1e-6 cm^-3 and redshift 1000: cooling by two particles is below 1e-10 of the Compton cooling
    // (3/2) k n_tot dT/dt = -(4 sigma_T a_rad k / (m_e c)) T_cmb^4 (T - T_cmb) n_e
    const double sigma_T = 6.6524587e-25, a_rad = 7.565733e-15, k_B = 1.380649e-16, m_e = 9.1093837e-28, light = 2.99792458e10;
    const double coefficient = 4 * sigma_T * a_rad * k_B / (m_e * light); // 1.0178e-37 erg cm^3 s^-1 K^-5; the network has 1.017e-37
    double worst = 0, worst_end = 0;
    for (double T0 : {3e5, 30.}) {
        ChemCell c = dark_cell(1e-6);
        c.redshift = 1000;
        const double T_cmb = 2.726 * (1 + c.redshift), t_C = 1.5 * CHEM_KBOLTZ * (2 + c.abhe) / (coefficient * std::pow(T_cmb, 4));
        double ab[TRAC_NUM] = {0, 1, 0}, energy = energy_at(c, ab, T0), t = 0, temp = T0;
        for (double tau : {0.3, 1., 2., 5., 40.}) {
            CHECK(chem_solve(c, tau * t_C - t, ab, &energy) == CHEM_OK);
            t = tau * t_C;
            temp = energy / energy_at(c, ab, 1);
            if (tau < 40) worst = std::max(worst, std::fabs((temp - T_cmb) / (T0 - T_cmb) - std::exp(-tau)));
            CHECK(relative(ab[IHP], 1) < 1e-6 && ab[IH2] == 0 && ab[ICO] == 0);
        }
        worst_end = std::max(worst_end, relative(temp, T_cmb));
    }
    std::printf("RESULT Compton: largest error of (T - T_cmb) / (T0 - T_cmb) %.1e, final T / T_cmb - 1 %.1e\n", worst, worst_end);
    CHECK(worst < 1e-3);     // the coefficient of the network has four digits and is 8e-4 below the constants: at most 8e-4 / e = 3e-4 in this ratio
    CHECK(worst_end < TOL_SOLVE); // the gas ends at the temperature of the CMB
}

TEST_CASE("chem_solve, a dark molecular cloud with dust and no heating: gas and dust end at the temperature of the CMB, from above and from below") {
    // H2 and CO do not change (no light, no cosmic rays, no atomic H). The network subtracts from every line the same line at T_cmb and lets the
    // grains absorb the CMB, so that the only equilibrium is T = T_dust = T_cmb = 2.726 (1 + z) K, whatever the line cooling is
    double worst = 0, worst_dust = 0; long substeps = 0;
    for (double redshift : {10., 30.}) {
        const double T_cmb = 2.726 * (1 + redshift);
        for (double T0 : {0.4 * T_cmb, 5 * T_cmb}) {
            ChemCell c = dark_cell(1e4);
            c.redshift = redshift; c.dust_to_gas_ratio = 1; c.abundc = 1.4e-4; c.abundo = 3.2e-4; c.dl = 3.0857e18;
            double ab[TRAC_NUM] = {0.5, 0, 1.4e-4}, energy = energy_at(c, ab, T0);
            CHECK(chem_solve(c, 1e15, ab, &energy) == CHEM_OK);
            worst = std::max(worst, relative(energy / energy_at(c, ab, 1), T_cmb));
            worst_dust = std::max(worst_dust, relative(c.tdust, T_cmb));
            substeps += c.st.substeps;
            CHECK(ab[IH2] == 0.5 && ab[IHP] == 0 && ab[ICO] == 1.4e-4);
        }
    }
    std::printf("RESULT cloud in the CMB: gas off by %.1e, dust by %.1e relative; %ld substeps\n", worst, worst_dust, substeps);
    CHECK(worst < TOL_SOLVE);
    CHECK(worst_dust < TOL_SOLVE);
}

// ---- tables ----
TEST_CASE("rate tables: every coefficient is its rate function at the table temperatures and linear between them") {
    const ChemTables& T = tables().T;
    const ChemGlobals& g = tables().g;
    double worst_row = 0, worst_between = 0; int columns = 0;
    for (const RateEntry& r : rates) {
        const bool ch = !std::strcmp(r.table, "ch");
        if (!ch && std::strcmp(r.table, "cl")) continue;
        columns++;
        auto lookup = [&](double temp) {const ChemTIdx ti = chem_temp_index(temp, T); return ch ? chem_CH(T, r.number, ti) : chem_CL(T, r.number, ti);};
        double below = r.rate(T.temptab[0], g);
        for (int i = 0; i < CHEM_NMD - 1; i++) {
            const double t0 = T.temptab[i], t1 = T.temptab[i + 1], here = below, above = r.rate(t1, g), size = std::max(std::fabs(here), std::fabs(above)) + 1e-300;
            const double before = (i > 0) ? std::fabs(r.rate(T.temptab[i - 1], g)) : 0; // the row may be reached from the one before it
            worst_row = std::max(worst_row, std::fabs(lookup(t0) - here) / std::max(size, before));
            const double mid = std::sqrt(t0 * t1);
            worst_between = std::max(worst_between, std::fabs(lookup(mid) - (here + (mid - t0) * (above - here) / (t1 - t0))) / size);
            below = above;
        }
    }
    std::printf("RESULT rate tables: %d coefficients, largest relative difference at the rows %.1e, between them %.1e\n", columns, worst_row, worst_between);
    CHECK(columns > 100);
    CHECK(worst_row < 1e-12);
    CHECK(worst_between < 1e-12);

    // linear interpolation between rows 0.18 per cent apart: relative error (d ln T)^2 / 8 times T^2 f'' / f, which is p (p - 1) for a power law T^p,
    // below 9 for the recombination (ch13, p from -0.6 to -2.4) and the H2 formation (ch7, p = 1/2), and (158000 K / T)^2 for the ionization (ch11)
    double worst_smooth = 0, worst_ion = 0;
    for (int i = 0; i < CHEM_NMD - 1; i++) {
        const double mid = std::sqrt(T.temptab[i] * T.temptab[i + 1]); const ChemTIdx ti = chem_temp_index(mid, T);
        worst_smooth = std::max({worst_smooth, relative(chem_CH(T, 13, ti), rate_ch13(mid, g)), relative(chem_CH(T, 7, ti), rate_ch7(mid, g))});
        if (mid > 1e4) worst_ion = std::max(worst_ion, relative(chem_CH(T, 11, ti), rate_ch11(mid, g)));
    }
    std::printf("RESULT rate tables: interpolation error of recombination and H2 formation %.1e, of the ionization above 1e4 K %.1e\n", worst_smooth, worst_ion);
    const double step = std::log(10.) * T.dtlog;
    CHECK(worst_smooth < step * step / 8 * 9);
    CHECK(worst_ion < step * step / 8 * 16 * 16 * 1.1);

    // outside the table the ends are used; a temperature that is not positive is flagged
    CHECK(chem_temp_index(0.5, T).itemp == 1 && chem_temp_index(0.5, T).dtemp == 0 && !chem_temp_index(0.5, T).flag_bad);
    CHECK(chem_temp_index(1e9, T).itemp == CHEM_NMD && chem_temp_index(1e9, T).dtemp == 0);
    CHECK(chem_temp_index(0., T).flag_bad && chem_temp_index(-1., T).flag_bad && chem_temp_index(NAN, T).flag_bad);
}

TEST_CASE("species above what the gas holds are scaled down to it, the others are left alone") {
    ChemCell c = dark_cell(1);
    c.abundc = 1e-4; c.abundo = 3e-4;
    double ab[TRAC_NUM] = {0.3, 0.2, 5e-5}, same[TRAC_NUM] = {0.3, 0.2, 5e-5};
    sgchem_clamp_pools(ab, c);
    CHECK(ab[IH2] == same[IH2] && ab[IHP] == same[IHP] && ab[ICO] == same[ICO]);
    double over[TRAC_NUM] = {0.45, 0.3, 2e-4}; // 1.2 hydrogen nuclei per nucleus, twice the carbon
    sgchem_clamp_pools(over, c);
    CHECK_CLOSE(2 * over[IH2] + over[IHP], 1., 1e-15);
    CHECK_CLOSE(over[IH2] / over[IHP], 1.5, 1e-15); // both by the same factor
    CHECK(over[ICO] == 1e-4);
    c.abundo = 2e-5; // less oxygen than carbon: the oxygen limits CO
    sgchem_clamp_pools(over, c);
    CHECK(over[ICO] == 2e-5);
    CHECK_CLOSE(sgchem_electrons(over, c), over[IHP] + 8e-5, 1e-18); // the carbon outside CO is C+
}

TEST_MAIN()
