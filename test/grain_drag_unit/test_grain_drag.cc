/* Standalone unit test of the grain drag law in src/solids/grain_helper_functions.h: grain_stopping_rate (the Epstein
   stopping rate and, with GRAIN_EPSTEIN_STOKES, its Stokes limit) and grain_epstein_supersonic_decay_ratio (the
   closed-form decay of the drift over a timestep). No GIZMO build. test_grain_drag_unit.py builds it without and with
   -DGRAIN_EPSTEIN_STOKES=<cross-section factor>.

   The drag law. A grain of radius a and material density rho_d drifts at speed w through gas of density rho, sound
   speed cs and adiabatic index gamma. With the mean thermal speed v_th = sqrt(8 k T / (pi m)) = sqrt(8 / (pi gamma)) cs:
     Epstein (a below the mean free path), subsonic: F = (4 pi / 3) a^2 rho v_th w, so with the grain mass
         (4 pi / 3) a^3 rho_d the stopping rate is  k = 1/t_s = sqrt(8 / (pi gamma)) rho cs / (a rho_d);
     any Mach number (Kwok 1975; Draine & Salpeter 1979): dw/dt = -k w sqrt(1 + x^2), x = sqrt(9 pi gamma / 128) w / cs,
         whose hypersonic limit k x w = (3/4) rho w^2 / (a rho_d) is the geometric force pi a^2 rho w^2;
     Stokes (a > (9/4) lambda, lambda = mu m_p / (rho sigma) the mean free path): F = 6 pi a eta w with the viscosity
         eta = rho v_th lambda / 2, i.e. the Epstein rate times (9/4) lambda / a:  k = (9/4) v_th mu m_p / (a^2 rho_d sigma),
         independent of the gas density. GIZMO takes sigma = GRAIN_EPSTEIN_STOKES * 2e-15 (1 + 70 K / T) cm^2.
   grain_stopping_rate returns k (without the factor sqrt(1 + x^2)); that factor is integrated exactly over the step by
   grain_epstein_supersonic_decay_ratio(x0, k, dt) = x(dt) / x0. In x, dx/dt = -k x sqrt(1 + x^2); since
   d asinh(1/x) / dx = -1 / (x sqrt(1 + x^2)), asinh(1/x) grows as k t and, with y = k dt and S0 = sqrt(1 + x0^2),
       x(dt) / x0 = 1 / (x0 sinh(asinh(1/x0) + y)) = 1 / (cosh y + S0 sinh y).                                    (SOL)
   The last form has only positive terms and is the reference here; the header evaluates another form of it,
   -2 C / (C^2 - 1) / x0 with C = -(1 + S0) e^y / x0.

   Cases:
     A  the closed form equals (SOL) for x0 in [1e-8, 1e6], y in [1e-8, 99]
     B  the closed form equals a Runge-Kutta integration of dx/dt = -k x sqrt(1 + x^2)
     C  limits of the update: x0 -> 0 is exp(-y); x0 -> infinity is the quadratic law 1 / (1 + x0 y); dt -> 0 is
        1 - y S0 + y^2 (1 + 2 x0^2) / 2; dt -> infinity is 0; never below 0 or above 1 (no overshoot past the gas velocity),
        between exp(-y S0) and exp(-y), decreasing in dt; two steps equal one (semigroup); no drag or no time, no change
     D  the stopping rate is sqrt(8 / (pi gamma)) rho cs / (a rho_d): value, scalings with every argument, independence
        of the unit system, of the drift speed and of the temperature; zero for a non-positive argument and for
        PIC species (subtype > 2)
     E  rate and decay together, in cgs: a slow grain relaxes as exp(-t / t_s); a hypersonic grain obeys
        1/w - 1/w0 = (3/4) rho t / (a rho_d)
     S  (with GRAIN_EPSTEIN_STOKES) the Epstein value for a <= (9/4) lambda and for subtype 2; the Stokes value above,
        independent of the gas density and proportional to a^-2, mu and 1/sigma; continuous at the crossover; never
        above the Epstein value

   Tolerances.
   - A: rounding only. (SOL) as evaluated here errs by at most 4 DBL_EPSILON (positive terms). In the header's form, C
     carries about 3.5 DBL_EPSILON (root, sums, quotient, exp, product) and d ln(x) / d ln(C) = -coth(s), s = asinh(1/x0) + y,
     because C^2 - 1 cancels where s is small (a fast grain over a short step); with the remaining operations the
     first-order bound is (9 + 4 coth s) DBL_EPSILON. The tolerance is that plus the reference, rounded up:
         TOL_A(x0, y) = (16 + 8 coth(asinh(1/x0) + y)) DBL_EPSILON, relative.
   - B: classical fourth-order Runge-Kutta with N, 2N and 4N steps. The error of the 4N result is 1/15 of its difference
     from the 2N result, provided the differences fall by 16 per halving, which is asserted (within [12, 20]). The
     tolerance is the full 2N-4N difference (15 times the estimated error) plus TOL_A plus the rounding of the 4N sums.
   - C, E: the analytic size of the neglected terms, derived at each check, plus TOL_A.
   - D, S: the rate is a product of its arguments: 16 DBL_EPSILON for the scalings, and for the absolute value the
     rounding of the constant printed in the header, 1.59577 for sqrt(8/pi) = 1.5957691...: half a unit of its last
     digit, 0.5e-5 / 1.59577.
   The bounds assume one rounding per operation: build with -ffp-contract=off.
   Pass/fail is the exit code; every row prints its largest error in units of its tolerance. */
#include <cfloat>
#include <cmath>
#include <cstdio>

/* ---- includer contract. grain_helper_functions.h includes declarations/allvars.h (all of GIZMO's globals) and
   sidm/sidm_helper_functions.h; the two functions tested here need from them only the unit system (All.*), DMAX/DMIN,
   the macros of declarations/constants.h, and (for Stokes) the molecular weight estimate of core/proto.h. So their
   include guards are set here, constants.h is included as it is, and the rest is supplied: ---- */
struct TestUnitSystem {double UnitMass_in_g, UnitVelocity_in_cm_per_s, UnitLength_in_cm, HubbleParam;};
static TestUnitSystem All = {1.989e33, 1.0e5, 3.085678e18, 1.0}; /* solar mass, km/s, pc */
#define DMAX(a,b) ((a) > (b) ? (a) : (b))
#define DMIN(a,b) ((a) < (b) ? (a) : (b))
#include "../../src/declarations/constants.h"
#define ALLVARS_H
#define SIDM_HELPER_FUNCTIONS_H
#define GIZMO_GPU_FUNCTION
#ifdef GRAIN_EPSTEIN_STOKES
static double g_mu_gas = 2.3; /* stands in for core/proto.h: the mean molecular weight of the gas around the grain, set by the test */
static inline double molecular_weight_estimator_for_gas_around_grain(double, double) {return g_mu_gas;}
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable" /* the header computes x0 for a term that is compiled out here */
#include "../../src/solids/grain_helper_functions.h"
#pragma GCC diagnostic pop

static const double EPS = DBL_EPSILON;
static const double PI = 3.14159265358979323846;
static int g_fail = 0;

struct Row {
    const char *name; double worst = 0, worst_err = 0, worst_tol = 0; long n = 0; bool bad = false;
    explicit Row(const char *s) : name(s) {}
    void add(double err, double tol) {n++; if(!(err <= tol)) {bad = true;} double r = (tol > 0) ? err / tol : ((err > 0) ? HUGE_VAL : 0); if(!(r <= worst) || n == 1) {worst = r; worst_err = err; worst_tol = tol;}}
    void require(bool ok) {n++; if(!ok) {bad = true; worst = HUGE_VAL;}}
    void report() {printf("%-6s %-62s n=%-7ld max err/tol = %9.3e  (err %9.3e, tol %9.3e)\n", bad ? "FAILED" : "ok", name, n, worst, worst_err, worst_tol); if(bad) {g_fail++;}}
};

static double sol(double x0, double y) {return 1. / (cosh(y) + sqrt(1. + x0 * x0) * sinh(y));} /* (SOL) */
static double tol_A(double x0, double y) {double s = asinh(1. / x0) + y; return (16. + 8. / tanh(s)) * EPS;}
static double ratio(double x0, double y) {return grain_epstein_supersonic_decay_ratio(x0, 1., y);}
static double relerr(double a, double b) {return fabs(a - b) / fabs(b);}

/* x(y) / x0 by N classical Runge-Kutta steps of dx/dy = -x sqrt(1 + x^2) */
static double f_drag(double x) {return -x * sqrt(1. + x * x);}
static double rk4(double x0, double y, long N)
{
    double x = x0, h = y / N;
    for(long n = 0; n < N; n++) {
        double k1 = f_drag(x), k2 = f_drag(x + 0.5 * h * k1), k3 = f_drag(x + 0.5 * h * k2), k4 = f_drag(x + h * k3);
        x += (h / 6.) * (k1 + 2. * k2 + 2. * k3 + k4);
    }
    return x / x0;
}


static void case_A()
{
    Row r1("A  decay ratio = 1 / (cosh y + sqrt(1 + x0^2) sinh y)"), r2("A  ... and depends on rate and dt only through y = rate * dt");
    for(int i = 0; i <= 280; i++) for(int j = 0; j <= 200; j++) {
        double x0 = pow(10., -8. + 14. * i / 280.), y = pow(10., -8. + (log10(99.) + 8.) * j / 200.);
        r1.add(relerr(ratio(x0, y), sol(x0, y)), tol_A(x0, y));
        double rate = pow(10., -6. + 12. * ((i * 7 + j * 3) % 101) / 100.), dt = y / rate;
        r2.add(relerr(grain_epstein_supersonic_decay_ratio(x0, rate, dt), sol(x0, rate * dt)), tol_A(x0, y));
    }
    r1.report(); r2.report();
}


static void case_B()
{
    Row r1("B  decay ratio = Runge-Kutta solution of the drag law"), r2("B  Runge-Kutta differences fall by 16 per halving");
    const double x0s[] = {0.01, 0.3, 1., 3., 30.}, ys[] = {0.1, 1., 5.};
    for(double x0 : x0s) for(double y : ys) {
        /* steps: 50 per e-folding time of the fastest rate on the path, d(f)/dx = (1 + 2 x0^2) / sqrt(1 + x0^2) */
        long N = (long)ceil(50. * y * (1. + 2. * x0 * x0) / sqrt(1. + x0 * x0));
        double r_1 = rk4(x0, y, N), r_2 = rk4(x0, y, 2 * N), r_4 = rk4(x0, y, 4 * N), d12 = fabs(r_1 - r_2), d24 = fabs(r_2 - r_4);
        double round = 4. * N * 8. * EPS * r_4; /* 4N steps, about 16 rounded operations each */
        r1.add(fabs(ratio(x0, y) - r_4), d24 + round + tol_A(x0, y) * r_4);
        if(d24 > 100. * round) {r2.require(d12 / d24 > 12. && d12 / d24 < 20.);}
        printf("       x0 = %5g, y = %3g: N = %6ld, RK4 differences %.2e, %.2e (ratio %5.2f), closed form - RK4 = %9.2e\n", x0, y, N, d12, d24, d12 / d24, ratio(x0, y) - r_4);
    }
    r1.report(); r2.report();
}


static void case_C()
{
    Row r1("C  x0 -> 0: exp(-y)"), r2("C  x0 -> infinity: 1 / (1 + x0 y), the quadratic drag law"), r3("C  dt -> 0: 1 - y S0 + y^2 (1 + 2 x0^2) / 2"),
        r4("C  dt -> infinity: 0; in [0, 1]; between exp(-y S0) and exp(-y)"), r5("C  decreasing in dt"), r6("C  two steps = one step (semigroup)"), r7("C  no drag or no time: ratio 1");
    for(int j = 0; j <= 200; j++) {
        double y = pow(10., -8. + (log10(99.) + 8.) * j / 200.);
        r1.add(relerr(grain_epstein_supersonic_decay_ratio(0., 1., y), exp(-y)), 4. * EPS);
        /* 1 / (cosh y + S0 sinh y) against 1 / (cosh y + sinh y): relative difference (S0 - 1) sinh y / e^y <= x0^2 / 4 */
        const double x0s[] = {1e-8, 1e-6, 1e-4};
        for(double x0 : x0s) {r1.add(relerr(ratio(x0, y), exp(-y)), 0.25 * x0 * x0 + tol_A(x0, y));}
    }
    for(int i = 0; i <= 60; i++) for(int j = 0; j <= 70; j++) {
        /* cosh y + S0 sinh y - (1 + x0 y) = (cosh y - 1) + x0 (sinh y - y) + (S0 - x0) sinh y, each term positive and, for
           y <= 0.1, at most 0.51 y^2, 0.17 x0 y^3 and 0.51 y / x0 */
        double x0 = pow(10., 2. + 4. * i / 60.), y = pow(10., -8. + 7. * j / 70.);
        r2.add(relerr(ratio(x0, y), 1. / (1. + x0 * y)), (0.51 * y * y + 0.17 * x0 * y * y * y + 0.51 * y / x0) / (1. + x0 * y) + tol_A(x0, y));
    }
    for(int i = 0; i <= 60; i++) for(int j = 0; j <= 40; j++) {
        /* x' = -x S, x'' = x (1 + 2 x^2), x''' = -(1 + 6 x^2) x S, and x only falls: the remainder of the second-order
           expansion is at most y^3 (1 + 6 x0^2) S0 / 6 */
        double x0 = pow(10., -3. + 5. * i / 60.), S0 = sqrt(1. + x0 * x0), y = pow(10., -6. + 4. * j / 40.) / (S0 * S0);
        r3.add(fabs(ratio(x0, y) - (1. - y * S0 + 0.5 * y * y * (1. + 2. * x0 * x0))), y * y * y * (1. + 6. * x0 * x0) * S0 / 6. + tol_A(x0, y));
    }
    for(int i = 0; i <= 140; i++) {
        double x0 = pow(10., -8. + 14. * i / 140.), S0 = sqrt(1. + x0 * x0), prev = 1., prev_tol = 0;
        for(int j = 0; j <= 260; j++) {
            double y = pow(10., -8. + 13. * j / 260.), q = ratio(x0, y), t = tol_A(x0, y);
            r4.require(q >= 0. && q <= 1.);
            /* the rate k sqrt(1 + x^2) lies between k and k S0 on the way down; beyond y = 100 the header returns 0 for a
               value below exp(-100) */
            r4.require(q <= exp(-y) * (1. + t));
            if(y < 100.) {r4.require(q >= exp(-y * S0) * (1. - t - 4. * EPS * (1. + y * S0)));} else {r4.require(q == 0.);}
            r5.require(q <= prev * (1. + t + prev_tol));
            prev = q; prev_tol = t;
        }
        for(int j = 0; j <= 30; j++) for(int k = 0; k <= 30; k++) {
            /* the intermediate drift x1 carries TOL_A, and |d ln(ratio) / d ln(x)| = x^2 sinh y / (S (cosh y + S sinh y)) < 1;
               rounding y1 + y2 costs DBL_EPSILON y |d ln(ratio) / dy| <= DBL_EPSILON y S0 */
            double y1 = pow(10., -6. + 7. * j / 30.), y2 = pow(10., -6. + 7. * k / 30.);
            if(y1 + y2 >= 99.) {continue;}
            double q1 = ratio(x0, y1), x1 = x0 * q1, q2 = ratio(x1, y2), q12 = ratio(x0, y1 + y2);
            r6.add(relerr(q1 * q2, q12), 2. * tol_A(x0, y1) + tol_A(x1, y2) + tol_A(x0, y1 + y2) + 2. * EPS * (1. + (y1 + y2) * S0));
        }
        r7.require(grain_epstein_supersonic_decay_ratio(x0, 0., 1.) == 1. && grain_epstein_supersonic_decay_ratio(x0, 1., 0.) == 1. && grain_epstein_supersonic_decay_ratio(x0, -1., 1.) == 1.
                   && grain_epstein_supersonic_decay_ratio(x0, 1., -1.) == 1.);
    }
    r1.report(); r2.report(); r3.report(); r4.report(); r5.report(); r6.report(); r7.report();
}


/* the gas and the grain of one call; rho and cs in code units, a and rho_d in cgs as in solids/grain_drag.cc */
struct Gas {double rho = 3.7, cs = 0.21, w = 0.05, T = 30., fion = 0., a_cgs = 1e-5, rhod_cgs = 2.4, gamma = 5. / 3.; int subtype = 0;
    double rate() const {return grain_stopping_rate(rho, cs, w, T, fion, a_cgs, rhod_cgs, subtype, gamma);}
    /* sqrt(8 / (pi gamma)) rho cs / (a rho_d) in code units */
    double epstein() const {return sqrt(8. / (PI * gamma)) * rho * cs / ((a_cgs / UNIT_LENGTH_IN_CGS) * (rhod_cgs / UNIT_DENSITY_IN_CGS));}
};
static const double TOL_CONST = 0.5e-5 / 1.59577; /* the header's six-digit sqrt(8/pi) */

static void case_D()
{
    Row r1("D  Epstein rate = sqrt(8 / (pi gamma)) rho cs / (a rho_d)"), r2("D  scalings with rho, cs, a, rho_d, gamma"), r3("D  independent of drift speed, temperature, ion fraction"),
        r4("D  independent of the unit system"), r5("D  zero for non-positive arguments and for PIC species");
    const TestUnitSystem units0 = All;
    for(int i = 0; i < 2000; i++) {
        Gas g; g.subtype = 2 * (i % 2); /* 0 and 2: Epstein for small grains in every build */
        g.rho = pow(10., -3. + 6. * ((i * 13) % 97) / 96.); g.cs = pow(10., -2. + 3. * ((i * 29) % 89) / 88.);
        g.a_cgs = pow(10., -7. + 2. * ((i * 31) % 83) / 82.); g.rhod_cgs = 0.5 + 3. * ((i * 37) % 79) / 78.; g.gamma = 1. + ((i * 41) % 73 + 1) / 73.;
        double k = g.rate();
        r1.add(relerr(k, g.epstein()), TOL_CONST + 16. * EPS);
        Gas h = g; h.rho *= 3.; r2.add(relerr(h.rate(), 3. * k), 16. * EPS);
        h = g; h.cs *= 3.; r2.add(relerr(h.rate(), 3. * k), 16. * EPS);
        h = g; h.a_cgs *= 0.5; r2.add(relerr(h.rate(), 2. * k), 16. * EPS);
        h = g; h.rhod_cgs *= 4.; r2.add(relerr(h.rate(), 0.25 * k), 16. * EPS);
        h = g; h.gamma *= 4.; r2.add(relerr(h.rate(), 0.5 * k), 16. * EPS);
        h = g; h.w *= 1e4; h.T *= 7.; r3.add(relerr(h.rate(), k), 0.);
        if(g.subtype == 2) {h = g; h.fion = 0.9; r3.add(relerr(h.rate(), k), 0.);}
        /* the same gas and grain in cgs code units: the stopping time in seconds must agree */
        double rho_cgs = g.rho * UNIT_DENSITY_IN_CGS, cs_cgs = g.cs * UNIT_VEL_IN_CGS, k_cgs = k / UNIT_TIME_IN_CGS;
        All = TestUnitSystem{1., 1., 1., 1.};
        h = g; h.rho = rho_cgs; h.cs = cs_cgs; r4.add(relerr(h.rate(), k_cgs), 32. * EPS);
        All = TestUnitSystem{5.97e27, 3.0e6, 6.4e8, 0.7};
        h = g; h.rho = rho_cgs / UNIT_DENSITY_IN_CGS; h.cs = cs_cgs / UNIT_VEL_IN_CGS; r4.add(relerr(h.rate() / UNIT_TIME_IN_CGS, k_cgs), 32. * EPS);
        All = units0;
        h = g; h.rho = 0.; r5.require(h.rate() == 0.); h = g; h.cs = 0.; r5.require(h.rate() == 0.); h = g; h.a_cgs = 0.; r5.require(h.rate() == 0.);
        h = g; h.rhod_cgs = -1.; r5.require(h.rate() == 0.); h = g; h.subtype = 3; r5.require(h.rate() == 0.);
    }
    r1.report(); r2.report(); r3.report(); r4.report(); r5.report();
}


/* E: the two functions together as the caller uses them, in cgs code units */
static void case_E()
{
    Row r1("E  slow grain: w(t) = w0 exp(-t / t_s), t_s = sqrt(pi gamma / 8) a rho_d / (rho cs)"), r2("E  hypersonic grain: 1/w - 1/w0 = (3/4) rho t / (a rho_d)");
    const TestUnitSystem units0 = All; All = TestUnitSystem{1., 1., 1., 1.};
    for(int i = 0; i < 2000; i++) {
        Gas g; g.rho = pow(10., -20. + 8. * ((i * 13) % 97) / 96.); g.cs = pow(10., 4. + 2. * ((i * 29) % 89) / 88.); g.a_cgs = pow(10., -7. + 2. * ((i * 31) % 83) / 82.);
        g.gamma = 1. + ((i * 41) % 73 + 1) / 73.; g.subtype = 2;
        double ax = sqrt(9. * PI * g.gamma / 128.), ts = sqrt(PI * g.gamma / 8.) * g.a_cgs * g.rhod_cgs / (g.rho * g.cs);
        /* slow: x0 <= 1e-4; (SOL) differs from exp(-y) by at most x0^2 / 4 */
        g.w = g.cs * pow(10., -8. + 4. * ((i * 43) % 71) / 70.) / ax; double x0 = ax * g.w / g.cs, t = ts * pow(10., -3. + 4. * ((i * 47) % 67) / 66.);
        double w1 = g.w * grain_epstein_supersonic_decay_ratio(x0, g.rate(), t);
        r1.add(relerr(w1, g.w * exp(-t / ts)), 0.25 * x0 * x0 + (1. + t / ts) * TOL_CONST + tol_A(x0, t / ts));
        /* hypersonic: x0 >= 100 and y = k t <= 0.1 (see case C); the constant enters through y, d ln(ratio) / d ln(y) > -1 */
        g.w = g.cs * pow(10., 2. + 4. * ((i * 43) % 71) / 70.) / ax; x0 = ax * g.w / g.cs; double y = pow(10., -8. + 7. * ((i * 47) % 67) / 66.); t = y * ts;
        w1 = g.w * grain_epstein_supersonic_decay_ratio(x0, g.rate(), t);
        double sweep = 0.75 * g.rho * t / (g.a_cgs * g.rhod_cgs) * g.w; /* = x0 y */
        r2.add(relerr(g.w / w1, 1. + sweep), (0.51 * y * y + 0.17 * x0 * y * y * y + 0.51 * y / x0 + sweep * TOL_CONST) / (1. + sweep) + tol_A(x0, y) + 16. * EPS);
    }
    All = units0;
    r1.report(); r2.report();
}


#ifdef GRAIN_EPSTEIN_STOKES
static void case_S()
{
    Row r1("S  Epstein for a <= (9/4) lambda, and for subtype 2"), r2("S  Stokes rate = (9/4) v_th mu m_p / (a^2 rho_d sigma) above"), r3("S  Stokes: independent of rho; scales as a^-2, mu, 1/sigma"),
        r4("S  continuous at a = (9/4) lambda; never above Epstein");
    const double mus[] = {2.3, 1.28, 0.59};
    for(int i = 0; i < 3000; i++) {
        Gas g; g.subtype = i % 2; g_mu_gas = mus[i % 3];
        g.rho = pow(10., -3. + 6. * ((i * 13) % 97) / 96.); g.cs = pow(10., -2. + 3. * ((i * 29) % 89) / 88.); g.T = pow(10., 1. + 3. * ((i * 17) % 61) / 60.);
        g.rhod_cgs = 0.5 + 3. * ((i * 37) % 79) / 78.; g.gamma = 1. + ((i * 41) % 73 + 1) / 73.;
        double sigma = GRAIN_EPSTEIN_STOKES * 2.0e-15 * (1. + 70. / g.T), lambda = g_mu_gas * PROTONMASS_CGS / (g.rho * UNIT_DENSITY_IN_CGS * sigma), a_c = 2.25 * lambda; /* cgs */
        double v_th = sqrt(8. / (PI * g.gamma)) * g.cs * UNIT_VEL_IN_CGS;
        /* Epstein side */
        g.a_cgs = a_c * pow(10., -4. + 3.99 * ((i * 31) % 83) / 82.);
        r1.add(relerr(g.rate(), g.epstein()), TOL_CONST + 16. * EPS);
        Gas h = g; h.subtype = 2; h.a_cgs = a_c * 1e3; r1.add(relerr(h.rate(), h.epstein()), TOL_CONST + 16. * EPS);
        /* Stokes side */
        g.a_cgs = a_c * pow(10., 0.01 + 4. * ((i * 31) % 83) / 82.);
        double k = g.rate(), stokes_cgs = 2.25 * v_th * g_mu_gas * PROTONMASS_CGS / (g.a_cgs * g.a_cgs * g.rhod_cgs * sigma);
        r2.add(relerr(k / UNIT_TIME_IN_CGS, stokes_cgs), TOL_CONST + 32. * EPS);
        r4.require(k <= g.epstein() * (1. + TOL_CONST));
        h = g; h.rho *= 3.; r3.add(relerr(h.rate(), k), 32. * EPS);          /* still Stokes: lambda only shrinks */
        h = g; h.a_cgs *= 2.; r3.add(relerr(h.rate(), 0.25 * k), 32. * EPS);
        /* sigma at 70 K and 35 K is 2 and 3 times 2e-15 cm^2; a must stay above (9/4) lambda at the smaller of the two */
        if(g.a_cgs > a_c * (1. + 70. / g.T)) {h = g; h.T = 70.; double k70 = h.rate(); h.T = 35.; r3.add(relerr(h.rate(), k70 * 2. / 3.), 32. * EPS);}
        if(g.a_cgs > 4. * a_c) {double mu0 = g_mu_gas; g_mu_gas = 2. * mu0; r3.add(relerr(g.rate(), 2. * k), 32. * EPS); g_mu_gas = mu0;}
        /* crossover: Epstein falls as 1/a, Stokes as 1/a^2, so across a_c (1 -+ delta) the rate changes by at most 3 delta (1 + delta) */
        const double delta = 1e-6; Gas lo = g, hi = g; lo.a_cgs = a_c * (1. - delta); hi.a_cgs = a_c * (1. + delta);
        r4.add(relerr(hi.rate(), lo.rate()), 3. * delta * (1. + delta) + 32. * EPS);
        r4.add(relerr(lo.rate(), lo.epstein()), TOL_CONST + 16. * EPS);
    }
    r1.report(); r2.report(); r3.report(); r4.report();
}
#endif


int main()
{
    case_A(); case_B(); case_C(); case_D(); case_E();
#ifdef GRAIN_EPSTEIN_STOKES
    case_S();
#endif
    if(g_fail) {printf("%d row(s) FAILED\n", g_fail); return 1;}
    printf("all rows passed\n");
    return 0;
}
