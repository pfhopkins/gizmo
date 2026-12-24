// Integrator of the SGChem chemistry (src/cooling/sgchem/chem_bdf.h) on stiff systems with exact solutions: rates that differ by up to
// 1e10, as in interstellar gas. An explicit method would need at least rate x time / 2 steps.
#include "test_harness.h"
#include "../../src/cooling/sgchem/chem_bdf.h"
#include <algorithm>

struct Outcome {double error; long steps; int flag;};

// integrates to each output time in turn; error: largest |y - exact| / (rtol |exact| + atol) over the outputs
template <int N, class F, class E>
static Outcome integrate(F rhs, E exact, const double* atol, double rtol, std::initializer_list<double> times) {
    double y[N], want[N], t = 0;
    Outcome o = {0, 0, 0};
    exact(0., y);
    ChemBdf<N> bdf = {};
    bdf.create();
    bdf.reinit(0., y, rtol, atol, 100000);
    for (double out : times) {
        o.flag = bdf.solve(rhs, out, y, &t);
        if (o.flag < 0) return o;
        exact(out, want);
        for (int i = 0; i < N; i++) o.error = std::max(o.error, std::fabs(y[i] - want[i]) / (rtol * std::fabs(want[i]) + atol[i]));
    }
    o.steps = bdf.nst;
    return o;
}

TEST_CASE("decay chain A -> B -> C with rates 1e8 and 1e-2: Bateman solution") {
    const double k1 = 1e8, k2 = 1e-2, atol[3] = {1e-14, 1e-14, 1e-14};
    auto rhs = [=](double, const double* y, double* d) {d[0] = -k1 * y[0]; d[1] = k1 * y[0] - k2 * y[1]; d[2] = k2 * y[1]; return 0;};
    auto exact = [=](double t, double* y) {
        y[0] = std::exp(-k1 * t); y[1] = k1 / (k1 - k2) * (std::exp(-k2 * t) - std::exp(-k1 * t)); y[2] = 1 - y[0] - y[1];
        if (t * k1 < 1e-3) y[2] = 0;
    };
    for (double rtol : {1e-4, 1e-6, 1e-8}) {
        const Outcome o = integrate<3>(rhs, exact, atol, rtol, {1e-7, 1., 100., 300.});
        std::printf("RESULT decay chain, rtol %g: error %.1f tolerances, %ld steps\n", rtol, o.error, o.steps);
        CHECK(o.flag >= 0);
        CHECK(o.error < 300);
        CHECK(o.steps < 5000); // explicit: 1.5e10
    }
}

TEST_CASE("ionization and recombination dx/dt = k (1 - x) - a x^2: exact approach to equilibrium") {
    const double k = 1e-3, a = 1e7, atol[1] = {1e-14}; // from x = 1 to the equilibrium x = 1e-5; the fastest rate is 2e7
    const double s = std::sqrt(k * k + 4 * k * a), hi = (-k + s) / (2 * a), lo = (-k - s) / (2 * a);
    auto rhs = [=](double, const double* y, double* d) {d[0] = k * (1 - y[0]) - a * y[0] * y[0]; return 0;};
    auto exact = [=](double t, double* y) {const double c = (1 - hi) / (1 - lo) * std::exp(-s * t); y[0] = (hi - lo * c) / (1 - c);};
    for (double rtol : {1e-4, 1e-6, 1e-8}) {
        const Outcome o = integrate<1>(rhs, exact, atol, rtol, {1e-6, 1e-3, 1e-1, 1e4});
        std::printf("RESULT recombination, rtol %g: error %.1f tolerances, %ld steps\n", rtol, o.error, o.steps);
        CHECK(o.flag >= 0);
        CHECK(o.error < 300);
        CHECK(o.steps < 5000); // explicit: 1e6
    }
}

TEST_CASE("stiff relaxation to a moving solution, dy/dt = -1e6 (y - cos t) - sin t") {
    const double atol[1] = {1e-12};
    auto rhs = [](double t, const double* y, double* d) {d[0] = -1e6 * (y[0] - std::cos(t)) - std::sin(t); return 0;};
    auto exact = [](double t, double* y) {y[0] = std::cos(t);};
    for (double rtol : {1e-4, 1e-6, 1e-8}) {
        const Outcome o = integrate<1>(rhs, exact, atol, rtol, {1., 5., 10.});
        std::printf("RESULT moving solution, rtol %g: error %.1f tolerances, %ld steps\n", rtol, o.error, o.steps);
        CHECK(o.flag >= 0);
        CHECK(o.error < 300);
        CHECK(o.steps < 5000); // explicit: 5e6
    }
}

TEST_CASE("decay dy/dt = -k y for k from 1e-6 to 1e9: accuracy and number of steps do not depend on the time scale") {
    const double atol[1] = {1e-30};
    long fewest = 1000000, most = 0;
    for (double k : {1e-6, 1e-3, 1., 1e3, 1e6, 1e9}) {
        auto rhs = [=](double, const double* y, double* d) {d[0] = -k * y[0]; return 0;};
        auto exact = [=](double t, double* y) {y[0] = std::exp(-k * t);};
        const Outcome o = integrate<1>(rhs, exact, atol, 1e-6, {0.1 / k, 1 / k, 10 / k, 30 / k});
        std::printf("RESULT decay, k %g: error %.1f tolerances, %ld steps\n", k, o.error, o.steps);
        CHECK(o.flag >= 0);
        CHECK(o.error < 300); // relative to a solution that falls to exp(-30): the errors of all steps add up
        fewest = std::min(fewest, o.steps); most = std::max(most, o.steps);
    }
    CHECK(most < 500 && most - fewest <= 0.1 * fewest); // the problem is the same in units of 1 / k
}

TEST_CASE("two coupled species with the eigenvalues -1 and -1e6 along (1, 1) and (1, -1): a full Jacobian") {
    const double fast = 1e6, slow = 1, atol[2] = {1e-14, 1e-14};
    auto rhs = [=](double, const double* y, double* d) {
        d[0] = -0.5 * (fast + slow) * y[0] + 0.5 * (fast - slow) * y[1]; d[1] = 0.5 * (fast - slow) * y[0] - 0.5 * (fast + slow) * y[1]; return 0;};
    auto exact = [=](double t, double* y) {y[0] = 0.5 * (std::exp(-slow * t) + std::exp(-fast * t)); y[1] = 0.5 * (std::exp(-slow * t) - std::exp(-fast * t));};
    for (double rtol : {1e-4, 1e-6, 1e-8}) {
        const Outcome o = integrate<2>(rhs, exact, atol, rtol, {1e-7, 1e-6, 1e-5, 1e-2, 1., 10.});
        std::printf("RESULT coupled pair, rtol %g: error %.1f tolerances, %ld steps\n", rtol, o.error, o.steps);
        CHECK(o.flag >= 0);
        CHECK(o.error < 300);
        CHECK(o.steps < 2000); // explicit: 5e6
    }
}

TEST_CASE("reversible chain A <-> B <-> C: the total stays 1 to rounding, the equilibrium is that of detailed balance") {
    const double f1 = 1e7, b1 = 1e5, f2 = 3e-2, b2 = 1e-2, atol[3] = {1e-14, 1e-14, 1e-14}; // equilibrium: B / A = f1 / b1, C / B = f2 / b2
    auto rhs = [=](double, const double* y, double* d) {
        const double first = f1 * y[0] - b1 * y[1], second = f2 * y[1] - b2 * y[2];
        d[0] = -first; d[1] = first - second; d[2] = second; return 0;};
    double y[3] = {1, 0, 0}, t = 0, worst = 0;
    ChemBdf<3> bdf = {};
    bdf.create();
    bdf.reinit(0., y, 1e-8, atol, 100000);
    for (double out : {1e-8, 1e-6, 1e-3, 1., 30., 1e3, 1e5}) {
        CHECK(bdf.solve(rhs, out, y, &t) == CVB_SUCCESS);
        worst = std::max(worst, std::fabs(y[0] + y[1] + y[2] - 1));
    }
    const double a = 1 / (1 + f1 / b1 * (1 + f2 / b2));
    std::printf("RESULT reversible chain: total off by %.1e; equilibrium off by %.1e, %.1e, %.1e relative\n", worst, y[0] / a - 1, y[1] / (a * f1 / b1) - 1, y[2] / (a * f1 / b1 * f2 / b2) - 1);
    CHECK(worst < 1e-13);
    CHECK_CLOSE(y[0] / a, 1., 1e-10);
    CHECK_CLOSE(y[1] / (a * f1 / b1), 1., 1e-10);
    CHECK_CLOSE(y[2] / (a * f1 / b1 * f2 / b2), 1., 1e-10);
}

TEST_CASE("a refused state is tried again with a smaller step, an error is passed on, the number of steps is limited") {
    const double atol[1] = {1e-12}, one[1] = {1.};
    double y[1] = {}, t = 0;
    int calls = 0, refused = 0, refusals = 3;
    auto decay = [&](double, const double* x, double* d) {if (++calls > 20 && calls <= 20 + refusals) {refused++; return 1;} d[0] = -1e3 * x[0] * x[0]; return 0;};
    ChemBdf<1> bdf = {};
    bdf.create();
    bdf.reinit(0., one, 1e-6, atol, 100000);
    CHECK(bdf.solve(decay, 10., y, &t) == CVB_SUCCESS);
    CHECK_CLOSE(y[0] * (1 + 1e4), 1., 3e-4);
    CHECK(t == 10.);
    CHECK(refused == 3);

    calls = refused = 0; refusals = 10; // CVODE's limit on failures in one step
    bdf.create();
    bdf.reinit(0., one, 1e-6, atol, 100000);
    CHECK(bdf.solve(decay, 10., y, &t) == CVB_REPTD_RHSFUNC_ERR);
    refusals = 0;

    auto broken = [](double time, const double*, double* d) {d[0] = 1; return (time > 0.5) ? -1 : 0;};
    bdf.create();
    bdf.reinit(0., one, 1e-6, atol, 100000);
    CHECK(bdf.solve(broken, 1., y, &t) == CVB_RHSFUNC_FAIL);

    bdf.create();
    bdf.reinit(0., one, 1e-6, atol, 5);
    CHECK(bdf.solve(decay, 10., y, &t) == CVB_TOO_MUCH_WORK);
    CHECK(t < 10. && bdf.nst == 5);
}

TEST_CASE("no evaluation after the stop time") {
    const double atol[1] = {1e-12}, one[1] = {1.};
    double y[1] = {}, t = 0, latest = 0;
    auto rhs = [&](double time, const double* x, double* d) {latest = std::max(latest, time); d[0] = -x[0]; return 0;};
    ChemBdf<1> bdf = {};
    bdf.create();
    bdf.reinit(0., one, 1e-6, atol, 100000);
    bdf.set_stop_time(2.);
    CHECK(bdf.solve(rhs, 2., y, &t) == CVB_TSTOP_RETURN);
    CHECK(t == 2. && latest <= 2.);
    CHECK_CLOSE(y[0], std::exp(-2.), 3e-5);
}

TEST_MAIN()
