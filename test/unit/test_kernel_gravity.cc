// Consistency of the softened-gravity kernel (src/mesh/kernel.h, kernel_gravity) for the KERNEL_FUNCTION this
// file is compiled with: the force, tidal and dphi/dh closed forms against the potential, the Newtonian values
// at the kernel edge, and continuity across the internal joints of the piecewise kernels.
// UNIT_TEST_VARIANTS: -DKERNEL_FUNCTION=1 | -DKERNEL_FUNCTION=2 | -DKERNEL_FUNCTION=3 | -DKERNEL_FUNCTION=4 | -DKERNEL_FUNCTION=5 | -DKERNEL_FUNCTION=6 | -DKERNEL_FUNCTION=7 | -DKERNEL_FUNCTION=8 | -DKERNEL_FUNCTION=9
#include "test_harness.h"
#include <algorithm>
#include <cmath>
#define GIZMO_GPU_FUNCTION
#define NUMDIMS 3
#include "../../src/mesh/kernel.h"

// with h = 1: phi = mode -1, m1 = (1/u) dphi/du = mode 1, m2 = -(1/u) dm1/du = mode 2, m0 = -(phi + u dphi/du) = mode 0
static double g(double u, int mode) {return kernel_gravity(u, 1.0, 1.0, mode);}
static double ddu(int mode, double u, double h) {return (g(u - 2*h, mode) - 8*g(u - h, mode) + 8*g(u + h, mode) - g(u + 2*h, mode)) / (12*h);}

static const int N = 3000;          // u = k/N hits the joints 1/5, 1/3, 1/2, 3/5, 2/3 of the piecewise kernels
static const double H = 5e-5;       // finite-difference step; the stencil u +- 2H around (k + 1/2)/N stays between grid points
static const double TOL = 1e-6;     // relative to the largest magnitude of the quantity over 0 < u < 1

static double scale(int mode) {double s = 0; for(int k = 1; k < N; k++) {s = std::max(s, std::fabs(g((double)k / N, mode)));} return s;}

TEST_CASE("kernel_gravity: force is (1/u) dphi/du") {
    CHECK(2*H < 0.5 / N);
    double s = scale(1);
    for(int k = 0; k < N; k++) {double u = (k + 0.5) / N; CHECK_CLOSE(g(u, 1), ddu(-1, u, H) / u, TOL * s);}
}

TEST_CASE("kernel_gravity: tidal term is -(1/u) d(force term)/du") {
    double s = scale(2);
    for(int k = 0; k < N; k++) {double u = (k + 0.5) / N; CHECK_CLOSE(g(u, 2), -ddu(1, u, H) / u, TOL * s);}
}

TEST_CASE("kernel_gravity: dphi/dh term is -(phi + u dphi/du)") {
    double s = scale(0);
    for(int k = 0; k < N; k++) {double u = (k + 0.5) / N; CHECK_CLOSE(g(u, 0), -(g(u, -1) + u * ddu(-1, u, H)), TOL * s);}
}

TEST_CASE("kernel_gravity: Newtonian values at the kernel edge") {
    double u = std::nextafter(1.0, 0.0);
    CHECK_CLOSE(g(u, -1), -1.0, 1e-12);
    CHECK_CLOSE(g(u, 1), 1.0, 1e-12);
    CHECK_CLOSE(g(u, 2), 3.0, 1e-11);
    CHECK_CLOSE(g(u, 0), 0.0, 1e-12 * scale(0));
}

TEST_CASE("kernel_gravity: every mode is continuous inside the kernel") {
    const int modes[4] = {-1, 1, 2, 0};
    for(int m = 0; m < 4; m++) {
        double s = scale(modes[m]);
        for(int k = 1; k < N; k++) {double u = (double)k / N; CHECK_CLOSE(g(std::nextafter(u, 0.0), modes[m]), g(u, modes[m]), 1e-12 * s);}
    }
}

TEST_MAIN()
