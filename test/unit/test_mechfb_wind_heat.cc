// Unit test: the heat of a wind (mass-return mode, loop_iteration 1) deposit per wind mode, from src/galaxy_sf/mechanical_fb_cell_energy.h
// (mechfb_retain_thermal, mechfb_pair_residual_heat) with the cell update of the same header, in the order the pair kernel
// (mechanical_fb_functions.h) and the host (mechanical_fb.cc) run them, on the Stella arm (GALSF_RESOLVEDISM + _STELLAR_TABLES):
//   GALSF_RESOLVEDISM_WINDS + _WINDS_THERMAL: the cell's star-frame closure is the heat, as before the switch existed;
//   GALSF_RESOLVEDISM_WINDS alone: momentum-only winds, no heat: m_f u_f = m0 u0 (u only diluted by the added mass);
//   GALSF_RESOLVEDISM_WINDS + _WINDS_THERMAL_ONLY, and no GALSF_RESOLVEDISM_WINDS (AGB death ejecta only): heat kept.
// Supernovae and Type Ia (loop_iteration 0) keep their heat in every mode.
#include "test_harness.h"
#include <cmath>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif
#define DMAX(a, b) ((a) > (b) ? (a) : (b))
#define GALSF_RESOLVEDISM
#define GALSF_RESOLVEDISM_STELLAR_TABLES

namespace thermal_ns {
#define GALSF_RESOLVEDISM_WINDS
#define GALSF_RESOLVEDISM_WINDS_THERMAL
#include "src/galaxy_sf/mechanical_fb_cell_energy.h"
} // namespace thermal_ns

namespace momentum_ns {
#undef MECHANICAL_FB_CELL_ENERGY_H
#undef GALSF_RESOLVEDISM_WINDS_THERMAL
#include "src/galaxy_sf/mechanical_fb_cell_energy.h"
} // namespace momentum_ns

namespace thermal_only_ns {
#undef MECHANICAL_FB_CELL_ENERGY_H
#define GALSF_RESOLVEDISM_WINDS_THERMAL_ONLY
#include "src/galaxy_sf/mechanical_fb_cell_energy.h"
} // namespace thermal_only_ns

namespace nowinds_ns {
#undef MECHANICAL_FB_CELL_ENERGY_H
#undef GALSF_RESOLVEDISM_WINDS_THERMAL_ONLY
#undef GALSF_RESOLVEDISM_WINDS
#include "src/galaxy_sf/mechanical_fb_cell_energy.h"
} // namespace nowinds_ns

struct Cell { double m, u, u_pred; };

// one deposit of mode loop: the pair kernel's heat (residual, then the Stella closure if the mode keeps heat,
// mechanical_fb_functions.h), then mass, u and the booked heat, then the host update of the cell
#define DEPOSIT(NS)                                                                                                         \
static double heat_##NS(int loop, double pnorm, double U_residual, double closure)                                         \
{                                                                                                                           \
    int retain = NS::mechfb_retain_thermal(loop);                                                                           \
    double d_Egy_internal = NS::mechfb_pair_residual_heat(retain, pnorm, U_residual);                                       \
    if(retain) {d_Egy_internal = closure;} /* the Stella arm: the cell closes its share in the star's frame */             \
    return d_Egy_internal;                                                                                                  \
}                                                                                                                           \
static Cell deposit_##NS(int loop, double m0, double u0, double dm, double closure)                                        \
{                                                                                                                           \
    double Mass_j = m0 + dm, u = NS::mechfb_pair_u_after_mass(u0, m0, Mass_j);                                              \
    double d_Egy_internal = heat_##NS(loop, 0.3, 5.0, closure) / Mass_j; if(d_Egy_internal > 0) {u += d_Egy_internal;}     \
    double dTE = NS::mechfb_pair_TE_injected(m0, Mass_j, u0, u);                                                            \
    Cell c = {Mass_j, u0 * m0 / Mass_j, u0 * m0 / Mass_j}; /* the Stella host dilutes u at once (mechanical_fb.cc) */      \
    if(NS::mechfb_cell_takes_deposit(dTE, dm)) {                                                                            \
        double dU = NS::mechfb_cell_dU(m0, Mass_j, dm, c.u, &dTE);                                                          \
        c.u_pred = NS::mechfb_cell_u_pred_after(c.u_pred, dU, dTE, m0, Mass_j);                                             \
        c.u += dU;                                                                                                          \
    }                                                                                                                       \
    return c;                                                                                                               \
}
DEPOSIT(thermal_ns)
DEPOSIT(momentum_ns)
DEPOSIT(thermal_only_ns)
DEPOSIT(nowinds_ns)

static const double M0[] = {1.0e-3, 0.7, 3.0}, U0[] = {0.0, 1.0e-2, 5.0, 2.0e3}, DM[] = {1.0e-6, 0.03, 0.4}, CL[] = {0.0, 1.0e-8, 0.2, 40.0};

TEST_CASE("which mode keeps heat: only momentum-only winds (WINDS without _THERMAL) drop it, and only for loop_iteration 1") {
    CHECK(thermal_ns::mechfb_retain_thermal(0) == 1);      CHECK(thermal_ns::mechfb_retain_thermal(1) == 1);
    CHECK(momentum_ns::mechfb_retain_thermal(0) == 1);     CHECK(momentum_ns::mechfb_retain_thermal(1) == 0);
    CHECK(thermal_only_ns::mechfb_retain_thermal(0) == 1); CHECK(thermal_only_ns::mechfb_retain_thermal(1) == 1);
    CHECK(nowinds_ns::mechfb_retain_thermal(0) == 1);      CHECK(nowinds_ns::mechfb_retain_thermal(1) == 1);
}

TEST_CASE("residual heat: pnorm x U_residual if the mode keeps heat, else 0 (bit for bit)") {
    for(double p : {0.0, 0.25, 1.0}) for(double U : {-3.0, 0.0, 7.5e-3, 2.0e4}) {
        CHECK(momentum_ns::mechfb_pair_residual_heat(1, p, U) == p * U);
        CHECK(momentum_ns::mechfb_pair_residual_heat(0, p, U) == 0.0);
        CHECK(thermal_ns::mechfb_pair_residual_heat(1, p, U) == p * U);
    }
}

TEST_CASE("WINDS_THERMAL: a wind deposit adds the closure as heat, unchanged; SNe the same in every mode") {
    int n = 0;
    for(double m0 : M0) for(double u0 : U0) for(double dm : DM) for(double cl : CL) {
        CHECK(heat_thermal_ns(1, 0.3, 5.0, cl) == cl);
        CHECK(heat_thermal_only_ns(1, 0.3, 5.0, cl) == cl);
        CHECK(heat_nowinds_ns(1, 0.3, 5.0, cl) == cl);
        CHECK(heat_momentum_ns(0, 0.3, 5.0, cl) == cl); /* supernovae and Type Ia keep their heat */
        Cell c = deposit_thermal_ns(1, m0, u0, dm, cl);
        double scale = DMAX(DMAX(cl, m0 * u0), 1e-300);
        CHECK_CLOSE(c.m * c.u - m0 * u0, cl, 1e-12 * scale);
        CHECK_CLOSE(c.u_pred, c.u, 1e-12 * DMAX(c.u, 1e-300));
        Cell t = deposit_thermal_only_ns(1, m0, u0, dm, cl), w = deposit_nowinds_ns(1, m0, u0, dm, cl);
        CHECK(t.u == c.u && w.u == c.u); /* THERMAL_ONLY and the AGB ejecta without winds keep the same heat */
        n++;
    }
    std::printf("  WINDS_THERMAL: %d wind deposits, m_f u_f - m0 u0 = closure heat\n", n);
}

TEST_CASE("momentum-only winds: a wind deposit adds no heat (d_Egy_internal = 0), u only diluted by the added mass") {
    double worst = 0; int n = 0;
    for(double m0 : M0) for(double u0 : U0) for(double dm : DM) for(double cl : CL) {
        CHECK(heat_momentum_ns(1, 0.3, 5.0, cl) == 0.0);
        CHECK(heat_momentum_ns(1, 1.0, -2.0, cl) == 0.0);
        Cell c = deposit_momentum_ns(1, m0, u0, dm, cl);
        double scale = DMAX(m0 * u0, 1e-300);
        CHECK_CLOSE(c.m * c.u, m0 * u0, 1e-13 * scale);
        CHECK_CLOSE(c.u, u0 * m0 / (m0 + dm), 1e-13 * DMAX(u0, 1e-300));
        CHECK_CLOSE(c.u_pred, c.u, 1e-13 * DMAX(c.u, 1e-300));
        if(cl > 0) {CHECK(c.u < deposit_thermal_ns(1, m0, u0, dm, cl).u);}
        worst = DMAX(worst, std::fabs(c.m * c.u - m0 * u0) / scale);
        n++;
    }
    std::printf("  momentum-only: %d wind deposits, max |m_f u_f - m0 u0| / (m0 u0) = %.3e\n", n, worst);
}

TEST_MAIN()
