// Unit test: the thermal energy of one mechanical-feedback deposit into one gas cell (src/galaxy_sf/mechanical_fb_cell_energy.h),
// the pair kernel (mechanical_fb_pair_kernel) and the host update (mechanical_fb.cc) in the order the code runs them, on the
// Stella arm (GALSF_RESOLVEDISM + GALSF_RESOLVEDISM_STELLAR_TABLES) and on the trunk arm. A cell of mass m0 and specific energy
// u0 receives ejecta dm and coupled heat dE: m_f u_f - m0 u0 = dE to round-off, and the predicted energy follows u.
// On the Stella arm the pair kernel must not share u over the added mass (the host dilutes): with that dilution the cell
// would end at dE - dm u0 (double dilution, the trunk-merge bug fixed in 17de80522); the test prints the residual in units of dm u0.
#include "test_harness.h"
#include <cmath>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif
#define DMAX(a, b) ((a) > (b) ? (a) : (b))

namespace stella_ns {
#define GALSF_RESOLVEDISM
#define GALSF_RESOLVEDISM_STELLAR_TABLES
#include "src/galaxy_sf/mechanical_fb_cell_energy.h"
static const bool stella = true;
} // namespace stella_ns

namespace trunk_ns {
#undef MECHANICAL_FB_CELL_ENERGY_H
#undef GALSF_RESOLVEDISM
#undef GALSF_RESOLVEDISM_STELLAR_TABLES
#include "src/galaxy_sf/mechanical_fb_cell_energy.h"
static const bool stella = false;
} // namespace trunk_ns

struct Cell { double m, u, u_pred; };

// one deposit, in the order of the code: pair kernel (local copies), then the host update of the cell
#define DEPOSIT(NS)                                                                                                         \
static Cell deposit_##NS(double m0, double u0, double dm, double dE)                                                        \
{                                                                                                                           \
    /* pair kernel (mechanical_fb_pair_kernel): mass first, then u, then the coupled heat d_Egy_internal / Mass_j */        \
    double Mass_j = m0 + dm, u = NS::mechfb_pair_u_after_mass(u0, m0, Mass_j);                                              \
    double d_Egy_internal = dE / Mass_j; if(d_Egy_internal > 0) {u += d_Egy_internal;}                                      \
    double dTE = NS::mechfb_pair_TE_injected(m0, Mass_j, u0, u);                                                            \
    /* host (verify_and_assign_local_mechfb_interactions) */                                                                \
    Cell c = {Mass_j, u0, u0}; double mf = Mass_j;                                                                          \
    if(NS::stella) {c.u *= m0 / mf; c.u_pred *= m0 / mf;}                                                                   \
    if(NS::mechfb_cell_takes_deposit(dTE, dm)) {                                                                            \
        double dU = NS::mechfb_cell_dU(m0, mf, dm, c.u, &dTE);                                                              \
        c.u_pred = NS::mechfb_cell_u_pred_after(c.u_pred, dU, dTE, m0, mf);                                                 \
        c.u += dU;                                                                                                          \
    }                                                                                                                       \
    return c;                                                                                                               \
}
DEPOSIT(stella_ns)
DEPOSIT(trunk_ns)

template <class F>
static void check_arm(const char *name, F deposit)
{
    double worst = 0, worst_in_dmu0 = 0; int n = 0;
    for(double m0 : {1.0e-3, 0.7, 3.0}) for(double u0 : {0.0, 1.0e-2, 5.0, 2.0e3}) for(double dm : {0.0, 1.0e-6, 0.03, 0.4, 2.5})
    for(double dE : {0.0, 1.0e-8, 0.2, 40.0, 9.0e4}) {
        Cell c = deposit(m0, u0, dm, dE);
        double got = c.m * c.u - m0 * u0, scale = DMAX(DMAX(dE, m0 * u0), (m0 + dm) * u0) + 1e-300;
        double res = got - dE;
        CHECK_CLOSE(got, dE, 1e-12 * scale);
        CHECK_CLOSE(c.u_pred, c.u, 1e-12 * DMAX(c.u, 1e-300));
        CHECK(c.u >= 0);
        worst = DMAX(worst, std::fabs(res) / scale);
        if(dm * u0 > 0) {double r = res / (dm * u0); if(std::fabs(r) > std::fabs(worst_in_dmu0)) {worst_in_dmu0 = r;}}
        n++;
    }
    std::printf("  %s arm: %d deposits, max |m_f u_f - m0 u0 - dE| / scale = %.3e (largest residual in units of dm u0: %.3g)\n",
                name, n, worst, worst_in_dmu0);
}

TEST_CASE("Stella arm: one deposit, m_f u_f - m0 u0 = coupled heat (no double dilution)") {
    check_arm("Stella", deposit_stella_ns);
}

TEST_CASE("trunk arm: one deposit, m_f u_f - m0 u0 = coupled heat") {
    check_arm("trunk", deposit_trunk_ns);
}

TEST_CASE("Stella arm: the pair kernel leaves u alone, books cold ejecta; mass with no heat dilutes u on the host") {
    double m0 = 2.0, u0 = 7.0, dm = 0.5;
    CHECK(stella_ns::mechfb_pair_u_after_mass(u0, m0, m0 + dm) == u0);
    CHECK(trunk_ns::mechfb_pair_u_after_mass(u0, m0, m0 + dm) == u0 * (m0 / (m0 + dm)));
    Cell s = deposit_stella_ns(m0, u0, dm, 0.0), t = deposit_trunk_ns(m0, u0, dm, 0.0);
    CHECK_CLOSE(s.u, u0 * m0 / (m0 + dm), 1e-14 * u0);
    CHECK_CLOSE(t.u, u0 * m0 / (m0 + dm), 1e-14 * u0);
    Cell h = deposit_stella_ns(m0, u0, 0.0, 3.0); /* heat without mass */
    CHECK_CLOSE(h.u, u0 + 3.0 / m0, 1e-14 * h.u);
}

TEST_MAIN()
