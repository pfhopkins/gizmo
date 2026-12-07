// Unit test: Stella feedback parity extensions (STL-403, STL-356, STL-409):
//   1. GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION (STL-403): stbl_X_init(T, logZ, k) linear in logZ with clamping,
//      and single_star_ejecta_birth_composition swaps the table's X_init(Z) for the star's birth abundances X_star
//      (m_k += M_ej * (X_star,k - X_init,k(Z))), preserves total M_ej across SN, AGB and wind channels, clips negative
//      slots to zero while rescaling the remainder, and reduces to identity when X_star == X_init(Z).
//   2. GALSF_RESOLVEDISM_CR_INJECT_FULL_SHARE (STL-356): mechfb_cr_inject_rsol_scale(r) divides out the reduced-speed-of-light
//      factor r in (0, 1) on the single-bin Stella CR injection path so the cell receives the full CR energy share, while
//      leaving r <= 0 or r >= 1 and the default arm untouched.
//   3. GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS (STL-409): photoion_recomb_bill_he_factor() multiplies the recombination
//      bill by (1 + ABHE) under CHEMISTRYNETWORK=17 (both evolved ABHE=0.1 and primordial ABHE=0.079), and is 1.0 by default.
#include "test_harness.h"
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif
#define DMIN(a, b) ((a) < (b) ? (a) : (b))
#define DMAX(a, b) ((a) > (b) ? (a) : (b))

using MyFloat = double;
#define METALS_EXTRA_PASSIVE_SPECIES_OFFSET 11

namespace stbl_ns {
#define GALSF_RESOLVEDISM
#define GALSF_RESOLVEDISM_STELLAR_TABLES
#define GALSF_RESOLVEDISM_METALS_INDIVIDUAL
#define GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION
#include "src/galaxy_sf/stellar_solar_abundances.h"
#include "src/galaxy_sf/stellar_evolution_tables.h"
#include "src/galaxy_sf/single_star_ejecta_composition.h"
} // namespace stbl_ns

namespace cr_default_ns {
#include "src/galaxy_sf/mechanical_fb_cr_share.h"
} // namespace cr_default_ns

namespace cr_full_ns {
#undef MECHANICAL_FB_CR_SHARE_H
#define GALSF_RESOLVEDISM
#define GALSF_RESOLVEDISM_CR_INJECT_FULL_SHARE
#define N_CR_PARTICLE_BINS 1
#include "src/galaxy_sf/mechanical_fb_cr_share.h"
} // namespace cr_full_ns

namespace pi_default_ns {
#include "src/galaxy_sf/photoion_recomb_bill.h"
} // namespace pi_default_ns

namespace pi_he_evolved_ns {
#undef PHOTOION_RECOMB_BILL_H
#define SGCHEM
#define CHEMISTRYNETWORK 17
#define GALSF_FB_PHOTOIONIZATION_PER_DIRECTION
#define GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS
#include "src/cooling/sgchem/sgchem_consts.h"
#include "src/galaxy_sf/photoion_recomb_bill.h"
} // namespace pi_he_evolved_ns

namespace pi_he_primordial_ns {
#undef PHOTOION_RECOMB_BILL_H
#undef SGCHEM_H
#undef ABHE
#undef SGCHEM_ABHE_SET_HERE
#define SGCHEM_PRIMORDIAL_HELIUM
#include "src/cooling/sgchem/sgchem_consts.h"
#include "src/galaxy_sf/photoion_recomb_bill.h"
} // namespace pi_he_primordial_ns

TEST_CASE("STL-403: stbl_X_init linear interpolation in logZ and birth-composition swap") {
    using namespace stbl_ns;
    double log_Z[STBL_NZ];
    double X_init[STBL_NZ * STBL_NELEM];
    for (int iz = 0; iz < STBL_NZ; iz++) {
        log_Z[iz] = -5.0 + 0.25 * iz; // [-5.0, -1.5]
        double Z = std::pow(10.0, log_Z[iz]);
        double scale = Z / STELLAR_SOLAR_Z;
        double z_sum = 0;
        for (int k = 2; k < STBL_NELEM; k++) {
            X_init[iz * STBL_NELEM + k] = stellar_solar_massfrac[k] * scale;
            z_sum += X_init[iz * STBL_NELEM + k];
        }
        X_init[iz * STBL_NELEM + 1] = 0.2485;
        X_init[iz * STBL_NELEM + 0] = 1.0 - 0.2485 - z_sum;
    }
    StellarTablesView T{};
    T.log_Z = log_Z;
    T.X_init = X_init;

    // Clamping below and above grid + interior midpoint interpolation
    CHECK_CLOSE(stbl_X_init(T, -9.0, ELEM_Fe), X_init[0 * STBL_NELEM + ELEM_Fe], 1e-15);
    CHECK_CLOSE(stbl_X_init(T, +1.0, ELEM_Fe), X_init[(STBL_NZ - 1) * STBL_NELEM + ELEM_Fe], 1e-15);
    double logZ_mid = 0.5 * (log_Z[7] + log_Z[8]);
    double expected_fe = 0.5 * (X_init[7 * STBL_NELEM + ELEM_Fe] + X_init[8 * STBL_NELEM + ELEM_Fe]);
    CHECK_CLOSE(stbl_X_init(T, logZ_mid, ELEM_Fe), expected_fe, 1e-15);
    CHECK(stbl_X_init(T, logZ_mid, -1) == 0.0);
    CHECK(stbl_X_init(T, logZ_mid, STBL_NELEM) == 0.0);

    // 1. Identity when star's birth slots match X_init(logZ)
    MyFloat slots_solar[METALS_EXTRA_PASSIVE_SPECIES_OFFSET + STELLAR_EXTRA_NELEM] = {0};
    double x_init_mid[STBL_NELEM];
    for (int k = 0; k < STBL_NELEM; k++) x_init_mid[k] = stbl_X_init(T, logZ_mid, k);
    stellar_element_abundance_to_slots(x_init_mid, slots_solar);

    double m_orig[STBL_NELEM], m_swap[STBL_NELEM];
    double Mej = 14.5;
    for (int k = 0; k < STBL_NELEM; k++) {
        m_orig[k] = Mej * x_init_mid[k];
        m_swap[k] = m_orig[k];
    }
    m_orig[ELEM_O] += 1.2; m_orig[ELEM_H] -= 1.2; // fresh oxygen yield
    for (int k = 0; k < STBL_NELEM; k++) m_swap[k] = m_orig[k];
    double clip0 = single_star_ejecta_birth_composition(T, slots_solar, logZ_mid, m_swap);
    CHECK_CLOSE(clip0, 0.0, 1e-15);
    for (int k = 0; k < STBL_NELEM; k++) {
        CHECK_CLOSE(m_swap[k], m_orig[k], 1e-13 * Mej);
    }

    // 2. Star born with doubled Fe (and doubled Mn, an extra non-FIRE slot!), balanced out of H:
    double x_star[STBL_NELEM];
    for (int k = 0; k < STBL_NELEM; k++) x_star[k] = x_init_mid[k];
    double dX_fe = x_init_mid[ELEM_Fe], dX_mn = x_init_mid[ELEM_Mn];
    x_star[ELEM_Fe] += dX_fe;
    x_star[ELEM_Mn] += dX_mn;
    x_star[ELEM_H]  -= (dX_fe + dX_mn);
    MyFloat slots_fe2[METALS_EXTRA_PASSIVE_SPECIES_OFFSET + STELLAR_EXTRA_NELEM] = {0};
    stellar_element_abundance_to_slots(x_star, slots_fe2);

    for (int k = 0; k < STBL_NELEM; k++) m_swap[k] = m_orig[k];
    double clip1 = single_star_ejecta_birth_composition(T, slots_fe2, logZ_mid, m_swap);
    CHECK_CLOSE(clip1, 0.0, 1e-15);
    CHECK_CLOSE(m_swap[ELEM_Fe], m_orig[ELEM_Fe] + Mej * dX_fe, 1e-13 * Mej);
    CHECK_CLOSE(m_swap[ELEM_Mn], m_orig[ELEM_Mn] + Mej * dX_mn, 1e-13 * Mej);
    CHECK_CLOSE(m_swap[ELEM_H],  m_orig[ELEM_H]  - Mej * (dX_fe + dX_mn), 1e-13 * Mej);
    double sum_after = 0;
    for (int k = 0; k < STBL_NELEM; k++) sum_after += m_swap[k];
    CHECK_CLOSE(sum_after, Mej, 1e-13 * Mej);

    // 3. Negative-slot clipping (e.g. a C-depleted star where table destroyed C below X_init - X_star)
    double x_dep[STBL_NELEM];
    for (int k = 0; k < STBL_NELEM; k++) x_dep[k] = x_init_mid[k];
    x_dep[ELEM_H] += x_dep[ELEM_C];
    x_dep[ELEM_C] = 0.0; // zero birth C, while table had C destroyed by CNO to 0.3 * X_init,C
    MyFloat slots_dep[METALS_EXTRA_PASSIVE_SPECIES_OFFSET + STELLAR_EXTRA_NELEM] = {0};
    stellar_element_abundance_to_slots(x_dep, slots_dep);

    double m_cno[STBL_NELEM];
    for (int k = 0; k < STBL_NELEM; k++) m_cno[k] = Mej * x_init_mid[k];
    double destroyed_c = 0.7 * Mej * x_init_mid[ELEM_C];
    m_cno[ELEM_C] -= destroyed_c; // leaves 0.3 * Mej * X_init,C < Mej * X_init,C
    m_cno[ELEM_N] += destroyed_c;
    double expected_clip = 0.7 * Mej * x_init_mid[ELEM_C];
    double clip2 = single_star_ejecta_birth_composition(T, slots_dep, logZ_mid, m_cno);
    CHECK_CLOSE(clip2, expected_clip, 1e-13 * Mej);
    CHECK(m_cno[ELEM_C] == 0.0);
    double sum_clipped = 0;
    for (int k = 0; k < STBL_NELEM; k++) {
        CHECK(m_cno[k] >= 0.0);
        sum_clipped += m_cno[k];
    }
    CHECK_CLOSE(sum_clipped, Mej, 1e-13 * Mej);
}

TEST_CASE("STL-356: GALSF_RESOLVEDISM_CR_INJECT_FULL_SHARE divides out reduced-speed factor") {
    // Default arm: r * cr_to_inject (no division)
    CHECK_CLOSE(cr_default_ns::mechfb_cr_inject_effective_factor(0.031), 0.031, 1e-15);
    CHECK_CLOSE(cr_default_ns::mechfb_cr_inject_effective_factor(1.0), 1.0, 1e-15);
    CHECK_CLOSE(cr_default_ns::mechfb_cr_inject_effective_factor(0.0), 0.0, 1e-15);

    // Full-share arm: r in (0, 1) divides out r so r * (1/r) == 1.0 (100% of CosmicRay_SNeFraction reaches CR fluid)
    for (double r : {1e-4, 0.01, 0.031, 0.3, 0.999}) {
        double eff = cr_full_ns::mechfb_cr_inject_effective_factor(r);
        CHECK_CLOSE(eff, 1.0, 1e-14);
    }
    // Unreduced (r >= 1) or disabled (r <= 0) is not divided
    CHECK_CLOSE(cr_full_ns::mechfb_cr_inject_effective_factor(1.0), 1.0, 1e-15);
    CHECK_CLOSE(cr_full_ns::mechfb_cr_inject_effective_factor(1.5), 1.5, 1e-15);
    CHECK_CLOSE(cr_full_ns::mechfb_cr_inject_effective_factor(0.0), 0.0, 1e-15);
    CHECK_CLOSE(cr_full_ns::mechfb_cr_inject_effective_factor(-0.2), -0.2, 1e-15);
}

TEST_CASE("STL-409: GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS scales recombination bill by 1 + ABHE") {
    const double alpha_B = 2.6e-13, X_evolved = 0.7065, X_prim = 0.76, mp = 1.6726219e-24;
    double base_ev = alpha_B * X_evolved * X_evolved / (mp * mp);
    double base_pr = alpha_B * X_prim * X_prim / (mp * mp);

    CHECK_CLOSE(pi_default_ns::photoion_recomb_bill_he_factor(), 1.0, 1e-15);
    CHECK_CLOSE(pi_default_ns::photoion_recomb_bill_cgs(alpha_B, X_evolved, mp, 1e-22, 2e33),
                base_ev * 1e-22 * 2e33, 1e-13 * base_ev * 1e-22 * 2e33);

    CHECK_CLOSE(pi_he_evolved_ns::photoion_recomb_bill_he_factor(), 1.1, 1e-15);
    CHECK_CLOSE(pi_he_evolved_ns::photoion_recomb_bill_cgs(alpha_B, X_evolved, mp, 1e-22, 2e33),
                1.1 * base_ev * 1e-22 * 2e33, 1e-13 * base_ev * 1e-22 * 2e33);

    CHECK_CLOSE(pi_he_primordial_ns::photoion_recomb_bill_he_factor(), 1.079, 1e-15);
    CHECK_CLOSE(pi_he_primordial_ns::photoion_recomb_bill_cgs(alpha_B, X_prim, mp, 1e-22, 2e33),
                1.079 * base_pr * 1e-22 * 2e33, 1e-13 * base_pr * 1e-22 * 2e33);
}

TEST_MAIN()
