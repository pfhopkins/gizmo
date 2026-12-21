// Unit tests for src/hydro/gradient_self_pair_helpers.h:
// Verifies that self-pairs (j == i, r == 0, dp == 0, dwk_i == 0) admitted by
// gradient_pair_separation under KERNEL_CRK_FACES and HYDRO_SPH do not produce
// 0.0 / 0.0 = NaN in GlassAcc (HYDRO_FIX_MESH_MOTION == 6) or DtB/divB (HYDRO_SPH + MAGNETIC),
// while preserving exact values for all distinct neighbor pairs (r > 0).

#include "test_harness.h"
#include "src/hydro/gradient_self_pair_helpers.h"
#include <cmath>

TEST_CASE("gradient_glass_acc_pair_term avoids 0/0 NaN at r=0 and matches dp/r^3 for r>0")
{
    const Vec3<double> dp_self{0.0, 0.0, 0.0};
    const double r_self = 0.0;

    // Document legacy 0.0 / 0.0 = NaN defect:
    const double legacy_self = dp_self[0] / (r_self * r_self * r_self);
    CHECK(std::isnan(legacy_self));

    // Fixed helper returns exact {0, 0, 0} without NaN:
    const Vec3<double> fixed_self = gradient_glass_acc_pair_term(dp_self, r_self);
    for (int k = 0; k < 3; ++k) {
        CHECK(std::isfinite(fixed_self[k]));
        CHECK_CLOSE(fixed_self[k], 0.0, 1e-15);
    }

    // Accumulating self-pair + distinct neighbor preserves exact dp / r^3 sum:
    const Vec3<double> dp_ngb{0.3, -0.4, 0.0};
    const double r_ngb = 0.5;
    const Vec3<double> acc = fixed_self + gradient_glass_acc_pair_term(dp_ngb, r_ngb);
    CHECK_CLOSE(acc[0],  0.3 / 0.125, 1e-15);
    CHECK_CLOSE(acc[1], -0.4 / 0.125, 1e-15);
    CHECK_CLOSE(acc[2],  0.0,         1e-15);
}

TEST_CASE("gradient_sph_mhd_dwk_over_r avoids 0/0 NaN at r=0 and matches m*dwk/r for r>0")
{
    const double mass = 1.25e-3;
    const double dwk_self = 0.0;
    const double r_self = 0.0;

    // Legacy 0.0 / 0.0 = NaN defect:
    CHECK(std::isnan(mass * dwk_self / r_self));

    // Fixed helper returns 0.0 cleanly at r=0 and exact m * dwk / r for r > 0:
    const double fixed_self = gradient_sph_mhd_dwk_over_r(mass, dwk_self, r_self);
    CHECK(std::isfinite(fixed_self));
    CHECK_CLOSE(fixed_self, 0.0, 1e-15);

    const double fixed_ngb = gradient_sph_mhd_dwk_over_r(mass, -2.4, 0.3);
    CHECK_CLOSE(fixed_ngb, mass * (-2.4) / 0.3, 1e-15);
}

TEST_MAIN()
