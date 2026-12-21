// Unit tests for src/solids/pic_mhd_functions.h:
//   1. Negative-species (electron q/m < 0) and zero-B / neutral gyro-timestep
//      safety in pic_mhd_gyro_courant_dt (fixes negative dt_courant_pic & 0/0/-Inf).
//   2. Subluminal & superluminal Lorentz factor clamping in pic_mhd_safe_lorentz_gamma
//      and pic_mhd_boris_step (prevents 1/sqrt(1 - beta^2) NaN poisoning when
//      linear 3-velocity KDK half-kicks exceed a * reduced_C).
//   3. Zero-slip (Vel == Gas_Velocity) continuity under RSOL < 1 (verifying removal
//      of the aerodynamic dust vgas_mag > 0 gate) and populated Grain_AccelTimeMin.
//   4. Shepard volume-weight normalization pic_mhd_shepard_bnorm for extensive
//      CellP[j].BPred = B_j * V_j interpolation onto disordered PIC particles.

#include "test_harness.h"
#include "src/solids/pic_mhd_functions.h"
#include <cmath>

namespace {

// Legacy formulas from trunk 56ba6b219, used only to document & assert the
// exact pre-fix failure modes alongside the production fixes.
double legacy_gyro_courant_dt(double dt_courant_in, double qm, double B2, double beta2, double lorentz_units)
{
    double gamma_lorentz = 1.0 / std::sqrt(DMAX(1.0 - DMAX(DMIN(beta2, 1.0), 0.0), MIN_REAL_NUMBER));
    double dt_courant_pic = 0.5 / ((qm / gamma_lorentz) * std::sqrt(B2) * lorentz_units);
    if (dt_courant_pic < dt_courant_in) dt_courant_in = dt_courant_pic;
    return dt_courant_in;
}

} // namespace

TEST_CASE("pic_mhd_gyro_courant_dt handles negative q/m, B=0, and q/m=0 safely")
{
    const double dt_in = 1.0e-2;
    const double B2 = 4.0;          // |B| = 2
    const double beta2 = 0.36;      // gamma = 1.25
    const double lu = 10.0;

    // Proton (q/m = +1): omega = (1 / 1.25) * 2 * 10 = 16 -> dt_pic = 0.5 / 16 = 0.03125 > 0.01 -> keeps dt_in
    CHECK_CLOSE(pic_mhd_gyro_courant_dt(dt_in, 1.0, B2, beta2, lu), dt_in, 1e-15);

    // Stronger field (|B| = 20, B2 = 400): omega = 160 -> dt_pic = 0.003125 < dt_in
    const double dt_pos = pic_mhd_gyro_courant_dt(dt_in, 1.0, 400.0, beta2, lu);
    CHECK_CLOSE(dt_pos, 0.5 / 160.0, 1e-15);

    // Negative charge (antiproton q/m = -1 and electron q/m = -1836.15):
    // Legacy formula produced NEGATIVE dt_courant_pic (< dt_in), crashing the timestep!
    CHECK(legacy_gyro_courant_dt(dt_in, -1836.15, B2, beta2, lu) < 0.0);

    // Fixed production helper uses |q/m| and returns identical positive gyro-step for +/- q:
    const double dt_antiproton = pic_mhd_gyro_courant_dt(dt_in, -1.0, 400.0, beta2, lu);
    CHECK_CLOSE(dt_antiproton, dt_pos, 1e-15);

    const double dt_electron = pic_mhd_gyro_courant_dt(dt_in, -1836.15, B2, beta2, lu);
    const double expected_e = 0.5 / ((1836.15 / 1.25) * 2.0 * lu);
    CHECK(dt_electron > 0.0);
    CHECK_CLOSE(dt_electron, expected_e, 1e-15);

    // Zero magnetic field (e.g. startup before density() populates Gas_B) or neutral test particle:
    CHECK_CLOSE(pic_mhd_gyro_courant_dt(dt_in, -1836.15, 0.0, beta2, lu), dt_in, 1e-15);
    CHECK_CLOSE(pic_mhd_gyro_courant_dt(dt_in,  1.0,     0.0, beta2, lu), dt_in, 1e-15);
    CHECK_CLOSE(pic_mhd_gyro_courant_dt(dt_in,  0.0,   400.0, beta2, lu), dt_in, 1e-15);
}

TEST_CASE("pic_mhd_boris_step stays finite at superluminal 3-velocity and conserves gamma in pure B")
{
    const double c_code = 300.0;
    const double c_cgs  = 2.99792458e10;
    const double e_cgs  = 4.80320425e-10;
    const double mp_cgs = 1.6726219e-24;
    const double utime  = 1.0e10;
    const double ub     = 1.0e-5;

    // 1. Subluminal pure-B gyration (v_gas = 0 => E = 0): |u| and gamma must be conserved to roundoff.
    const Vec3<double> v0{180.0, 0.0, 90.0}; // |v0|/c = sqrt(0.36 + 0.09) = sqrt(0.45) < 1
    const Vec3<double> vgas_zero{0.0, 0.0, 0.0};
    const Vec3<double> B_z{0.0, 0.0, 2.0};
    const double mass = 1.5e-4;
    const double dt   = 1.0e-3;

    const PicMhdBorisStepOut sub = pic_mhd_boris_step(
        dt, mass, 0.05, 1.0, 1.0, v0, vgas_zero, B_z,
        1.0, c_code, c_cgs, 1.0, true, utime, ub, e_cgs, mp_cgs);

    CHECK(std::isfinite(sub.grav_accel_add[0]) && std::isfinite(sub.grav_accel_add[1]) && std::isfinite(sub.grav_accel_add[2]));
    CHECK(std::isfinite(sub.delta_momentum_code[0]) && std::isfinite(sub.delta_momentum_code[1]));
    // Along B_z with v_gas = 0, z-velocity and z-momentum impulse must vanish identically:
    CHECK_CLOSE(sub.grav_accel_add[2], 0.0, 1e-15);
    CHECK_CLOSE(sub.delta_momentum_code[2], 0.0, 1e-15);
    // Final speed reconstructed from v0 + dt * grav_accel_add must equal |v0| to machine roundoff:
    const Vec3<double> vf = v0 + sub.grav_accel_add * dt;
    CHECK_CLOSE(vf.norm(), v0.norm(), 1e-12 * v0.norm());
    // Grain_AccelTimeMin must be populated (< MAX_REAL_NUMBER and > 0):
    CHECK(sub.accel_time_min > 0.0 && sub.accel_time_min < 1.0e30);

    // 2. Superluminal input (e.g. |v| = 1.04 * a * reduced_C after a KDK chord half-kick):
    // Legacy 1/sqrt(1 - beta2) produced NaN; fixed kernel clamps cleanly with finite outputs.
    const Vec3<double> v_super{312.0, 20.0, 0.0};
    const PicMhdBorisStepOut sup = pic_mhd_boris_step(
        dt, mass, 0.05, 1.0, 1.0, v_super, vgas_zero, B_z,
        1.0, c_code, c_cgs, 1.0, true, utime, ub, e_cgs, mp_cgs);
    for (int k = 0; k < 3; ++k) {
        CHECK(std::isfinite(sup.grav_accel_add[k]));
        CHECK(std::isfinite(sup.delta_momentum_code[k]));
    }
    const Vec3<double> vf_sup = (v_super * (c_code / v_super.norm())) + sup.grav_accel_add * dt;
    CHECK(vf_sup.norm() <= c_code * (1.0 + 1e-12));
}

TEST_CASE("pic_mhd_boris_step is continuous across Vel == Gas_Velocity under RSOL < 1")
{
    const double c_code = 300.0;
    const double c_cgs  = 2.99792458e10;
    const double e_cgs  = 4.80320425e-10;
    const double mp_cgs = 1.6726219e-24;
    const double utime  = 1.0e10;
    const double ub     = 1.0e-5;
    const double rsol   = 0.1; // reduced_C = 30

    const Vec3<double> v_gas{3.0, 0.0, 0.0};
    const Vec3<double> v_cr_exact = v_gas;
    const Vec3<double> v_cr_eps{3.0 * (1.0 + 1.0e-12), 0.0, 0.0};
    const Vec3<double> B_z{0.0, 0.0, 1.5};

    // Without the old (vgas_mag > 0) dust-drag gate, evaluating at Vel == Gas_Velocity
    // matches the limit Vel -> Gas_Velocity continuously (no discontinuous zero jump).
    const PicMhdBorisStepOut at_zero_slip = pic_mhd_boris_step(
        1.0e-3, 1.0e-4, 0.05, 1.0, 1.0, v_cr_exact, v_gas, B_z,
        1.0, c_code, c_cgs, rsol, true, utime, ub, e_cgs, mp_cgs);
    const PicMhdBorisStepOut near_zero_slip = pic_mhd_boris_step(
        1.0e-3, 1.0e-4, 0.05, 1.0, 1.0, v_cr_eps, v_gas, B_z,
        1.0, c_code, c_cgs, rsol, true, utime, ub, e_cgs, mp_cgs);

    CHECK(std::fabs(at_zero_slip.grav_accel_add[1]) > 0.0);
    for (int k = 0; k < 3; ++k) {
        const double scale = DMAX(1.0, std::fabs(near_zero_slip.grav_accel_add[k]));
        CHECK_CLOSE(at_zero_slip.grav_accel_add[k], near_zero_slip.grav_accel_add[k], 1.0e-10 * scale);
    }
}

TEST_CASE("pic_mhd_shepard_bnorm reproduces constant magnetic field on disordered cell volumes")
{
    // Suppose 4 disordered meshless neighbors have volumes V_j and kernel weights wk_ij
    // whose unnormalized partition-of-unity sum sum_j V_j wk_ij = 0.83 != 1.0
    // (typical ~17% scatter near a shock or boundary), and carry constant intensive B0.
    const Vec3<double> B0{1.25, -0.75, 2.50};
    const double V[4]  = {0.18, 0.24, 0.15, 0.26};
    const double wk[4] = {1.10, 0.95, 1.20, 0.85};

    Vec3<double> accum_Gas_B{0.0, 0.0, 0.0};
    double accum_Gas_BWeight = 0.0;
    for (int j = 0; j < 4; ++j) {
        const Vec3<double> BPred_j = B0 * V[j]; // extensive B * V stored in CellP[j].BPred
        const double mj_wk_over_rhoj = V[j] * wk[j];
        accum_Gas_B += BPred_j * wk[j];
        accum_Gas_BWeight += mj_wk_over_rhoj;
    }

    // Unnormalized legacy gather (bnorm = 1) has an 18% error on a uniform B-field!
    CHECK(std::fabs(accum_Gas_B[2] - B0[2]) > 0.3);

    // Shepard-normalized gather reproduces B0 to machine precision:
    const double bnorm = pic_mhd_shepard_bnorm(accum_Gas_BWeight);
    const Vec3<double> B_interp = accum_Gas_B * bnorm;
    CHECK_CLOSE(B_interp[0], B0[0], 1e-15);
    CHECK_CLOSE(B_interp[1], B0[1], 1e-15);
    CHECK_CLOSE(B_interp[2], B0[2], 1e-15);
    CHECK_CLOSE(pic_mhd_shepard_bnorm(0.0), 0.0, 1e-15);
}

TEST_MAIN()
