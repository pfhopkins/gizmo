/* solids/pic_mhd_functions.h — Header-clean inline helpers for PIC_MHD
 * (Ji, Squire & Hopkins 2022, arXiv:2112.00752; Ji & Hopkins 2021, arXiv:2111.14704).
 *
 * Extracted from core/timestep_functions.h and solids/grain_drag.cc so that
 * host/device kernels share a single source of truth and standalone C++17 unit
 * tests (test/unit/test_pic_mhd_safety.cc) can exercise the exact production
 * functions directly. */

#pragma once

#include <cmath>
#include "../math_types/vec3.h"

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#ifndef DMAX
#define DMAX(a, b) ((a) > (b) ? (a) : (b))
#endif
#ifndef DMIN
#define DMIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MIN_REAL_NUMBER
#define MIN_REAL_NUMBER 1.0e-37
#endif
#ifndef MAX_REAL_NUMBER
#define MAX_REAL_NUMBER 1.0e+37
#endif

/* Safe Lorentz factor 1 / sqrt(max(1 - clamp(beta2, 0, 1), MIN_REAL_NUMBER)).
 * Prevents NaN when linear 3-velocity KDK half-kicks or timebin changes push
 * |v| >= a * reduced_C (matching the guard in core/timestep_functions.h). */
KOKKOS_INLINE_FUNCTION
double pic_mhd_safe_lorentz_gamma(double beta2)
{
    const double b2_clamped = DMAX(DMIN(beta2, 1.0), 0.0);
    return 1.0 / sqrt(DMAX(1.0 - b2_clamped, MIN_REAL_NUMBER));
}

/* Gyro-timestep limiter dt = 0.5 / |omega_gyro|.
 * Fixes two bugs in legacy timestep_functions.h:
 *   1. Missing fabs(charge_to_mass_ratio_dimensionless): negative species such
 *      as electrons (q/m = -1836.15) previously yielded dt_courant_pic < 0,
 *      collapsing dt_courant to a negative timestep.
 *   2. Missing B2 > 0 && q/m != 0 guard: B = 0 at startup (before density()
 *      populates Gas_B) or neutral test particles previously divided by zero
 *      (yielding -Inf for q/m < 0). */
KOKKOS_INLINE_FUNCTION
double pic_mhd_gyro_courant_dt(double dt_courant_in,
                               double charge_to_mass_ratio_dimensionless,
                               double B2_phys_code,
                               double beta2,
                               double lorentz_units)
{
    const double abs_qm = fabs(charge_to_mass_ratio_dimensionless);
    if(!(abs_qm > 0.0) || !(B2_phys_code > 0.0) || !(lorentz_units > 0.0)) {
        return dt_courant_in;
    }
    const double gamma_lorentz = pic_mhd_safe_lorentz_gamma(beta2);
    const double omega_gyro = (abs_qm / gamma_lorentz) * sqrt(B2_phys_code) * lorentz_units;
    if(!(omega_gyro > 0.0)) {
        return dt_courant_in;
    }
    const double dt_courant_pic = 0.5 / omega_gyro;
    return (dt_courant_pic < dt_courant_in) ? dt_courant_pic : dt_courant_in;
}

/* Shepard partition-of-unity normalization factor for extensive Gas_B gather:
 * CellP[j].BPred stores extensive B_j * V_j, so sum_j wk_ij * BPred_j equals
 * sum_j (m_j / rho_j) wk_ij * B_j. Dividing by Gas_BWeight = sum_j (m_j / rho_j) wk_ij
 * restores 0th-order consistency (exact constant-B reproduction on disordered
 * meshless gas cells and across density jumps). */
KOKKOS_INLINE_FUNCTION
double pic_mhd_shepard_bnorm(double gas_bweight)
{
    return (gas_bweight > 0.0) ? (1.0 / gas_bweight) : 0.0;
}

struct PicMhdBorisStepOut {
    Vec3<double> grav_accel_add;
    Vec3<double> delta_momentum_code;
    double accel_time_min;
};

/* Relativistic Boris push + back-reaction impulse + Lorentz acceleration timescale
 * for PIC_MHD macro-particles (grain_subtype >= 3).
 *
 * Fixes three bugs in legacy solids/grain_drag.cc:
 *   1. Removes the aerodynamic dust slip gate (vgas_mag > 0) so particles at
 *      Vel == Gas_Velocity are not discontinuously skipped when RSOL < 1.
 *   2. Uses pic_mhd_safe_lorentz_gamma(beta2_true_cr) instead of unguarded
 *      1 / sqrt(1 - beta2_true_cr), preventing superluminal NaN poisoning of
 *      both GravAccel and neighboring gas cells via Grain_DeltaMomentum.
 *   3. Populates accel_time_min (Grain_AccelTimeMin) from the relativistic
 *      gyro/Lorentz acceleration timescale instead of leaving MAX_REAL_NUMBER. */
KOKKOS_INLINE_FUNCTION
PicMhdBorisStepOut pic_mhd_boris_step(
    double dt_phys,
    double particle_mass,
    double particle_size_code,
    double cf_atime,
    double cf_a2inv,
    const Vec3<double>& vel_code,
    const Vec3<double>& gas_vel_code,
    const Vec3<double>& gas_B_code,
    double charge_to_mass_ratio_dimensionless,
    double c_light_code,
    double c_light_cgs,
    double rsol_factor,
    bool use_new_rsol_method,
    double unit_time_in_cgs,
    double unit_b_in_gauss,
    double electron_charge_cgs,
    double proton_mass_cgs)
{
    PicMhdBorisStepOut out{};
    out.grav_accel_add = {};
    out.delta_momentum_code = {};
    out.accel_time_min = MAX_REAL_NUMBER;

    if(!(dt_phys > 0.0) || !(c_light_code > 0.0) || !(rsol_factor > 0.0)) {
        return out;
    }

    const double reduced_C = rsol_factor * c_light_code;
    const double dt_cgs = dt_phys * unit_time_in_cgs;
    double lorentz_units = 1.0 / c_light_cgs;
    if(use_new_rsol_method) {
        lorentz_units *= rsol_factor;
    }

    Vec3<double> bhat = gas_B_code * cf_a2inv;
    double Bmag = bhat.norm_sq();
    if(Bmag > 0.0) {
        Bmag = sqrt(Bmag);
        bhat /= Bmag;
    } else {
        Bmag = 0.0;
        bhat = {};
    }

    const Vec3<double> beta_true_gas = gas_vel_code * (1.0 / (cf_atime * c_light_code));
    const double Bmag_cgs = Bmag * unit_b_in_gauss;
    const double qm_cgs = charge_to_mass_ratio_dimensionless * (electron_charge_cgs / proton_mass_cgs);
    const double omega_0_cgs = qm_cgs * Bmag_cgs * lorentz_units;
    const double efield_coeff = 0.5 * dt_cgs * omega_0_cgs;
    const Vec3<double> efield = cross(beta_true_gas, bhat) * (-1.0);

    const Vec3<double> beta_true_cr_0 = vel_code * (1.0 / (cf_atime * reduced_C));
    const double beta2_true_cr = beta_true_cr_0.norm_sq();
    const double gamma_0 = pic_mhd_safe_lorentz_gamma(beta2_true_cr);
    /* Clamp initial 3-beta direction consistently if |v| exceeded a * reduced_C */
    const Vec3<double> beta_0_clamped = (beta2_true_cr > 1.0)
        ? (beta_true_cr_0 * (1.0 / sqrt(beta2_true_cr)))
        : beta_true_cr_0;
    const Vec3<double> betagamma_0 = beta_0_clamped * gamma_0;

    const Vec3<double> betagamma_m = betagamma_0 + efield * efield_coeff;
    const double lorentz_coeff_tau = efield_coeff / sqrt(1.0 + betagamma_m.norm_sq());
    Vec3<double> beta_b_crosst = cross(betagamma_m, bhat);
    const Vec3<double> betagamma_t = betagamma_m + beta_b_crosst * lorentz_coeff_tau;
    beta_b_crosst = cross(betagamma_t, bhat);
    Vec3<double> betagamma_p = betagamma_m
        + beta_b_crosst * (2.0 * lorentz_coeff_tau / (1.0 + lorentz_coeff_tau * lorentz_coeff_tau));
    betagamma_p += efield * efield_coeff;

    const double gamma_f = sqrt(1.0 + betagamma_p.norm_sq());
    const Vec3<double> beta_true_cr_f = betagamma_p * (1.0 / gamma_f);

    for(int k = 0; k < 3; k++) {
        double delta_momentum = particle_mass * c_light_code * (betagamma_p[k] - betagamma_0[k]) * cf_atime;
        if(use_new_rsol_method) {
            delta_momentum /= rsol_factor;
        }
        out.delta_momentum_code[k] = delta_momentum;
        out.grav_accel_add[k] = (beta_true_cr_f[k] - beta_0_clamped[k]) * reduced_C / (dt_phys * cf_a2inv);
    }

    const double abs_omega_code = (fabs(omega_0_cgs) * unit_time_in_cgs) / gamma_0;
    if(abs_omega_code > 0.0) {
        const double t_gyro_half = 1.0 / (MIN_REAL_NUMBER + 0.5 * abs_omega_code);
        const double a_phys_mag = sqrt((beta_true_cr_f - beta_0_clamped).norm_sq()) * reduced_C / dt_phys;
        const double t_cross_acc = (particle_size_code > 0.0 && a_phys_mag > 0.0)
            ? sqrt((particle_size_code * cf_atime) / (MIN_REAL_NUMBER + a_phys_mag))
            : 0.0;
        out.accel_time_min = DMAX(t_gyro_half, t_cross_acc);
    }

    return out;
}
