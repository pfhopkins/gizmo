/* analytic_gravity_point.h -- stateless pointwise analytic gravity evaluator.
 *
 * Mirrors every compiled external gravity branch in gravity/analytic_gravity.h
 * (without mutating global particle state; returns *excise_hit = true if a
 * particle enters a nuclear-zoom clipping/excision zone). Under BOX_SHEARING,
 * evaluates tidal/vertical terms only; Coriolis is composed separately via
 * core/boris_coriolis_helper.h. Zero ML dependencies.
 */
#pragma once

#include <cmath>
#include <cstdint>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#if !defined(SELFGRAVITY_OFF) || defined(GRAVITY_ANALYTIC) || \
    defined(STARFORGE_GMC_TURBINIT) || defined(STARFORGE_FILAMENT_TURBINIT) || \
    defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES) || \
    defined(BOX_SHEARING) || defined(GRAIN_RDI_TESTPROBLEM) || \
    defined(GRAVITY_ANALYTIC_HARMONIC) || defined(GRAVITY_ANALYTIC_3D_KEPLER) || \
    defined(GRAVITY_ANALYTIC_3D_CUSPQ)
#define GIZMO_ANY_GRAVITY_ACTIVE 1
#else
#define GIZMO_ANY_GRAVITY_ACTIVE 0
#endif

struct AnalyticGravPointCtx {
    double G             = 1.0;
    double BoxSize       = 0.0;
    double half_box[3]   = {0.0, 0.0, 0.0};
    double cf_atime      = 1.0;
    double cf_a2inv      = 1.0;
    double HubbleParam   = 1.0;
    double TotN_gas      = 0.0;
    double MeanGasMass   = 0.0;
    double VertGravStr   = 0.0;
    double DustToGas     = 0.0;
    double PressGradAcc  = 0.0;
    double VertGrainAcc  = 0.0;
    double VertGrainAng  = 0.0;
    double GrainSizeMax  = 0.0;
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    int    n_special     = 0;
    double special_pos[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM][3]{};
    double special_mass[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM]{};
    double special_msum  = 0.0;
#endif
};

KOKKOS_INLINE_FUNCTION
void eval_analytic_gravity_point(const AnalyticGravPointCtx &ctx,
                                 const double pos[3],
                                 const double anchor_pos[3],
                                 int ptype, double mass, double kernel_radius,
                                 double grain_size, int grain_subtype, uint64_t pid,
                                 double t_phys,
                                 double acc_out[3], bool *excise_hit_out)
{
    acc_out[0] = 0.0;
    acc_out[1] = 0.0;
    acc_out[2] = 0.0;
    if(excise_hit_out) {*excise_hit_out = false;}
    (void)ctx; (void)pos; (void)anchor_pos; (void)ptype; (void)mass;
    (void)kernel_radius; (void)grain_size; (void)grain_subtype; (void)pid; (void)t_phys;

#ifdef GRAVITY_ANALYTIC
#ifdef GRAVITY_TESTPROBLEM_RT
    if(pid != 0) {acc_out[1] = -0.5;}
#endif
#ifdef GRAVITY_TESTPROBLEM_KEPLERIAN
    {
        const double x00 = 4.0, y00 = 4.0;
        const double dx = pos[0] - x00, dy = pos[1] - y00;
        const double r2 = dx * dx + dy * dy;
        const double r = sqrt(r2);
        const double inv_r3 = (r > 0.0) ? (1.0 / (r2 * r)) : 0.0;
        if(r > 0.35 && r < 2.1) {
            acc_out[0] = -dx * inv_r3;
            acc_out[1] = -dy * inv_r3;
            acc_out[2] = 0.0;
        } else if(r <= 0.35 && r > 0.0) {
            const double f = -(r / 0.35) * (r / 0.35) + (0.35 - r) / 0.35;
            acc_out[0] = dx * f * inv_r3;
            acc_out[1] = dy * f * inv_r3;
            acc_out[2] = 0.0;
        } else if(r >= 2.1) {
            const double f = -(1.0 + (r - 2.1) / 0.1);
            acc_out[0] = dx * f * inv_r3;
            acc_out[1] = dy * f * inv_r3;
            acc_out[2] = 0.0;
        }
    }
#endif
#endif /* GRAVITY_ANALYTIC */

#ifdef STARFORGE_GMC_TURBINIT
    {
        const double d0 = pos[0] - 0.5 * ctx.BoxSize;
        const double d1 = pos[1] - 0.5 * ctx.BoxSize;
        const double d2 = pos[2] - 0.5 * ctx.BoxSize;
        const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
        const double r  = sqrt(r2);
        const double M  = 0.808 * ctx.TotN_gas * ctx.MeanGasMass;
        const double R  = ctx.BoxSize / 10.0;
        if(r > 0.0 && R > 0.0) {
            const double rr = r / R;
            const double m_in = (rr < 1.0) ? (M * rr * rr * rr) : M;
            const double m_out = (rr > 1.0) ? (3.0 * M * log(rr)) : 0.0;
            const double fac = -ctx.G * STARFORGE_GMC_TURBINIT * (m_in + m_out) / (r2 * r);
            acc_out[0] += d0 * fac;
            acc_out[1] += d1 * fac;
            acc_out[2] += d2 * fac;
        }
    }
#endif

#ifdef STARFORGE_FILAMENT_TURBINIT
    {
        const double d0 = pos[0] - 0.5 * ctx.BoxSize;
        const double d1 = pos[1] - 0.5 * ctx.BoxSize;
        const double d2 = pos[2] - 0.5 * ctx.BoxSize;
        const double r = sqrt(d1 * d1 + d2 * d2) + kernel_radius;
        const double R2 = STARFORGE_FILAMENT_RADIUS * STARFORGE_FILAMENT_RADIUS;
        const double lambda = r / STARFORGE_FILAMENT_RADIUS;
        const double num_sf = 2.0;
        const double rho_u = STARFORGE_FILAMENT_MASS / (R2 * STARFORGE_FILAMENT_LENGTH * M_PI);
        const double menc = STARFORGE_FILAMENT_MASS * (1.0 - 1.0 / sqrt(1.0 + lambda * lambda));
        const double cyl_rad = (r > 0.0) ? (2.0 * ctx.G / STARFORGE_FILAMENT_LENGTH * STARFORGE_FILAMENT_TURBINIT * num_sf * menc / r) : 0.0;
        const double dx = fabs(d0) + kernel_radius;
        const double dx1 = dx - 0.5 * STARFORGE_FILAMENT_LENGTH;
        const double dx2 = dx + 0.5 * STARFORGE_FILAMENT_LENGTH;
        double x_trunc = 1.0, x_expr = 0.0;
        if(dx1 > 0.0) {
            x_expr = STARFORGE_FILAMENT_LENGTH + sqrt(dx1 * dx1 + R2) - sqrt(dx2 * dx2 + R2);
            x_trunc = x_expr / (STARFORGE_FILAMENT_LENGTH + r - sqrt(STARFORGE_FILAMENT_LENGTH * STARFORGE_FILAMENT_LENGTH + R2));
        } else {
            const double s_in = STARFORGE_FILAMENT_LENGTH + dx1;
            x_expr = STARFORGE_FILAMENT_LENGTH + 2.0 * dx1 + sqrt(dx1 * dx1 + R2) - sqrt(s_in * s_in + R2);
        }
        if(dx > 0.0) {acc_out[0] += (-2.0) * M_PI * ctx.G * rho_u * STARFORGE_FILAMENT_TURBINIT * num_sf * x_expr * d0 / dx;}
        if(r > 0.0) {
            acc_out[1] += -cyl_rad * x_trunc * d1 / r;
            acc_out[2] += -cyl_rad * x_trunc * d2 / r;
        }
    }
#endif

#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES
    if(ctx.special_msum > 0.0) {
        for(int j = 0; j < ctx.n_special; j++) {
            const double d0 = (pos[0] - ctx.special_pos[j][0]) * ctx.cf_atime;
            const double d1 = (pos[1] - ctx.special_pos[j][1]) * ctx.cf_atime;
            const double d2 = (pos[2] - ctx.special_pos[j][2]) * ctx.cf_atime;
            const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
            const double r  = sqrt(r2);
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES <= 1)
            const double r_cut = 0.2 * ctx.HubbleParam;
            if(r > r_cut) {
                const double x = r / r_cut;
                const double tau = pow(ctx.cf_atime / 0.18437477681344028, -3.0);
                const double m0 = 0.19 * (pow(x, 1.15) - 1.0) / (1.0 + pow(x / 300.0, 0.8)) + (1.4e-8 * tau) * (x * x * x - 1.0);
                const double fac = -ctx.G * m0 / (r2 * r * ctx.cf_a2inv);
                acc_out[0] += d0 * fac;
                acc_out[1] += d1 * fac;
                acc_out[2] += d2 * fac;
                if(r > 2.0 * r_cut && excise_hit_out) {*excise_hit_out = true;}
            }
#else
            double r_cut = 0.1 / UNIT_LENGTH_IN_PC;
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 3)
            r_cut = 2.0e16 / UNIT_LENGTH_IN_PC;
#endif
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4)
            r_cut = 20.0 / UNIT_LENGTH_IN_PC;
#endif
            if(r > r_cut && excise_hit_out) {*excise_hit_out = true;}
            if(ptype != 3 && mass > 0.0 && r > 0.0) {
                const double rG = 2.0 * ctx.G * ctx.special_mass[j] / (C_LIGHT_CODE * C_LIGHT_CODE);
                const double fac0 = -ctx.G * ctx.special_mass[j] / (r2 * r * ctx.cf_a2inv);
                const double x = r / rG - 1.0;
                if(x > 0.0) {
                    const double fac = fac0 * (1.0 + 2.0 * x) / (x * x);
                    acc_out[0] += d0 * fac;
                    acc_out[1] += d1 * fac;
                    acc_out[2] += d2 * fac;
                }
            }
#endif
        }
    }
#endif

#ifdef BOX_SHEARING
    {
        const double omega2 = BOX_SHEARING_OMEGA_BOX_CENTER * BOX_SHEARING_OMEGA_BOX_CENTER;
        acc_out[0] += 2.0 * (pos[0] - ctx.half_box[0]) * BOX_SHEARING_Q * omega2;
#if (BOX_SHEARING == 4)
        acc_out[2] -= omega2 * (pos[2] - ctx.half_box[2]);
#endif
    }
#endif

#ifdef GRAIN_RDI_TESTPROBLEM
    if(pid > 0 && (ptype == 0 || ((1 << ptype) & (GRAIN_PTYPES)))) {
#if defined(BOX_SHEARING) && (BOX_SHEARING != 4)
        const double mu_g = ctx.VertGravStr / (1.0 + ctx.DustToGas);
        if(ptype == 0) {acc_out[GRAV_DIRECTION_RDI] += ctx.DustToGas * mu_g;}
        else           {acc_out[GRAV_DIRECTION_RDI] -= mu_g;}
#else
        acc_out[GRAV_DIRECTION_RDI] -= ctx.VertGravStr;
#if defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)
        if(ptype == 0 && excise_hit_out) {
            const double h_exp_max = 0.05 * 1.5 + 0.5 * (1.0 * ctx.VertGrainAcc * ctx.DustToGas) * t_phys * t_phys;
            if(pos[GRAV_DIRECTION_RDI] < h_exp_max) {*excise_hit_out = true;}
        }
#endif
#endif
#ifdef BOX_SHEARING
        if(ptype == 0) {acc_out[0] += ctx.PressGradAcc;}
#endif
        double acc = ctx.VertGrainAcc;
#ifdef RT_OPACITY_FROM_EXPLICIT_GRAINS
        acc = 0.0;
#endif
#ifdef GRAIN_RDI_TESTPROBLEM_ACCEL_DEPENDS_ON_SIZE
        if(grain_size > 0.0) {acc *= ctx.GrainSizeMax / grain_size;}
#endif
        if(((1 << ptype) & (GRAIN_PTYPES)) && grain_subtype <= 2) {
            acc_out[GRAV_DIRECTION_RDI] += acc * cos(ctx.VertGrainAng * M_PI / 180.0);
            acc_out[0]                  += acc * sin(ctx.VertGrainAng * M_PI / 180.0);
        }
    }
#endif

#ifdef GRAVITY_ANALYTIC_HARMONIC
    acc_out[0] += -(pos[0] - 0.5 * ctx.BoxSize);
#endif

#ifdef GRAVITY_ANALYTIC_3D_KEPLER
    {
        const double r2 = pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2];
        if(r2 > 1.0e-60) {
            const double fac = -1.0 / (r2 * sqrt(r2));
            acc_out[0] += pos[0] * fac;
            acc_out[1] += pos[1] * fac;
            acc_out[2] += pos[2] * fac;
        }
    }
#endif

#ifdef GRAVITY_ANALYTIC_3D_CUSPQ
    {
        constexpr double GM_BH   = 1.0;
        constexpr double EPS_BH2 = 1.0e-6;
        constexpr double GM_H    = 0.5;
        constexpr double A_H     = 0.25;
        constexpr double C_Q     = 0.5 * 0.05 * GM_BH;
        constexpr double R_Q2    = 2.5e-5;
        const double x = pos[0], y = pos[1], z = pos[2];
        const double r2 = x * x + y * y + z * z;
        const double r  = sqrt(r2 > 1.0e-60 ? r2 : 1.0e-60);
        const double s_bh   = r2 + EPS_BH2;
        const double inv_bh = 1.0 / sqrt(s_bh);
        const double fac_bh = -GM_BH * inv_bh / s_bh;
        const double rh     = r + A_H;
        const double fac_h  = -GM_H / (rh * rh * r);
        const double s_q     = r2 + R_Q2;
        const double inv_sq  = 1.0 / sqrt(s_q);
        const double inv_sq3 = inv_sq / s_q;
        const double inv_sq5 = inv_sq3 / s_q;
        const double q_val   = 2.0 * z * z - x * x - y * y;
        const double fac_rad = fac_bh + fac_h;
        acc_out[0] += fac_rad * x + C_Q * inv_sq5 * (3.0 * q_val * x + 2.0 * s_q * x);
        acc_out[1] += fac_rad * y + C_Q * inv_sq5 * (3.0 * q_val * y + 2.0 * s_q * y);
        acc_out[2] += fac_rad * z + C_Q * inv_sq5 * (3.0 * q_val * z - 4.0 * s_q * z);
    }
#endif
}
