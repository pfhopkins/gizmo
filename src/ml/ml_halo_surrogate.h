#ifndef GIZMO_ML_HALO_SURROGATE_H
#define GIZMO_ML_HALO_SURROGATE_H

/* Single-Source-of-Truth Device-Resident Curl-Free Softening-Halo Field Surrogate
 * (src/ml/ml_halo_surrogate.{h,cc}).
 *
 * Physics & Mathematical Construction:
 *  - Targets the 0.2*h_soft .. 4*h_soft softening-halo gap around dense stellar clusters
 *    (where L0=0.2h is too small, L1=0.4h hits the cubic-spline C^2 kink, and S1>=2h
 *    legitimately clump-vetoes cluster halos).
 *  - Parameterizes the scalar gravitational potential directly:
 *        Phi(x) = Phi_0 + sum_{b=0}^{9} sum_{m=0}^{15} c_{b,m} B_b(s(r)) Y_m(n_hat)
 *    with 10 uniform C^2 cubic B-splines (7 segments) in s = log(r / r_min) / log(r_max / r_min)
 *    and 16 real spherical harmonics (l = 0, 1, 2, 3) -> 160 linear parameters total.
 *  - Exact analytic derivatives:
 *        a(x) = -grad Phi(x)   (manifestly curl-free: curl a == 0 to machine precision)
 *        T(x) = -hess Phi(x)   (manifestly symmetric: T_ij == T_ji to machine precision)
 *  - Sparse evaluation: only 4 B-spline basis functions are active at any radius r,
 *    touching 64 coefficients (zero pole singularities).
 *  - 100% Kokkos device-resident fitting (160x160 normal equations + team-parallel SSOT Cholesky in
 *    persistent ml_device_arena.h buffers) and on-device holdout gating (cleanly refuses
 *    unresolved binaries/sub-clumps). */

#include <math.h>
#include <stdint.h>
#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

constexpr int ML_HALO_N_BASIS = 10; /* uniform C^2 cubic B-splines on [0, 1] (7 segments, full radial resolution) */
constexpr int ML_HALO_N_SEG   = ML_HALO_N_BASIS - 3; /* 7 */
constexpr int ML_HALO_N_HARM  = 16; /* real spherical harmonics l=0 (1) + l=1 (3) + l=2 (5) + l=3 (7) */
constexpr int ML_HALO_N_PARAM = ML_HALO_N_BASIS * ML_HALO_N_HARM; /* 160 */
constexpr int ML_HALO_N_ACT   = 4 * ML_HALO_N_HARM; /* 64 active basis entries per point */
constexpr int ML_HALO_N_PAIRS = (ML_HALO_N_ACT * (ML_HALO_N_ACT + 1)) / 2; /* 2080 lower-triangle pairs */

/* Device-callable POD surrogate for one cluster softening halo. */
struct MLHaloSurrogate
{
    double c[ML_HALO_N_PARAM]; /* flat [b * ML_HALO_N_HARM + m] coefficients */
    double ctr[3];             /* cluster center */
    double a0[3];              /* optional uniform background acceleration */
    double phi0;               /* constant potential offset */
    double r_min;              /* inner valid radius */
    double r_max;              /* outer valid radius */
    double inv_log_ratio;      /* 1.0 / log(r_max / r_min) */
    double holdout_a_med;      /* median relative force error on holdout set */
    double holdout_a_p95;      /* 95th-percentile relative force error on holdout set */
    double holdout_phi_med;    /* median relative potential error on holdout set */
    double v_com[3];            /* mass-weighted halo-group COM velocity */
    double j0[3][4];             /* Eulerian jerk coefficients: [1, dx, dy, dz] */
    int    jerk_valid;           /* 1 when j0 passed the holdout gate */
    int    valid;              /* 1 if holdout gate passed, 0 if refused */
    int    generation;

    /* Evaluate the 4 active uniform C^2 cubic B-splines and their 1st/2nd derivatives w.r.t. s in [0,1]. */
    KOKKOS_INLINE_FUNCTION
    static void eval_bspline_active(double s, int &b0, double w[4], double ws[4], double wss[4])
    {
        const double sc = (s < 0.0) ? 0.0 : ((s > 1.0) ? 1.0 : s);
        const double u = sc * (double)ML_HALO_N_SEG;
        int seg = (int)floor(u);
        if(seg < 0) {seg = 0;}
        if(seg >= ML_HALO_N_SEG) {seg = ML_HALO_N_SEG - 1;}
        b0 = seg;
        const double t = u - (double)seg;
        const double omt = 1.0 - t;
        const double t2 = t * t;
        const double t3 = t2 * t;

        w[0] = (omt * omt * omt) * (1.0 / 6.0);
        w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0);
        w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0);
        w[3] = t3 * (1.0 / 6.0);

        const double h1 = (double)ML_HALO_N_SEG;
        ws[0] = -0.5 * h1 * omt * omt;
        ws[1] =  0.5 * h1 * (3.0 * t2 - 4.0 * t);
        ws[2] =  0.5 * h1 * (-3.0 * t2 + 2.0 * t + 1.0);
        ws[3] =  0.5 * h1 * t2;

        const double h2 = h1 * h1;
        wss[0] = h2 * omt;
        wss[1] = h2 * (3.0 * t - 2.0);
        wss[2] = h2 * (-3.0 * t + 1.0);
        wss[3] = h2 * t;
    }

    /* Evaluate exact (Phi, a = -grad Phi, T = -hess Phi) at displacement dx = x - ctr.
     * Returns false if r is outside [r_min, r_max] or model is invalid. */
    KOKKOS_INLINE_FUNCTION
    bool eval_phi_a_T_dev(const double dx[3], double &phi_out, double a_out[3], double T_out[3][3]) const
    {
        if(!valid) {return false;}
        const double x = dx[0], y = dx[1], z = dx[2];
        const double r2 = x * x + y * y + z * z;
        const double r = sqrt(r2);
        if(!(r >= r_min && r <= r_max) || !(r > 1.0e-30)) {return false;}

        const double inv_r = 1.0 / r;
        const double inv_r2 = inv_r * inv_r;
        const double inv_r3 = inv_r2 * inv_r;
        const double inv_r4 = inv_r2 * inv_r2;
        const double inv_r5 = inv_r4 * inv_r;
        const double n[3] = {x * inv_r, y * inv_r, z * inv_r};

        const double alpha = inv_log_ratio;
        const double s = log(r / r_min) * alpha;
        int b0 = 0;
        double w[4], ws[4], wss[4];
        eval_bspline_active(s, b0, w, ws, wss);

        const double a_r = alpha * inv_r;
        const double a2_r2 = a_r * a_r;
        const double a_r2 = alpha * inv_r2;
        auto eval_radial_mode = [&](int m, double &fm, double &fr, double &frr) {
            double f0 = 0.0, fs = 0.0, fss = 0.0;
            for(int k = 0; k < 4; k++) {
                const double ck = c[(b0 + k) * ML_HALO_N_HARM + m];
                f0  += ck * w[k];
                fs  += ck * ws[k];
                fss += ck * wss[k];
            }
            fm  = f0;
            fr  = a_r * fs;
            frr = a2_r2 * fss - a_r2 * fs;
        };

        /* Homogeneous polynomial representation:
         *   Phi(x) = G_0(r) + sum_{m=1..3} G_m(r) p_m(x) + sum_{m=4..8} G_m(r) q_m(x)
         *            + sum_{m=9..15} G_m(r) h_m(x)
         * where G_m(r) = F_m(r) / r^l. */
        double f0m = 0.0, fr0 = 0.0, frr0 = 0.0;
        eval_radial_mode(0, f0m, fr0, frr0);
        double phi = f0m;
        double grad[3] = {fr0 * n[0], fr0 * n[1], fr0 * n[2]};
        double H[3][3];
        const double c0_nn = frr0 - fr0 * inv_r;
        const double c0_id = fr0 * inv_r;
        for(int i = 0; i < 3; i++) {
            for(int j = 0; j < 3; j++) {
                H[i][j] = c0_nn * n[i] * n[j] + ((i == j) ? c0_id : 0.0);
            }
        }

        /* l = 1 harmonics: p_1 = x, p_2 = y, p_3 = z */
        const double p1[3] = {x, y, z};
        for(int m = 0; m < 3; m++) {
            double fm = 0.0, fr = 0.0, frr = 0.0;
            eval_radial_mode(1 + m, fm, fr, frr);
            const double G   = fm * inv_r;
            const double Gr  = (r * fr - fm) * inv_r2;
            const double Grr = (r2 * frr - 2.0 * r * fr + 2.0 * fm) * inv_r3;
            const double pm  = p1[m];
            phi += G * pm;
            for(int i = 0; i < 3; i++) {
                grad[i] += Gr * pm * n[i] + ((i == m) ? G : 0.0);
            }
            const double cnn = (Grr - Gr * inv_r) * pm;
            const double cid = (Gr * inv_r) * pm;
            for(int i = 0; i < 3; i++) {
                const double dpi = (i == m) ? 1.0 : 0.0;
                for(int j = 0; j < 3; j++) {
                    const double dpj = (j == m) ? 1.0 : 0.0;
                    H[i][j] += cnn * n[i] * n[j] + ((i == j) ? cid : 0.0)
                             + Gr * (n[i] * dpj + n[j] * dpi);
                }
            }
        }

        /* l = 2 harmonics:
         *   m=4: xy,  m=5: yz,  m=6: zx,  m=7: x^2 - y^2,  m=8: 2z^2 - x^2 - y^2 */
        const double x2 = x * x, y2 = y * y, z2 = z * z;
        const double q[5] = {x * y, y * z, z * x, x2 - y2, 2.0 * z2 - x2 - y2};
        const double dq[5][3] = {
            { y,  x,  0.0},
            {0.0, z,  y  },
            { z,  0.0, x },
            { 2.0 * x, -2.0 * y, 0.0},
            {-2.0 * x, -2.0 * y, 4.0 * z}
        };
        const double Hq[5][3][3] = {
            {{0, 1, 0}, {1, 0, 0}, {0, 0, 0}},
            {{0, 0, 0}, {0, 0, 1}, {0, 1, 0}},
            {{0, 0, 1}, {0, 0, 0}, {1, 0, 0}},
            {{2, 0, 0}, {0,-2, 0}, {0, 0, 0}},
            {{-2,0, 0}, {0,-2, 0}, {0, 0, 4}}
        };
        for(int m = 0; m < 5; m++) {
            double fm = 0.0, fr = 0.0, frr = 0.0;
            eval_radial_mode(4 + m, fm, fr, frr);
            const double G   = fm * inv_r2;
            const double Gr  = (r * fr - 2.0 * fm) * inv_r3;
            const double Grr = (r2 * frr - 4.0 * r * fr + 6.0 * fm) * inv_r4;
            const double qm  = q[m];
            phi += G * qm;
            for(int i = 0; i < 3; i++) {
                grad[i] += Gr * qm * n[i] + G * dq[m][i];
            }
            const double cnn = (Grr - Gr * inv_r) * qm;
            const double cid = (Gr * inv_r) * qm;
            for(int i = 0; i < 3; i++) {
                for(int j = 0; j < 3; j++) {
                    H[i][j] += cnn * n[i] * n[j] + ((i == j) ? cid : 0.0)
                             + Gr * (n[i] * dq[m][j] + n[j] * dq[m][i])
                             + G * Hq[m][i][j];
                }
            }
        }

        /* l = 3 octupole real solid harmonics (trace-free homogeneous degree-3):
         *   m=9:  x^3 - 3xy^2          m=10: 3x^2y - y^3          m=11: z(x^2 - y^2)
         *   m=12: xyz                  m=13: x(4z^2 - x^2 - y^2)  m=14: y(4z^2 - x^2 - y^2)
         *   m=15: z(2z^2 - 3x^2 - 3y^2) */
        for(int m = 0; m < 7; m++) {
            double fm = 0.0, fr = 0.0, frr = 0.0;
            eval_radial_mode(9 + m, fm, fr, frr);
            const double G   = fm * inv_r3;
            const double Gr  = (r * fr - 3.0 * fm) * inv_r4;
            const double Grr = (r2 * frr - 6.0 * r * fr + 12.0 * fm) * inv_r5;
            double hm = 0.0, dh[3] = {0.0, 0.0, 0.0}, Hh[3][3] = {{0.0}};
            if(m == 0) {
                hm = x * (x2 - 3.0 * y2);
                dh[0] = 3.0 * (x2 - y2); dh[1] = -6.0 * x * y; dh[2] = 0.0;
                Hh[0][0] =  6.0 * x; Hh[0][1] = -6.0 * y; Hh[1][0] = -6.0 * y; Hh[1][1] = -6.0 * x;
            } else if(m == 1) {
                hm = y * (3.0 * x2 - y2);
                dh[0] = 6.0 * x * y; dh[1] = 3.0 * (x2 - y2); dh[2] = 0.0;
                Hh[0][0] =  6.0 * y; Hh[0][1] =  6.0 * x; Hh[1][0] =  6.0 * x; Hh[1][1] = -6.0 * y;
            } else if(m == 2) {
                hm = z * (x2 - y2);
                dh[0] = 2.0 * x * z; dh[1] = -2.0 * y * z; dh[2] = x2 - y2;
                Hh[0][0] =  2.0 * z; Hh[0][2] =  2.0 * x; Hh[2][0] =  2.0 * x;
                Hh[1][1] = -2.0 * z; Hh[1][2] = -2.0 * y; Hh[2][1] = -2.0 * y;
            } else if(m == 3) {
                hm = x * y * z;
                dh[0] = y * z; dh[1] = z * x; dh[2] = x * y;
                Hh[0][1] = z; Hh[1][0] = z; Hh[0][2] = y; Hh[2][0] = y; Hh[1][2] = x; Hh[2][1] = x;
            } else if(m == 4) {
                hm = x * (4.0 * z2 - x2 - y2);
                dh[0] = 4.0 * z2 - 3.0 * x2 - y2; dh[1] = -2.0 * x * y; dh[2] = 8.0 * x * z;
                Hh[0][0] = -6.0 * x; Hh[0][1] = -2.0 * y; Hh[1][0] = -2.0 * y;
                Hh[1][1] = -2.0 * x; Hh[0][2] =  8.0 * z; Hh[2][0] =  8.0 * z; Hh[2][2] = 8.0 * x;
            } else if(m == 5) {
                hm = y * (4.0 * z2 - x2 - y2);
                dh[0] = -2.0 * x * y; dh[1] = 4.0 * z2 - x2 - 3.0 * y2; dh[2] = 8.0 * y * z;
                Hh[0][0] = -2.0 * y; Hh[0][1] = -2.0 * x; Hh[1][0] = -2.0 * x;
                Hh[1][1] = -6.0 * y; Hh[1][2] =  8.0 * z; Hh[2][1] =  8.0 * z; Hh[2][2] = 8.0 * y;
            } else {
                hm = z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2);
                dh[0] = -6.0 * x * z; dh[1] = -6.0 * y * z; dh[2] = 6.0 * z2 - 3.0 * x2 - 3.0 * y2;
                Hh[0][0] = -6.0 * z; Hh[0][2] = -6.0 * x; Hh[2][0] = -6.0 * x;
                Hh[1][1] = -6.0 * z; Hh[1][2] = -6.0 * y; Hh[2][1] = -6.0 * y; Hh[2][2] = 12.0 * z;
            }
            phi += G * hm;
            for(int i = 0; i < 3; i++) {
                grad[i] += Gr * hm * n[i] + G * dh[i];
            }
            const double cnn = (Grr - Gr * inv_r) * hm;
            const double cid = (Gr * inv_r) * hm;
            for(int i = 0; i < 3; i++) {
                for(int j = 0; j < 3; j++) {
                    H[i][j] += cnn * n[i] * n[j] + ((i == j) ? cid : 0.0)
                             + Gr * (n[i] * dh[j] + n[j] * dh[i])
                             + G * Hh[i][j];
                }
            }
        }

        /* Optional uniform background acceleration a0 -> Phi_bg = -a0 . dx */
        phi_out = phi0 + phi - (a0[0] * x + a0[1] * y + a0[2] * z);
        for(int i = 0; i < 3; i++) {
            a_out[i] = -grad[i] + a0[i];
            for(int j = 0; j < 3; j++) {
                T_out[i][j] = -H[i][j];
            }
        }
        return true;
    }

    /* SSOT evaluation of the 64 active basis entries (4 active B-splines b0..b0+3 x 16 real harmonics)
     * for Phi and a = -grad Phi at displacement dx = x - ctr. Shared by ml_halo_surrogate.cc and ml_engine.cc. */
    KOKKOS_INLINE_FUNCTION
    static bool eval_basis_rows(const double dx[3], double r_min_in, double r_max_in, double inv_lr_in,
                                int &b0_out, double phi_row[ML_HALO_N_ACT],
                                double ax_row[ML_HALO_N_ACT], double ay_row[ML_HALO_N_ACT], double az_row[ML_HALO_N_ACT])
    {
        const double x = dx[0], y = dx[1], z = dx[2];
        const double x2 = x * x, y2 = y * y, z2 = z * z;
        const double r2 = x2 + y2 + z2;
        const double r = sqrt(r2);
        if(!(r >= r_min_in && r <= r_max_in) || !(r > 1.0e-30)) {return false;}

        const double inv_r = 1.0 / r;
        const double inv_r2 = inv_r * inv_r;
        const double inv_r3 = inv_r2 * inv_r;
        const double inv_r4 = inv_r2 * inv_r2;
        const double n[3] = {x * inv_r, y * inv_r, z * inv_r};

        const double s = log(r / r_min_in) * inv_lr_in;
        double w[4], ws[4], wss[4];
        eval_bspline_active(s, b0_out, w, ws, wss);
        const double a_r = inv_lr_in * inv_r;

        const double p1[3] = {x, y, z};
        const double q[5] = {x * y, y * z, z * x, x2 - y2, 2.0 * z2 - x2 - y2};
        const double dq[5][3] = {
            { y,  x,  0.0},
            {0.0, z,  y  },
            { z,  0.0, x },
            { 2.0 * x, -2.0 * y, 0.0},
            {-2.0 * x, -2.0 * y, 4.0 * z}
        };
        const double h3[7] = {
            x * (x2 - 3.0 * y2),
            y * (3.0 * x2 - y2),
            z * (x2 - y2),
            x * y * z,
            x * (4.0 * z2 - x2 - y2),
            y * (4.0 * z2 - x2 - y2),
            z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2)
        };
        const double dh3[7][3] = {
            { 3.0 * (x2 - y2),           -6.0 * x * y,                0.0                           },
            { 6.0 * x * y,                3.0 * (x2 - y2),            0.0                           },
            { 2.0 * x * z,               -2.0 * y * z,                x2 - y2                       },
            { y * z,                      z * x,                      x * y                         },
            { 4.0 * z2 - 3.0 * x2 - y2,  -2.0 * x * y,                8.0 * x * z                   },
            {-2.0 * x * y,                4.0 * z2 - x2 - 3.0 * y2,   8.0 * y * z                   },
            {-6.0 * x * z,               -6.0 * y * z,                6.0 * z2 - 3.0 * x2 - 3.0 * y2}
        };

        for(int k = 0; k < 4; k++) {
            const double fk = w[k];
            const double fr = a_r * ws[k];
            const int base = k * ML_HALO_N_HARM;

            phi_row[base + 0] = fk;
            ax_row[base + 0]  = -(fr * n[0]);
            ay_row[base + 0]  = -(fr * n[1]);
            az_row[base + 0]  = -(fr * n[2]);

            const double G1  = fk * inv_r;
            const double Gr1 = (r * fr - fk) * inv_r2;
            for(int m = 0; m < 3; m++) {
                const int idx = base + 1 + m;
                const double pm = p1[m];
                phi_row[idx] = G1 * pm;
                ax_row[idx]  = -(Gr1 * pm * n[0] + ((m == 0) ? G1 : 0.0));
                ay_row[idx]  = -(Gr1 * pm * n[1] + ((m == 1) ? G1 : 0.0));
                az_row[idx]  = -(Gr1 * pm * n[2] + ((m == 2) ? G1 : 0.0));
            }

            const double G2  = fk * inv_r2;
            const double Gr2 = (r * fr - 2.0 * fk) * inv_r3;
            for(int m = 0; m < 5; m++) {
                const int idx = base + 4 + m;
                const double qm = q[m];
                phi_row[idx] = G2 * qm;
                ax_row[idx]  = -(Gr2 * qm * n[0] + G2 * dq[m][0]);
                ay_row[idx]  = -(Gr2 * qm * n[1] + G2 * dq[m][1]);
                az_row[idx]  = -(Gr2 * qm * n[2] + G2 * dq[m][2]);
            }

            const double G3  = fk * inv_r3;
            const double Gr3 = (r * fr - 3.0 * fk) * inv_r4;
            for(int m = 0; m < 7; m++) {
                const int idx = base + 9 + m;
                const double hm = h3[m];
                phi_row[idx] = G3 * hm;
                ax_row[idx]  = -(Gr3 * hm * n[0] + G3 * dh3[m][0]);
                ay_row[idx]  = -(Gr3 * hm * n[1] + G3 * dh3[m][1]);
                az_row[idx]  = -(Gr3 * hm * n[2] + G3 * dh3[m][2]);
            }
        }
        return true;
    }
};

/* Sample record for device-resident fitting & holdout validation of MLHaloSurrogate */
struct MLHaloSample
{
    double dx[3];     /* displacement x - ctr */
    double phi;       /* exact potential Phi(x) */
    double a[3];      /* exact acceleration a(x) = -grad Phi(x) */
    double weight;    /* sample weight (default 1.0) */
};

/* Release persistent device scratch pools (call before Kokkos::finalize()). */
void ml_halo_surrogate_release_device_pools(void);

/* Fit MLHaloSurrogate on device from h_samples[0..n_fit-1] and validate on device against
 * h_samples[n_fit..n_fit+n_hold-1]. Sets out.valid = 1 iff holdout median/p95 relative force
 * error <= tol_a_med/tol_a_p95, potential error <= tol_phi_med (when fit_phi is true), tidal
 * Frobenius error <= tol_T_med (when h_hold_T_flat != nullptr), and all values are finite.
 * fail_code_out: 0 pass, 1 bad input, 2 Cholesky/conditioning, 3 holdout OOB/NaN,
 * 4 force tolerance, 5 potential tolerance, 6 tidal tolerance. */
bool ml_halo_surrogate_fit_and_validate(const MLHaloSample *h_samples, int n_fit, int n_hold,
                                        const double ctr[3], const double a0[3],
                                        double r_min, double r_max,
                                        double tol_a_med, double tol_a_p95,
                                        MLHaloSurrogate &out,
                                        bool fit_phi = true,
                                        double tol_phi_med = 0.05,
                                        const double *h_hold_T_flat = nullptr,
                                        double tol_T_med = 0.15,
                                        int *fail_code_out = nullptr);

/* Device-resident batch evaluation of MLHaloSurrogate for n_pts displacements.
 * h_phi_out and h_T_out_flat may be nullptr in builds that do not consume those fields. */
void ml_halo_surrogate_eval_batch_device(const MLHaloSurrogate &model,
                                         const double *h_dx_flat, int n_pts,
                                         double *h_phi_out, double *h_a_out_flat,
                                         double *h_T_out_flat, int *h_ok_out);

#endif /* GIZMO_ML_HALO_SURROGATE_H */
