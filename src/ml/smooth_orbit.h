/* Smooth-potential orbit propagator for collisionless particle groups.
 *
 * Evaluates a compact smooth scalar gravitational potential Phi(x - C(t)) and
 * integrates orbits from a post-kick anchor on a deterministic substep grid.
 * Header-only device-callable routines live here; fitting and MPI reductions
 * live in smooth_orbit.cc.
 */
#ifndef GIZMO_ML_SMOOTH_ORBIT_H
#define GIZMO_ML_SMOOTH_ORBIT_H

#include <math.h>
#include "../math_types/vec3.h"

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#define ML_SO_IN 4
#define ML_SO_H 24
#define ML_SO_NPARAMS (ML_SO_H * ML_SO_IN + ML_SO_H + ML_SO_H * ML_SO_H + ML_SO_H + ML_SO_H)

struct SmoothOrbitModel
{
    /* Network weights: 4 -> H -> H -> 1 with SiLU activations. */
    double W1[ML_SO_H][ML_SO_IN];
    double b1[ML_SO_H];
    double W2[ML_SO_H][ML_SO_H];
    double b2[ML_SO_H];
    double W3[ML_SO_H];
    double b3;

    /* Translating group frame and normalization scales for the active window. */
    double center_pos[3];
    double center_vel[3];
    double center_acc[3];
    double r_scale;
    double a_scale;
    double substep_dt;
    double max_speed_bound;
    long long ti_ref;
    long long substep_dti;
    unsigned int cohort_gen;
    int target_type;
    int group_timebin;
    int valid;
};

KOKKOS_INLINE_FUNCTION
double ml_so_sigmoid(double z)
{
    if(z >= 0.0) {
        const double e = exp(-z);
        return 1.0 / (1.0 + e);
    } else {
        const double e = exp(z);
        return e / (1.0 + e);
    }
}

/* Evaluate internal acceleration a_int = -grad Phi(rel_pos) from the smooth
 * scalar potential network. Pure per-particle arithmetic, no global state. */
KOKKOS_INLINE_FUNCTION
Vec3<double> ml_smooth_orbit_eval_accel(const SmoothOrbitModel &m, const Vec3<double> &rel_pos)
{
    const double inv_rs = 1.0 / m.r_scale;
    const double x0 = rel_pos[0] * inv_rs;
    const double x1 = rel_pos[1] * inv_rs;
    const double x2 = rel_pos[2] * inv_rs;
    const double r2 = x0 * x0 + x1 * x1 + x2 * x2 + 1.0e-4;
    const double r = sqrt(r2);
    const double inp[ML_SO_IN] = {x0, x1, x2, log(1.0 + r)};

    double z1[ML_SO_H], h1[ML_SO_H], ds1[ML_SO_H];
    for(int j = 0; j < ML_SO_H; j++) {
        double s = m.b1[j];
        for(int k = 0; k < ML_SO_IN; k++) {s += m.W1[j][k] * inp[k];}
        z1[j] = s;
        const double sig = ml_so_sigmoid(s);
        h1[j] = s * sig;
        ds1[j] = sig * (1.0 + s * (1.0 - sig));
    }

    double ds2[ML_SO_H];
    for(int i = 0; i < ML_SO_H; i++) {
        double s = m.b2[i];
        for(int j = 0; j < ML_SO_H; j++) {s += m.W2[i][j] * h1[j];}
        const double sig = ml_so_sigmoid(s);
        ds2[i] = sig * (1.0 + s * (1.0 - sig));
    }

    /* Backpropagate scalar Phi to the 4 network inputs: dPhi/dinp. */
    double g_z2[ML_SO_H];
    for(int i = 0; i < ML_SO_H; i++) {g_z2[i] = m.W3[i] * ds2[i];}

    double g_z1[ML_SO_H];
    for(int j = 0; j < ML_SO_H; j++) {
        double acc = 0.0;
        for(int i = 0; i < ML_SO_H; i++) {acc += m.W2[i][j] * g_z2[i];}
        g_z1[j] = acc * ds1[j];
    }

    double g_inp[ML_SO_IN] = {0.0, 0.0, 0.0, 0.0};
    for(int k = 0; k < ML_SO_IN; k++) {
        double acc = 0.0;
        for(int j = 0; j < ML_SO_H; j++) {acc += m.W1[j][k] * g_z1[j];}
        g_inp[k] = acc;
    }

    /* Chain rule through log(1 + sqrt(x^2 + 1e-4)): d(inp[3])/dx_d = x_d / (r * (1 + r)). */
    const double radial_fac = g_inp[3] / (r * (1.0 + r));
    const double scale = -m.a_scale;
    Vec3<double> a_out;
    a_out[0] = scale * (g_inp[0] + radial_fac * x0);
    a_out[1] = scale * (g_inp[1] + radial_fac * x1);
    a_out[2] = scale * (g_inp[2] + radial_fac * x2);
    return a_out;
}

/* Piecewise-linear cumulative drift/gravkick table factor over [ti0, ti1]. */
KOKKOS_INLINE_FUNCTION
double ml_so_table_factor(const double *table, long long ti0, long long ti1,
                          double log_tbegin, double log_tmax, double timebase_interval,
                          int table_len)
{
    if(!table || table_len <= 1 || !(log_tmax > log_tbegin)) {
        return (double)(ti1 - ti0) * timebase_interval;
    }
    const double inv_span = (double)table_len / (log_tmax - log_tbegin);
    const double u1 = ((double)ti0 * timebase_interval) * inv_span;
    const double u2 = ((double)ti1 * timebase_interval) * inv_span;
    auto eval_u = [&](double u) -> double {
        if(u <= 0.0) {return 0.0;}
        int idx = (int)u;
        if(idx >= table_len) {idx = table_len - 1;}
        if(idx <= 1) {return u * table[0];}
        return table[idx - 1] + (table[idx] - table[idx - 1]) * (u - (double)idx);
    };
    return eval_u(u2) - eval_u(u1);
}

/* Deterministic anchored orbit evaluation from (anchor_pos, anchor_vel) at
 * ti_anchor to ti_to. Integrates on a fixed substep grid tied to ti_anchor so
 * any intermediate read or snapshot yields the identical trajectory. Supports
 * both physical (comoving == 0) and cosmological canonical (comoving == 1)
 * coordinates via the exact GIZMO drift/gravkick tables. */
KOKKOS_INLINE_FUNCTION
void ml_smooth_orbit_evaluate(const Vec3<double> &anchor_pos, const Vec3<double> &anchor_vel,
                              long long ti_anchor, long long ti_to, double timebase_interval,
                              const double *drift_table, const double *gravkick_table,
                              double log_tbegin, double log_tmax, int comoving, int table_len,
                              const SmoothOrbitModel &m,
                              Vec3<double> &out_pos, Vec3<double> &out_vel)
{
    if(ti_to <= ti_anchor) {
        out_pos = anchor_pos;
        out_vel = anchor_vel;
        return;
    }

    const Vec3<double> c_vel{m.center_vel[0], m.center_vel[1], m.center_vel[2]};

    if(!comoving) {
        const double dt_total = (double)(ti_to - ti_anchor) * timebase_interval;
        const double dt_anchor_since_ref = (double)(ti_anchor - m.ti_ref) * timebase_interval;
        const Vec3<double> c_start{m.center_pos[0] + c_vel[0] * dt_anchor_since_ref,
                                   m.center_pos[1] + c_vel[1] * dt_anchor_since_ref,
                                   m.center_pos[2] + c_vel[2] * dt_anchor_since_ref};
        const Vec3<double> c_end = c_start + c_vel * dt_total;

        Vec3<double> rx = anchor_pos - c_start;
        Vec3<double> rv = anchor_vel - c_vel;

        const double h_nom = (m.substep_dt > 0.0) ? m.substep_dt : 0.003;
        const int n_full = (int)(dt_total / h_nom);
        const double rem = dt_total - (double)n_full * h_nom;

        Vec3<double> a = ml_smooth_orbit_eval_accel(m, rx);
        for(int s = 0; s < n_full; s++) {
            rv += a * (0.5 * h_nom);
            rx += rv * h_nom;
            a = ml_smooth_orbit_eval_accel(m, rx);
            rv += a * (0.5 * h_nom);
        }
        if(rem > 1.0e-14 * dt_total) {
            rv += a * (0.5 * rem);
            rx += rv * rem;
            a = ml_smooth_orbit_eval_accel(m, rx);
            rv += a * (0.5 * rem);
        }

        out_pos = c_end + rx;
        out_vel = c_vel + rv;
        return;
    }

    /* Cosmological canonical coordinates: dx = p * dD, dp = A * dK. */
    const double dD_since_ref = (ti_anchor > m.ti_ref)
        ? ml_so_table_factor(drift_table, m.ti_ref, ti_anchor, log_tbegin, log_tmax, timebase_interval, table_len)
        : 0.0;
    const double dD_total = ml_so_table_factor(drift_table, ti_anchor, ti_to, log_tbegin, log_tmax, timebase_interval, table_len);
    const Vec3<double> c_start{m.center_pos[0] + c_vel[0] * dD_since_ref,
                               m.center_pos[1] + c_vel[1] * dD_since_ref,
                               m.center_pos[2] + c_vel[2] * dD_since_ref};
    const Vec3<double> c_end = c_start + c_vel * dD_total;

    Vec3<double> rx = anchor_pos - c_start;
    Vec3<double> rv = anchor_vel - c_vel;

    const long long dti_sub = (m.substep_dti > 0) ? m.substep_dti : ((ti_to - ti_anchor + 15) / 16);
    long long ti_cur = ti_anchor;
    Vec3<double> a = ml_smooth_orbit_eval_accel(m, rx);
    while(ti_cur < ti_to) {
        long long ti_next = ti_cur + dti_sub;
        if(ti_next > ti_to) {ti_next = ti_to;}
        const double dD = ml_so_table_factor(drift_table, ti_cur, ti_next, log_tbegin, log_tmax, timebase_interval, table_len);
        const double dK = ml_so_table_factor(gravkick_table, ti_cur, ti_next, log_tbegin, log_tmax, timebase_interval, table_len);
        rv += a * (0.5 * dK);
        rx += rv * dD;
        a = ml_smooth_orbit_eval_accel(m, rx);
        rv += a * (0.5 * dK);
        ti_cur = ti_next;
    }

    out_pos = c_end + rx;
    out_vel = c_vel + rv;
}

#ifdef KOKKOS_VERSION
/* Device-callable exact second-order force-matching gradient accumulation for
 * one normalized sample into a flat gradient buffer via Kokkos::atomic_add. */
KOKKOS_INLINE_FUNCTION
void ml_so_accum_sample_grad_atomic(const SmoothOrbitModel &m, const double *rel_n,
                                    const double *tgt_n, double weight, double *grad_flat)
{
    const double x0 = rel_n[0], x1 = rel_n[1], x2 = rel_n[2];
    const double r2 = x0 * x0 + x1 * x1 + x2 * x2 + 1.0e-4;
    const double r = sqrt(r2);
    const double inp[ML_SO_IN] = {x0, x1, x2, log(1.0 + r)};
    const double c[3] = {x0 / (r * (1.0 + r)), x1 / (r * (1.0 + r)), x2 / (r * (1.0 + r))};

    double h1[ML_SO_H], ds1[ML_SO_H], dds1[ML_SO_H];
    for(int j = 0; j < ML_SO_H; j++) {
        double s = m.b1[j];
        for(int k = 0; k < ML_SO_IN; k++) {s += m.W1[j][k] * inp[k];}
        const double sig = ml_so_sigmoid(s);
        h1[j] = s * sig;
        ds1[j] = sig * (1.0 + s * (1.0 - sig));
        dds1[j] = sig * (1.0 - sig) * (2.0 + s * (1.0 - 2.0 * sig));
    }

    double ds2[ML_SO_H], dds2[ML_SO_H];
    for(int i = 0; i < ML_SO_H; i++) {
        double s = m.b2[i];
        for(int j = 0; j < ML_SO_H; j++) {s += m.W2[i][j] * h1[j];}
        const double sig = ml_so_sigmoid(s);
        ds2[i] = sig * (1.0 + s * (1.0 - sig));
        dds2[i] = sig * (1.0 - sig) * (2.0 + s * (1.0 - 2.0 * sig));
    }

    double g_z2[ML_SO_H], acc1[ML_SO_H], g_z1[ML_SO_H], g_inp[ML_SO_IN] = {0.0, 0.0, 0.0, 0.0};
    for(int i = 0; i < ML_SO_H; i++) {g_z2[i] = m.W3[i] * ds2[i];}
    for(int j = 0; j < ML_SO_H; j++) {
        double a = 0.0;
        for(int i = 0; i < ML_SO_H; i++) {a += m.W2[i][j] * g_z2[i];}
        acc1[j] = a;
        g_z1[j] = a * ds1[j];
    }
    for(int k = 0; k < ML_SO_IN; k++) {
        double a = 0.0;
        for(int j = 0; j < ML_SO_H; j++) {a += m.W1[j][k] * g_z1[j];}
        g_inp[k] = a;
    }

    double u[3];
    for(int d = 0; d < 3; d++) {
        const double ap = -(g_inp[d] + g_inp[3] * c[d]);
        u[d] = (2.0 * weight / 3.0) * (ap - tgt_n[d]);
    }

    const int off_W1 = 0;
    const int off_b1 = ML_SO_H * ML_SO_IN;
    const int off_W2 = off_b1 + ML_SO_H;
    const int off_b2 = off_W2 + ML_SO_H * ML_SO_H;
    const int off_W3 = off_b2 + ML_SO_H;

    const double bar_g_inp[ML_SO_IN] = {-u[0], -u[1], -u[2], -(u[0]*c[0] + u[1]*c[1] + u[2]*c[2])};
    double bar_acc1[ML_SO_H], bar_z1[ML_SO_H];
    for(int j = 0; j < ML_SO_H; j++) {
        double b = 0.0;
        for(int k = 0; k < ML_SO_IN; k++) {
            Kokkos::atomic_add(&grad_flat[off_W1 + j * ML_SO_IN + k], g_z1[j] * bar_g_inp[k]);
            b += m.W1[j][k] * bar_g_inp[k];
        }
        bar_acc1[j] = b * ds1[j];
        bar_z1[j] = b * acc1[j] * dds1[j];
    }

    double bar_z2[ML_SO_H];
    for(int i = 0; i < ML_SO_H; i++) {
        double b = 0.0;
        for(int j = 0; j < ML_SO_H; j++) {
            Kokkos::atomic_add(&grad_flat[off_W2 + i * ML_SO_H + j], g_z2[i] * bar_acc1[j]);
            b += m.W2[i][j] * bar_acc1[j];
        }
        Kokkos::atomic_add(&grad_flat[off_W3 + i], ds2[i] * b);
        bar_z2[i] = b * m.W3[i] * dds2[i];
        Kokkos::atomic_add(&grad_flat[off_b2 + i], bar_z2[i]);
    }

    for(int j = 0; j < ML_SO_H; j++) {
        double bh1 = 0.0;
        for(int i = 0; i < ML_SO_H; i++) {
            Kokkos::atomic_add(&grad_flat[off_W2 + i * ML_SO_H + j], bar_z2[i] * h1[j]);
            bh1 += m.W2[i][j] * bar_z2[i];
        }
        bar_z1[j] += bh1 * ds1[j];
        Kokkos::atomic_add(&grad_flat[off_b1 + j], bar_z1[j]);
        for(int k = 0; k < ML_SO_IN; k++) {
            Kokkos::atomic_add(&grad_flat[off_W1 + j * ML_SO_IN + k], bar_z1[j] * inp[k]);
        }
    }
}
#endif /* KOKKOS_VERSION */

#ifdef ML_SMOOTH_ORBIT
const SmoothOrbitModel *ml_smooth_orbit_host_model_ptr(void);
const SmoothOrbitModel *ml_smooth_orbit_device_model_ptr(void);
void ml_smooth_orbit_init(void);
void ml_smooth_orbit_finalize(void);
void ml_smooth_orbit_prepare_step(void);
void ml_smooth_orbit_capture_anchors(void);
void ml_smooth_orbit_drift_stale_members(void);
void ml_smooth_orbit_sync_group_momentum(void);
void ml_smooth_orbit_restart_buffer(void **ptr, size_t *nbytes);
void ml_smooth_orbit_post_restart(void);
int  ml_smooth_orbit_get_group_timebin(void);
int  ml_smooth_orbit_is_group_active(void);
#endif

#endif /* GIZMO_ML_SMOOTH_ORBIT_H */
