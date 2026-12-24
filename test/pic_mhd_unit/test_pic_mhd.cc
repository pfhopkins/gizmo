/* Standalone unit test of the PIC_MHD particle pusher and its gyro-timestep limiter (src/solids/pic_mhd_functions.h:
   pic_mhd_boris_step, pic_mhd_gyro_courant_dt), against the equations of motion they discretise. No GIZMO build.

   What the module computes. A PIC particle of charge-to-mass ratio q/m (in e/m_p) carries the code velocity
   Vel = c_red * beta, c_red = rsol * c, and sees the field of the gas, B and E = -beta_gas x B (beta_gas = v_gas / c with
   the true c). With u = gamma * beta, bhat = B/|B| and e = E/|B| = -beta_gas x bhat, the equation of motion is
       du/dt = W * (e + (u / gamma) x bhat),     W = rsol * q |B| / (m c)   (signed; the factor rsol only with the "new
                                                                             RSOL method", which PIC_MHD always sets)
   (Ji, Squire & Hopkins 2022, arXiv:2112.00752, eq. 5: (c / c_red) du/dt = (v_cr - v_gas) x bhat / t_L, with the
   particle moving through the box at (c_red / c) v_cr, which is the stored Vel),
   and one step dt of the relativistic Boris scheme is, with eps = W dt / 2,
       um = u0 + eps e,   gm = sqrt(1 + um^2),   up = um turned about bhat by theta,  tan(theta/2) = eps / gm,
       uf = up + eps e                    (turned in the sense du/dphi = u x bhat, as the equation of motion demands),
   which is the same as the implicit midpoint equation
       (uf - u0) / dt = W * (e + (u0 + uf)/2 x bhat / gm).                                                         (EOM)
   The kernel returns the increment as an acceleration (the caller adds it to GravAccel and the ordinary kicks apply
   it), the momentum the particle gained (the caller takes it from the gas) and a Lorentz acceleration time. The driver
   here applies the kernel's own increment, Vel += grav_accel_add * dt, with a = 1 (no cosmological factors).

   Cases (the analytic statement each one checks):
     A  one step, gas at rest, any dt: |u| is unchanged and u turns about bhat by exactly theta = 2 atan(W dt / (2 gamma)),
        in the sense du/dphi = u x bhat for q > 0; for a slow particle this is the classical Boris rotation
     B  closed orbit (the field direction and u0 of entity's tests/kernels/pusher.cpp): gamma constant, u_n = u0 turned by
        n theta, the positions lie on a circle of radius r_L sqrt(1 + tan^2(theta/2)) about the analytic guiding centre,
        r_L = |u_perp| c_red / |W|, and the orbit closes after 2 pi / theta steps
     C  phase error and order: after one gyro-period T the phase lags the exact W T / gamma by N (2 t - 2 atan t),
        t = tan(theta/2) = W dt / (2 gamma), which lies in [(2/3) t^3 (1 - 3 t^2 / 5), (2/3) t^3]; halving dt divides it
        by 4 (1 + O(t^2)): second order
     D  E x B drift in a moving gas, slow particle: the velocity relative to the drift c_red * beta_gas,perp turns rigidly
        by 2 atan(W dt / 2) per step and its mean over a closed orbit is the drift; both charge signs, rsol = 1 and < 1
     E  E x B drift, relativistic: a particle on the drift is displaced in one step by the known defect of the Boris
        scheme, du = 2 eps (gm - g0) / (gm^2 + eps^2) * (eps beta_d + gm e), gm^2 = g0^2 + eps^2 beta_d^2, which is
        third order in dt and vanishes for gas at rest
     F  (EOM) holds for arbitrary states and step sizes; the returned momentum is m c (uf - u0) / rsol, has no component
        along B, and sums to zero over a closed orbit in gas at rest
     G  charge sign: (-q, B) and (q, -B) give the same step bit for bit; with B along z, q -> -q mirrors the orbit
        (v_y -> -v_y) bit for bit
     H  the gyro-timestep limiter returns min(dt_in, gamma / (2 |W|)), is even in q, and leaves dt_in alone for B = 0 or
        q = 0; a step of that size turns the particle by 2 atan(1/4), i.e. an orbit takes at least 12.8 steps
     I  the speed after a step is below c_red for any dt
     J  reduced speed of light: with Vel -> rsol Vel and dt -> dt / rsol the step is the same in beta (same orbit, same
        gyroradius, time stretched by 1/rsol) and the force on the gas, delta_momentum / dt, is unchanged; the old RSOL
        method is the new one at dt -> dt / rsol; the result does not depend on the unit system
     K  no field, no force: B = 0 or dt = 0 returns zero and no acceleration time; otherwise the acceleration time is
        max(2 gamma / |W|, sqrt(size / |a|))

   Tolerances. Every comparison of case A, B, D-F, H, J, K is against an exact property of the scheme, so its tolerance
   is a bound of the rounding error, in units of
       P(gamma) = (16 + 8 gamma^2) * DBL_EPSILON     per step, relative to the size of the compared quantity.
   16: the step is about 30 rounded operations on vectors of comparable size (two half kicks, two cross products, the
   normalisations, the increment and its application by the driver), each contributing at most DBL_EPSILON/2. 8 gamma^2:
   the kernel and the reference both form gamma = (1 - beta^2)^(-1/2) from a velocity that is itself rounded; d ln(gamma)
   / d ln(beta) = beta^2 gamma^2, so each rounding of beta or beta^2 (about 4 on either side) costs up to gamma^2
   DBL_EPSILON in u. Over n steps the bounds add, and an error of gamma changes the turning angle of all later steps, so
   the bound for step n of an orbit is n P (1 + n theta / 2) (positions: one more sum over n). Measured errors are far
   below these worst cases (they grow like sqrt(n)); a wrong sign, factor or power of gamma in the scheme gives errors
   of order theta^2 to 1. Case D compares with the non-relativistic limit and case C with the continuous solution; their
   tolerances are the analytic size of the difference and are derived at the case. Case G is exact (negation is exact in
   IEEE arithmetic). The bounds assume one rounding per operation: build with -ffp-contract=off.
   Pass/fail is the exit code; every row prints its largest error in units of its tolerance. */
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdint>

/* ---- includer contract that GIZMO supplies through allvars.h: the unit system (All.*), DMAX/DMIN, and constants.h for
   MIN_REAL_NUMBER, MAX_REAL_NUMBER, the cgs constants and the UNIT_* macros, so that the kernel is called with the
   same expressions as in solids/grain_drag.cc and core/timestep_functions.h ---- */
struct TestUnitSystem {double UnitMass_in_g, UnitVelocity_in_cm_per_s, UnitLength_in_cm, HubbleParam;};
static TestUnitSystem All = {1.989e33, 1.0e5, 3.085678e18, 1.0}; /* solar mass, km/s, pc */
#define DMAX(a,b) ((a) > (b) ? (a) : (b))
#define DMIN(a,b) ((a) < (b) ? (a) : (b))
#include "../../src/declarations/constants.h"
#include "../../src/solids/pic_mhd_functions.h"

typedef Vec3<double> V3;
static const double EPS = DBL_EPSILON;
static const double PI = 3.14159265358979323846;
static int g_fail = 0;

static double P(double gamma) {return (16. + 8. * gamma * gamma) * EPS;}

/* one row of output: the largest error of a case in units of its tolerance */
struct Row {
    const char *name; double worst = 0, worst_err = 0, worst_tol = 0; long n = 0; bool bad = false;
    explicit Row(const char *s) : name(s) {}
    void add(double err, double tol) {n++; if(!(err <= tol)) {bad = true;} double r = (tol > 0) ? err / tol : ((err > 0) ? HUGE_VAL : 0); if(!(r <= worst) || n == 1) {worst = r; worst_err = err; worst_tol = tol;}}
    void require(bool ok) {n++; if(!ok) {bad = true; worst = HUGE_VAL;}}
    void report() {printf("%-6s %-58s n=%-7ld max err/tol = %9.3e  (err %9.3e, tol %9.3e)\n", bad ? "FAILED" : "ok", name, n, worst, worst_err, worst_tol); if(bad) {g_fail++;}}
};

static double vnorm(const V3 &a) {return sqrt(a.norm_sq());}
static V3 unit(const V3 &a) {return a * (1. / vnorm(a));}
static V3 perp(const V3 &a, const V3 &bh) {return a - bh * dot(a, bh);}
/* a turned about bh by the angle phi in the sense da/dphi = a x bh (the sense in which a positive charge gyrates) */
static V3 turned(const V3 &a, const V3 &bh, double phi) {V3 ap = perp(a, bh); return (a - ap) + ap * cos(phi) + cross(ap, bh) * sin(phi);}

/* deterministic pseudo-random numbers (splitmix64) */
static uint64_t g_seed = 0x243F6A8885A308D3ull;
static double rnd() {uint64_t z = (g_seed += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= (z >> 31); return (double)(z >> 11) * (1. / 9007199254740992.);}
static double rnd_log(double lo, double hi) {return lo * pow(hi / lo, rnd());}
static V3 rnd_dir() {for(;;) {V3 a = {2 * rnd() - 1, 2 * rnd() - 1, 2 * rnd() - 1}; double n2 = a.norm_sq(); if(n2 > 0.01 && n2 < 1) {return a * (1. / sqrt(n2));}}}

/* the particle, the gas around it and the numerical parameters of one call */
struct Setup {
    double qm = 1, rsol = 1; bool new_rsol = true;
    V3 gas_vel = {}, gas_B = {};
    double mass = 1, size = 0;
    double c_red() const {return rsol * C_LIGHT_CODE;}
    /* the signed gyrofrequency W of a particle at rest, in code units: rsol q |B| / (m c) */
    double W() const {return qm * (ELECTRONCHARGE_CGS / PROTONMASS_CGS) * vnorm(gas_B) * UNIT_B_IN_GAUSS / C_LIGHT_CGS * (new_rsol ? rsol : 1.) * UNIT_TIME_IN_CGS;}
    /* set |B| along bh so that the gyrofrequency is W_target (code units) */
    void set_B(const V3 &bh, double W_target) {gas_B = unit(bh); double w1 = W(); gas_B = gas_B * (W_target / w1);}
    V3 bhat() const {return unit(gas_B);}
    V3 beta_gas() const {return gas_vel * (1. / C_LIGHT_CODE);}
    V3 efield() const {return cross(beta_gas(), bhat()) * (-1.);} /* E / |B| */
    V3 beta_drift() const {return perp(beta_gas(), bhat());}      /* E x B / B^2 */
    PicMhdBorisStepOut step(const V3 &vel, double dt) const /* the call of solids/grain_drag.cc, with a = 1 */
    {
        return pic_mhd_boris_step(dt, mass, size, 1., 1., vel, gas_vel, gas_B, qm, C_LIGHT_CODE, C_LIGHT_CGS, rsol, new_rsol,
                                  UNIT_TIME_IN_CGS, UNIT_B_IN_GAUSS, ELECTRONCHARGE_CGS, PROTONMASS_CGS);
    }
    V3 push(const V3 &vel, double dt) const {return vel + step(vel, dt).grav_accel_add * dt;} /* what the kicks do with it */
    V3 vel_of_u(const V3 &u) const {return u * (c_red() / sqrt(1. + u.norm_sq()));}
    V3 u_of_vel(const V3 &vel) const {V3 b = vel * (1. / c_red()); return b * (1. / sqrt(1. - b.norm_sq()));}
};


/* A: one step in gas at rest is a rotation of u about bhat by 2 atan(W dt / (2 gamma)), for any dt */
static void case_A()
{
    Row r1("A  one step: u turns by 2 atan(W dt / 2 gamma)"), r2("A  one step: gamma unchanged"), r3("A  slow particle: classical Boris angle 2 atan(W dt / 2)");
    for(int i = 0; i < 20000; i++) {
        Setup s; s.qm = (i % 2 ? -1 : 1) * rnd_log(0.1, 2000.); s.rsol = (i % 3 == 0) ? 1. : rnd_log(1e-3, 1.);
        s.set_B(rnd_dir(), 1.);
        V3 u0 = rnd_dir() * rnd_log(1e-4, 30.); double g0 = sqrt(1. + u0.norm_sq());
        V3 v0 = s.vel_of_u(u0); u0 = s.u_of_vel(v0);
        double dt = g0 * rnd_log(1e-3, 1e3) / fabs(s.W());
        V3 u1 = s.u_of_vel(s.push(v0, dt));
        double theta = 2. * atan(0.5 * s.W() * dt / g0);
        r1.add(vnorm(u1 - turned(u0, s.bhat(), theta)), P(g0) * vnorm(u0));
        r2.add(fabs(sqrt(1. + u1.norm_sq()) - g0), P(g0) * g0);
        if(vnorm(u0) < 1e-3) {
            /* v = u (1 - u^2/2 + ...) and gamma = 1 + u^2/2: the classical step differs by at most u^2 (1 + |theta|/2) |v| */
            V3 b0 = v0 * (1. / s.c_red()), b1 = s.push(v0, dt) * (1. / s.c_red());
            double theta_c = 2. * atan(0.5 * s.W() * dt), tol = (u0.norm_sq() * (1. + 0.5 * fabs(theta_c)) + 16. * EPS) * vnorm(b0);
            r3.add(vnorm(b1 - turned(b0, s.bhat(), theta_c)), tol);
        }
    }
    r1.report(); r2.report(); r3.report();
}


/* B: closed orbit. tan(theta/2) = tan(pi / NPER), so that the orbit closes after NPER steps */
static void case_B()
{
    const int NPER = 400, NORBIT = 5;
    for(int sign = 1; sign >= -1; sign -= 2) {
        Row r1(sign > 0 ? "B  orbit q>0: gamma constant" : "B  orbit q<0: gamma constant"), r2("B  orbit: u_n = u0 turned by n theta"), r3("B  orbit: positions on the circle r_L sqrt(1 + t^2)"),
            r4("B  orbit: closes after 2 pi / theta steps (u and x)");
        Setup s; s.qm = sign * 1.; s.rsol = 1.; s.set_B(V3{0.66, 0.55, 0.44}, 3.);
        V3 bh = s.bhat(), v0 = s.vel_of_u(V3{1., -2., 0.1}), u0 = s.u_of_vel(v0);
        double g0 = sqrt(1. + u0.norm_sq()), t = tan(PI / NPER), theta = sign * 2. * PI / NPER, dt = 2. * g0 * t / fabs(s.W());
        double rL = vnorm(perp(u0, bh)) * s.c_red() / fabs(s.W()), R = rL * sqrt(1. + t * t), vpar = dot(v0, bh), th = fabs(theta);
        V3 v = v0, x = {0.3, -0.2, 0.1}, x0 = x, centre = {};
        for(int n = 1; n <= NPER * NORBIT; n++) {
            v = s.push(v, dt); x += v * dt;
            if(n == 1) {
                /* the chord x0 -> x1 = v1 dt has its midpoint at the distance r_L from the centre, which lies in the
                   direction of the centripetal acceleration, sign(q) v x bhat */
                centre = x0 + perp(v, bh) * (0.5 * dt) + unit(cross(v, bh)) * (sign * rL);
            }
            V3 u = s.u_of_vel(v);
            double tol = n * P(g0) * (1. + 0.5 * n * th);
            r1.add(fabs(sqrt(1. + u.norm_sq()) - g0), n * P(g0) * g0);
            r2.add(vnorm(u - turned(u0, bh, n * theta)), tol * vnorm(u0));
            /* sum of the velocity errors times dt (v dt = theta R), plus the 16 or so rounded operations of the check itself */
            double tol_x = 0.5 * n * n * th * P(g0) * (1. + n * th / 3.) + 16. * EPS * (1. + vnorm(x0) / R);
            r3.add(fabs(vnorm(perp(x - centre, bh)) - R), tol_x * R);
            if(n % NPER == 0) {r4.add(vnorm(u - u0), tol * vnorm(u0)); r4.add(vnorm(x - x0 - bh * (vpar * n * dt)), tol_x * R + n * P(g0) * fabs(vpar) * dt);}
        }
        r1.report(); r2.report(); r3.report(); r4.report();
    }
}


/* C: phase after one gyro-period T = 2 pi gamma / |W| against the continuous solution, N steps of T/N.
   Boris turns by 2 atan(t) per step where the exact angle is 2 t, t = W dt / (2 gamma) = pi / N. The lag per step is
   2 t - 2 atan(t) = (2/3) t^3 - (2/5) t^5 + ..., an alternating series with decreasing terms for t < 1, so
       (2/3) t^3 (1 - 3 t^2 / 5) <= lag <= (2/3) t^3.
   Total lag e(N) = N * lag = (2/3) pi t^2 g(t) with g = 1 - 3 t^2 / 5 + ... in [1 - 0.6 t^2, 1] and decreasing, hence
       4 (1 - 0.6 t^2) <= e(N) / e(2N) <= 4.
   The measured phase carries a rounding error of at most N P(gamma); it enters the tolerances relative to e. */
static void case_C()
{
    Row r1("C  phase lag = N (2 t - 2 atan t), round-off"), r2("C  phase lag within its series bounds"), r3("C  second order: lag(N) / lag(2N) in [4 (1 - 0.6 t^2), 4]");
    Setup s; s.qm = -1836.15; s.rsol = 0.1; s.set_B(V3{0.66, 0.55, 0.44}, -2.); /* an electron */
    V3 bh = s.bhat(), v0 = s.vel_of_u(V3{1., -2., 0.1}), u0 = s.u_of_vel(v0);
    double g0 = sqrt(1. + u0.norm_sq()), T = 2. * PI * g0 / fabs(s.W()), lag_prev = 0, round_prev = 0;
    for(int N = 8; N <= 512; N *= 2) {
        double dt = T / N, t = PI / N, phase = 0; V3 u = u0;
        V3 v = v0;
        for(int n = 0; n < N; n++) {
            v = s.push(v, dt); V3 un = s.u_of_vel(v);
            phase += atan2(dot(cross(u, un), bh), dot(perp(u, bh), perp(un, bh))); u = un; /* q < 0: du/dphi = -u x bhat */
        }
        double lag = 2. * PI - phase, round = N * P(g0);
        r1.add(fabs(lag - N * (2. * t - 2. * atan(t))), round);
        double hi = N * (2. / 3.) * t * t * t, lo = hi * (1. - 0.6 * t * t);
        r2.require(lag >= lo - round && lag <= hi + round);
        if(lag_prev > 0) {
            double ratio = lag_prev / lag, t_prev = 2. * t, slack = 4. * (round_prev / lag_prev + round / lag);
            r3.require(ratio >= 4. * (1. - 0.6 * t_prev * t_prev) - slack && ratio <= 4. + slack);
            printf("       N = %4d -> %4d: lag ratio %.9f (4 for second order)\n", N / 2, N, ratio);
        }
        lag_prev = lag; round_prev = round;
    }
    r1.report(); r2.report(); r3.report();
}


/* D: E x B drift, slow particle and slow gas. Without the relativistic terms (gamma = 1, u = beta) the step is, in the
   plane normal to bhat and with w = beta - beta_d: um = w + beta_d + eps e is turned by theta_c = 2 atan(eps) and
   eps e is added again; since e = -beta_d x bhat the drift part returns to beta_d exactly, and w is turned by theta_c.
   So beta_n = beta_d + w_par + (w_perp turned by n theta_c), and the mean over a closed orbit is beta_d + w_par.
   The kernel is relativistic; with b = |beta| + |beta_d| (1 + |eps|), a bound for |u0|, |um|, |uf|, it differs per step
   by |u - beta| <= b^3/2 at either end and by the angle theta_c (gm - 1) <= theta_c b^2 / 2 acting on |um| <= b, and
   only the angle adds up over the steps: the tolerance at step n is (1 + n |theta_c| / 2) b^3 plus round-off. */
static void case_D()
{
    const int NPER = 64;
    Row r1("D  E x B: velocity turns rigidly about the drift"), r2("D  E x B: orbit mean = c_red * beta_gas,perp (+ v_par)");
    const double rsols[] = {1., 0.01};
    for(int sign = 1; sign >= -1; sign -= 2) for(double rsol : rsols) for(int trial = 0; trial < 20; trial++) {
        Setup s; s.qm = sign * rnd_log(0.5, 2000.); s.rsol = rsol; s.set_B(rnd_dir(), 1.);
        s.gas_vel = rnd_dir() * rnd_log(1., 100.);  /* 1 to 100 km/s: beta_gas of 3e-6 to 3e-4 */
        V3 bh = s.bhat(), bd = s.beta_drift(), w0 = rnd_dir() * rnd_log(1e-6, 1e-3), beta0 = bd + w0;
        double eps = sign * tan(PI / NPER), dt = 2. * fabs(eps) / fabs(s.W()), theta_c = 2. * atan(eps);
        double b = vnorm(beta0) + vnorm(bd) * (1. + fabs(eps)) + vnorm(w0), b3 = b * b * b;
        V3 v = beta0 * s.c_red(), mean = {};
        for(int n = 1; n <= 3 * NPER; n++) {
            v = s.push(v, dt); V3 beta = v * (1. / s.c_red());
            double tol = (1. + 0.5 * n * fabs(theta_c)) * b3 + n * 16. * EPS * b;
            r1.add(vnorm(beta - bd - turned(w0, bh, n * theta_c)), tol);
            mean += beta * (1. / NPER);
            if(n % NPER == 0) {
                r2.add(vnorm(mean - bd - bh * dot(w0, bh)), tol);
                /* the same in code velocities: the guiding centre moves with rsol * v_gas,perp */
                r2.add(vnorm(mean * s.c_red() - perp(s.gas_vel, bh) * s.rsol - bh * (dot(w0, bh) * s.c_red())), tol * s.c_red());
                mean = {};
            }
        }
    }
    r1.report(); r2.report();
}


/* E: a relativistic particle on the E x B drift (plus any velocity along B). In the plane normal to bhat, as complex
   numbers with the real axis along beta_d (d = |beta_d|) and u x bhat = -i u: e = i d, u0 = g0 d, um = d (g0 + i eps),
   gm^2 = 1 + u_par^2 + d^2 (g0^2 + eps^2) = g0^2 + eps^2 d^2, the rotation is the factor (gm - i eps) / (gm + i eps), and
       uf - u0 = d [ (g0 + i eps)(gm - i eps)/(gm + i eps) - (g0 - i eps) ] = 2 i eps d (gm - g0) / (gm + i eps)
               = 2 eps (gm - g0) / (gm^2 + eps^2) * (eps beta_d + gm e).
   The exact solution stays on the drift; the scheme leaves it by this amount, 2 eps^3 d^3 / (gm + g0) / sqrt(gm^2 + eps^2)
   in magnitude: third order per step, and proportional to beta_gas^3. */
static void case_E()
{
    Row r1("E  relativistic drift: one-step defect of the scheme"), r2("E  drift held to 2 eps^3 d^3 / ((gm+g0) sqrt(gm^2+eps^2))");
    for(int i = 0; i < 20000; i++) {
        Setup s; s.qm = (i % 2 ? -1 : 1) * rnd_log(0.5, 2000.); s.rsol = (i % 3 == 0) ? 1. : rnd_log(1e-3, 1.); s.set_B(rnd_dir(), 1.);
        V3 bh = s.bhat();
        s.gas_vel = rnd_dir() * (rnd_log(1e-4, 0.6) * C_LIGHT_CODE);
        V3 bd = s.beta_drift(), e = s.efield(), beta0 = bd + bh * ((2 * rnd() - 1) * 0.7);
        V3 v0 = beta0 * s.c_red(), u0 = s.u_of_vel(v0);
        double g0 = sqrt(1. + u0.norm_sq()), eps = 0.5 * s.W() * rnd_log(1e-3, 1e3) / fabs(s.W()), dt = 2. * eps / s.W();
        double d = vnorm(bd), gm = sqrt(g0 * g0 + eps * eps * d * d), dg = eps * eps * d * d / (gm + g0);
        V3 du = (bd * eps + e * gm) * (2. * eps * dg / (gm * gm + eps * eps));
        V3 u1 = s.u_of_vel(s.push(v0, dt));
        double gmax = DMAX(g0, sqrt(1. + u1.norm_sq())), scale = vnorm(u0) + fabs(eps) * d;
        r1.add(vnorm(u1 - u0 - du), P(gmax) * scale);
        r2.add(fabs(vnorm(u1 - u0) - 2. * fabs(eps * eps * eps) * d * d * d / ((gm + g0) * sqrt(gm * gm + eps * eps))), P(gmax) * scale);
    }
    r1.report(); r2.report();
}


/* F: the discrete equation of motion and the momentum handed to the gas, for arbitrary states */
static void case_F()
{
    Row r1("F  (uf - u0)/dt = W (e + (u0+uf)/2 x bhat / gm)"), r2("F  delta_momentum = m c (uf - u0) / rsol"), r3("F  delta_momentum has no component along B"),
        r4("F  delta_momentum sums to zero over a closed orbit");
    for(int i = 0; i < 20000; i++) {
        Setup s; s.qm = (i % 2 ? -1 : 1) * rnd_log(0.5, 2000.); s.rsol = (i % 3 == 0) ? 1. : rnd_log(1e-3, 1.); s.new_rsol = (i % 5 != 0);
        s.mass = rnd_log(1e-6, 1e3); s.set_B(rnd_dir(), 1.);
        s.gas_vel = rnd_dir() * (rnd_log(1e-6, 0.5) * C_LIGHT_CODE);
        V3 bh = s.bhat(), e = s.efield(), v0 = s.vel_of_u(rnd_dir() * rnd_log(1e-4, 30.)), u0 = s.u_of_vel(v0);
        double eps = 0.5 * rnd_log(1e-3, 1e2) * (s.W() / fabs(s.W())), dt = 2. * eps / s.W();
        PicMhdBorisStepOut out = s.step(v0, dt);
        V3 u1 = s.u_of_vel(v0 + out.grav_accel_add * dt), um = u0 + e * eps;
        double gm = sqrt(1. + um.norm_sq()), gmax = DMAX(sqrt(1. + u0.norm_sq()), sqrt(1. + u1.norm_sq())), scale = vnorm(u0) + vnorm(u1) + fabs(eps) * vnorm(e);
        V3 rhs = (e + cross((u0 + u1) * 0.5, bh) * (1. / gm)) * (2. * eps);
        r1.add(vnorm(u1 - u0 - rhs), P(gmax) * scale * (1. + fabs(eps) / gm));
        double pfac = s.mass * C_LIGHT_CODE / (s.new_rsol ? s.rsol : 1.);
        r2.add(vnorm(out.delta_momentum_code - (u1 - u0) * pfac), P(gmax) * scale * pfac);
        r3.add(fabs(dot(out.delta_momentum_code, bh)), 16. * EPS * scale * pfac);
    }
    {
        const int NPER = 100;
        Setup s; s.qm = 1.; s.rsol = 0.1; s.mass = 2.5; s.set_B(V3{0.66, 0.55, 0.44}, 1.);
        V3 v = s.vel_of_u(V3{1., -2., 0.1}), sum = {}; double g0 = sqrt(1. + s.u_of_vel(v).norm_sq()), dt = 2. * g0 * tan(PI / NPER) / s.W();
        double pscale = s.mass * C_LIGHT_CODE / s.rsol * sqrt(g0 * g0 - 1.);
        for(int n = 1; n <= NPER; n++) {PicMhdBorisStepOut out = s.step(v, dt); sum += out.delta_momentum_code; v += out.grav_accel_add * dt;}
        r4.add(vnorm(sum), NPER * P(g0) * (1. + PI) * pscale);
    }
    r1.report(); r2.report(); r3.report(); r4.report();
}


/* G: charge sign. The force q (E + v x B) with E = -v_gas x B is unchanged under (q, B) -> (-q, -B), and every operation
   of the step changes at most its sign, which is exact. With B along z and gas at rest, q -> -q is the mirror y -> -y. */
static void case_G()
{
    Row r1("G  (-q, B) and (q, -B): identical step, bit for bit"), r2("G  q -> -q mirrors the orbit (B along z), bit for bit");
    for(int i = 0; i < 5000; i++) {
        Setup s; s.qm = rnd_log(0.5, 2000.); s.rsol = rnd_log(1e-3, 1.); s.mass = 1.7; s.size = 0.3; s.set_B(rnd_dir(), 1.);
        s.gas_vel = rnd_dir() * (rnd_log(1e-6, 0.5) * C_LIGHT_CODE);
        V3 v0 = s.vel_of_u(rnd_dir() * rnd_log(1e-4, 30.)); double dt = rnd_log(1e-3, 1e2);
        Setup a = s, b = s; a.qm = -s.qm; b.gas_B = s.gas_B * (-1.);
        PicMhdBorisStepOut oa = a.step(v0, dt), ob = b.step(v0, dt);
        bool same = (oa.accel_time_min == ob.accel_time_min);
        for(int k = 0; k < 3; k++) {same = same && (oa.grav_accel_add[k] == ob.grav_accel_add[k]) && (oa.delta_momentum_code[k] == ob.delta_momentum_code[k]);}
        r1.require(same);
    }
    {
        Setup p; p.qm = 1.; p.set_B(V3{0., 0., 1.}, 1.); Setup m = p; m.qm = -1.;
        V3 vp = p.vel_of_u(V3{1., -2., 0.1}), vm = {vp[0], -vp[1], vp[2]};
        for(int n = 0; n < 1000; n++) {vp = p.push(vp, 0.37); vm = m.push(vm, 0.37); r2.require(vp[0] == vm[0] && vp[1] == -vm[1] && vp[2] == vm[2]);}
    }
    r1.report(); r2.report();
}


/* H: the gyro-timestep limiter, called as in core/timestep_functions.h. The gyrofrequency of the particle is |W| / gamma,
   and the limiter asks for (|W| / gamma) dt <= 1/2, so a step at the limit turns the particle by 2 atan(1/4). */
static void case_H()
{
    Row r1("H  gyro dt = min(dt_in, gamma / (2 |W|))"), r2("H  gyro dt: even in q, positive, dt_in if B = 0 or q = 0"), r3("H  a step of the gyro dt turns by 2 atan(1/4)");
    for(int i = 0; i < 5000; i++) {
        Setup s; s.qm = (i % 2 ? -1 : 1) * rnd_log(0.5, 2000.); s.rsol = (i % 3 == 0) ? 1. : rnd_log(1e-3, 1.); s.set_B(rnd_dir(), rnd_log(1e-3, 1e3));
        V3 bh = s.bhat(), v0 = s.vel_of_u(rnd_dir() * rnd_log(1e-4, 30.)), u0 = s.u_of_vel(v0); double g0 = sqrt(1. + u0.norm_sq());
        double lorentz_units = UNIT_B_IN_GAUSS * UNIT_VEL_IN_CGS * (ELECTRONCHARGE_CGS / (PROTONMASS_CGS * C_LIGHT_CGS)) / (UNIT_VEL_IN_CGS / UNIT_TIME_IN_CGS);
        lorentz_units *= s.rsol;
        double B2 = s.gas_B.norm_sq(), beta2 = (v0 * (1.0 / s.c_red())).norm_sq(), dt_in = g0 / fabs(s.W()) * rnd_log(1e-2, 1e2);
        double dt = pic_mhd_gyro_courant_dt(dt_in, s.qm, B2, beta2, lorentz_units), expect = DMIN(dt_in, 0.5 * g0 / fabs(s.W()));
        r1.add(fabs(dt - expect), P(g0) * expect);
        r2.require(dt > 0 && dt <= dt_in && dt == pic_mhd_gyro_courant_dt(dt_in, -s.qm, B2, beta2, lorentz_units));
        r2.require(pic_mhd_gyro_courant_dt(dt_in, s.qm, 0., beta2, lorentz_units) == dt_in && pic_mhd_gyro_courant_dt(dt_in, 0., B2, beta2, lorentz_units) == dt_in);
        double dt_gyro = pic_mhd_gyro_courant_dt(MAX_REAL_NUMBER, s.qm, B2, beta2, lorentz_units);
        V3 u1 = s.u_of_vel(s.push(v0, dt_gyro));
        double turn = atan2(vnorm(cross(perp(u0, bh), perp(u1, bh))), dot(perp(u0, bh), perp(u1, bh)));
        r3.add(fabs(turn - 2. * atan(0.25)), 2. * P(g0) * vnorm(u0) / vnorm(perp(u0, bh)));
    }
    r1.report(); r2.report(); r3.report();
}


/* I: |beta_f| = |uf| / sqrt(1 + uf^2) < 1 for any uf. In floating point the quotient is at most 1 and the increment
   passes through (beta_f - beta_0) * c_red / dt * dt and the sum with Vel, four roundings: the speed is at most
   c_red (1 + 4 DBL_EPSILON), and strictly below c_red where 1 - |beta_f| ~ 1 / (2 gamma_f^2) exceeds that (gamma_f < 1e6). */
static void case_I()
{
    Row r1("I  speed after a step <= c_red, any dt"), r2("I  speed after a step < c_red (gamma_f < 1e6)");
    for(int i = 0; i < 50000; i++) {
        Setup s; s.qm = (i % 2 ? -1 : 1) * rnd_log(0.5, 2000.); s.rsol = (i % 3 == 0) ? 1. : rnd_log(1e-3, 1.); s.new_rsol = (i % 5 != 0); s.set_B(rnd_dir(), 1.);
        s.gas_vel = rnd_dir() * (rnd_log(1e-6, 0.9) * C_LIGHT_CODE);
        V3 u0 = rnd_dir() * rnd_log(1e-4, 1e3), v0 = s.vel_of_u(u0), e = s.efield();
        double eps = 0.5 * rnd_log(1e-8, 1e8), dt = 2. * eps / fabs(s.W());
        double speed = vnorm(s.push(v0, dt)) / s.c_red();
        r1.add(speed - 1., 4. * EPS);
        if(vnorm(u0) + 2. * eps * vnorm(e) < 1e6) {r2.require(speed < 1.);}
    }
    r1.report(); r2.report();
}


/* J: reduced speed of light and units. The step depends on the velocity only through beta = Vel / c_red and on dt only
   through W dt, with W proportional to rsol (new method): the map (Vel, dt) -> (rsol Vel, dt / rsol) leaves it unchanged
   in beta. Lengths Vel * dt are then unchanged too (same gyroradius), and the impulse per time is the unreduced force. */
static void case_J()
{
    Row r1("J  rsol: same step in beta at dt / rsol"), r2("J  rsol: force on the gas delta_momentum / dt unchanged"), r3("J  old RSOL method = new method at dt / rsol"),
        r4("J  independent of the unit system");
    const TestUnitSystem units0 = All;
    for(int i = 0; i < 5000; i++) {
        Setup s; s.qm = (i % 2 ? -1 : 1) * rnd_log(0.5, 2000.); s.rsol = 1.; s.mass = rnd_log(1e-3, 1e3); s.set_B(rnd_dir(), 1.);
        s.gas_vel = rnd_dir() * (rnd_log(1e-6, 0.5) * C_LIGHT_CODE);
        V3 beta0 = rnd_dir() * rnd_log(1e-4, 30.); beta0 = beta0 * (1. / sqrt(1. + beta0.norm_sq()));
        double dt = rnd_log(1e-3, 1e2), g0 = 1. / sqrt(1. - beta0.norm_sq());
        PicMhdBorisStepOut o1 = s.step(beta0 * s.c_red(), dt);
        V3 beta1 = (beta0 * s.c_red() + o1.grav_accel_add * dt) * (1. / s.c_red());
        double g1 = 1. / sqrt(DMAX(1. - beta1.norm_sq(), EPS)), gmax = DMAX(g0, g1), eps = 0.5 * fabs(s.W()) * dt, pscale = s.mass * C_LIGHT_CODE * (g0 + g1 + eps);

        Setup r = s; r.rsol = rnd_log(1e-3, 1.);
        PicMhdBorisStepOut o2 = r.step(beta0 * r.c_red(), dt / r.rsol);
        V3 beta2 = (beta0 * r.c_red() + o2.grav_accel_add * (dt / r.rsol)) * (1. / r.c_red());
        r1.add(vnorm(beta2 - beta1), P(gmax)); /* |beta| <= 1 */
        r2.add(vnorm(o2.delta_momentum_code * (1. / (dt / r.rsol)) - o1.delta_momentum_code * (1. / dt)), P(gmax) * pscale / dt);

        Setup o = r; o.new_rsol = false;
        PicMhdBorisStepOut o3 = o.step(beta0 * o.c_red(), dt);
        V3 beta3 = (beta0 * o.c_red() + o3.grav_accel_add * dt) * (1. / o.c_red());
        r3.add(vnorm(beta3 - beta1), P(gmax));
        r3.add(vnorm(o3.delta_momentum_code - o1.delta_momentum_code), P(gmax) * pscale);

        /* the same physical problem (cgs: B in Gauss, velocities in cm/s, dt in s, mass in g) in cgs code units */
        V3 B_gauss = s.gas_B * UNIT_B_IN_GAUSS, vgas_cgs = s.gas_vel * UNIT_VEL_IN_CGS; double dt_cgs = dt * UNIT_TIME_IN_CGS, mass_cgs = s.mass * UNIT_MASS_IN_CGS;
        V3 dp_cgs = o1.delta_momentum_code * (UNIT_MASS_IN_CGS * UNIT_VEL_IN_CGS);
        All = TestUnitSystem{1., 1., 1., 1.};
        Setup c = s; c.gas_B = B_gauss * (1. / UNIT_B_IN_GAUSS); c.gas_vel = vgas_cgs; c.mass = mass_cgs;
        PicMhdBorisStepOut o4 = c.step(beta0 * c.c_red(), dt_cgs);
        V3 beta4 = (beta0 * c.c_red() + o4.grav_accel_add * dt_cgs) * (1. / c.c_red());
        r4.add(vnorm(beta4 - beta1), P(gmax));
        r4.add(vnorm(o4.delta_momentum_code - dp_cgs), P(gmax) * vnorm(dp_cgs) + P(gmax) * mass_cgs * C_LIGHT_CGS * (g0 + g1 + eps));
        All = units0;
    }
    r1.report(); r2.report(); r3.report(); r4.report();
}


/* K: no field or no time, no force; the Lorentz acceleration time. Without a field uf = u0 exactly and no momentum is
   exchanged; the velocity increment is the rounding of beta -> u -> beta (gamma from 1 - beta^2, the product, the root
   of 1 + u^2 and the quotient: the gamma^2 of the first cancels in the last, leaving at most 8 DBL_EPSILON in beta). */
static void case_K()
{
    Row r1("K  B = 0 or dt = 0: no force, no acceleration time"), r2("K  acceleration time = max(2 gamma / |W|, sqrt(size / |a|))");
    for(int i = 0; i < 2000; i++) {
        Setup s; s.qm = (i % 2 ? -1 : 1) * rnd_log(0.5, 2000.); s.rsol = rnd_log(1e-3, 1.); s.set_B(rnd_dir(), 1.);
        s.gas_vel = rnd_dir() * (rnd_log(1e-6, 0.5) * C_LIGHT_CODE);
        V3 v0 = s.vel_of_u(rnd_dir() * rnd_log(1e-4, 30.)); double dt = rnd_log(1e-3, 1e2), g0 = sqrt(1. + s.u_of_vel(v0).norm_sq());
        Setup z = s; z.gas_B = {};
        PicMhdBorisStepOut o0 = z.step(v0, dt), o1 = s.step(v0, 0.);
        r1.require(o0.delta_momentum_code.norm_sq() == 0 && o0.accel_time_min == MAX_REAL_NUMBER);
        r1.add(vnorm(o0.grav_accel_add) * dt, 8. * EPS * vnorm(v0));
        r1.require(o1.grav_accel_add.norm_sq() == 0 && o1.delta_momentum_code.norm_sq() == 0 && o1.accel_time_min == MAX_REAL_NUMBER);
        s.size = 0.; PicMhdBorisStepOut o2 = s.step(v0, dt);
        double t_gyro = 2. * g0 / fabs(s.W());
        r2.add(fabs(o2.accel_time_min - t_gyro), P(g0) * t_gyro);
        s.size = rnd_log(1e-6, 1e6) * vnorm(o2.grav_accel_add) * t_gyro * t_gyro; PicMhdBorisStepOut o3 = s.step(v0, dt);
        double expect = DMAX(t_gyro, sqrt(s.size / vnorm(o3.grav_accel_add)));
        r2.add(fabs(o3.accel_time_min - expect), P(g0) * expect);
    }
    r1.report(); r2.report();
}


int main()
{
    case_A(); case_B(); case_C(); case_D(); case_E(); case_F(); case_G(); case_H(); case_I(); case_J(); case_K();
    if(g_fail) {printf("%d row(s) FAILED\n", g_fail); return 1;}
    printf("all rows passed\n");
    return 0;
}
