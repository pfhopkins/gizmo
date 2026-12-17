/* SGChem chemistry: variable-order BDF integrator for the stiff system of one cell, for host and device code.

   A port of the parts of SUNDIALS CVODE 6.7.0 that the chemistry uses (src/cvode/cvode.c, cvode_nls.c, cvode_ls.c, sunnonlinsol_newton.c,
   sunlinsol_dense.c, sundials_dense.c, nvector_serial.c): CV_BDF with the Newton iteration, a dense matrix and the internal
   difference-quotient Jacobian, SV tolerances, CV_NORMAL output, smallest step, largest number of steps per call and the stop time. The
   arithmetic follows CVODE operation by operation. Names in comments are those of CVODE.
   Papers to cite: Hindmarsh et al. 2005, ACM TOMS 31, 363; Gardner et al. 2022, ACM TOMS 48, 31.
   Port: Ulrich Steinwandel (uli@mpa-garching.mpg.de), 2026. The licence of SUNDIALS, which this file keeps:

   BSD 3-Clause License

   Copyright (c) 2002-2023, Lawrence Livermore National Security and Southern Methodist University.
   All rights reserved.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are met:

   * Redistributions of source code must retain the above copyright notice, this
     list of conditions and the following disclaimer.

   * Redistributions in binary form must reproduce the above copyright notice,
     this list of conditions and the following disclaimer in the documentation
     and/or other materials provided with the distribution.

   * Neither the name of the copyright holder nor the names of its
     contributors may be used to endorse or promote products derived from
     this software without specific prior written permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
   AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
   IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
   DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
   FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
   DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
   SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
   CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
   OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

   The right-hand side is a callable f(t, y, ydot) returning 0 (ok), > 0 (recoverable: the step is tried again, smaller) or < 0 (not
   recoverable). Order of calls: create(), reinit(), optionally set_min_step() and set_stop_time(), then solve() once per output time.
   One object holds about (17 + 2 N) N doubles; it can live on the stack of the caller. */
#ifndef CHEM_BDF_H
#define CHEM_BDF_H

#include <cfloat>
#include <cmath>
#ifndef KOKKOS_INLINE_FUNCTION /* standalone tests include this header without Kokkos */
#define KOKKOS_INLINE_FUNCTION inline
#endif

/* return values (cvode.h) */
#define CVB_SUCCESS            0
#define CVB_TSTOP_RETURN       1
#define CVB_TOO_MUCH_WORK     -1
#define CVB_TOO_MUCH_ACC      -2
#define CVB_ERR_FAILURE       -3
#define CVB_CONV_FAILURE      -4
#define CVB_LSETUP_FAIL       -6
#define CVB_LSOLVE_FAIL       -7
#define CVB_RHSFUNC_FAIL      -8
#define CVB_FIRST_RHSFUNC_ERR -9
#define CVB_REPTD_RHSFUNC_ERR -10
#define CVB_UNREC_RHSFUNC_ERR -11
#define CVB_NLS_FAIL          -16
#define CVB_ILL_INPUT         -22
#define CVB_TOO_CLOSE         -27

template <int N>
struct ChemBdf {
    /* cvode_impl.h constants (BDF) */
    static constexpr int    QMAX = 5, LONG_WAIT = 10, MXNCF = 10, MXNEF = 7, MXNEF1 = 3, MAXCOR = 3;
    static constexpr int    MSBP = 20, MSBJ = 51, SMALL_NST = 10, SMALL_NEF = 2, MXHNIL = 10, MAX_ITERS = 4;
    static constexpr int    DO_ERROR_TEST = 2, PREDICT_AGAIN = 3, TRY_AGAIN = 5, FIRST_CALL = 6, PREV_CONV_FAIL = 7, PREV_ERR_FAIL = 9;
    static constexpr int    RHSFUNC_RECVR = 10, NLS_CONTINUE = 901, NLS_CONV_RECVR = 902;
    static constexpr int    NO_FAILURES = 0, FAIL_BAD_J = 1, FAIL_OTHER = 2;

    /* Nordsieck array and vectors (cvAllocVectors) */
    double zn[QMAX + 1][N];
    double ewt[N], acor[N], tempv[N], ftemp[N], vtemp1[N], y[N], delta[N], lsx[N], vabstol[N];
    double A[N * N], savedJ[N * N];   /* column major: (i, j) at [j * N + i] */
    int    piv[N];
    double tau[QMAX + 2], tq[6], l[QMAX + 1], cvals[QMAX + 1];
    double uround, reltol, tn, h, hprime, next_h, eta, hscale, hu, hmin, hmax_inv, etaqm1, etaq, etaqp1, etamax;
    double saved_tq5, rl1, gamma, gammap, gamrat, crate, delp, acnrm, tolsf, tstop, tretlast;
    int    q, qprime, next_q, qwait, L, indx_acor, convfail, tstopset, atolmin0, newton_jcur, ls_jcur;
    long   nst, nfe, ncfn, netf, nni, nsetups, nhnil, nstlp, nscon, mxstep, nstlj, nje;

    /* ---- N_Vector_Serial operations, with the special cases that change rounding ---- */
    KOKKOS_INLINE_FUNCTION static void lin_sum(double a, const double* x, double b, const double* yv, double* z)
    {   /* N_VLinearSum_Serial: c*(x+y) for a == b, c*(x-y) for a == -b (|a| != 1), otherwise a*x + b*y (exact for |a|, |b| = 1) */
        const int one_ab = (a == 1.0 || a == -1.0 || b == 1.0 || b == -1.0);
        if (!one_ab && a == b)  { for (int i = 0; i < N; i++) z[i] = a * (x[i] + yv[i]); return; }
        if (!one_ab && a == -b) { for (int i = 0; i < N; i++) z[i] = a * (x[i] - yv[i]); return; }
        for (int i = 0; i < N; i++) z[i] = (a * x[i]) + (b * yv[i]);
    }
    KOKKOS_INLINE_FUNCTION static void axpy(double a, const double* x, double* yv)   /* y += a x (Vaxpy_Serial) */
    { for (int i = 0; i < N; i++) yv[i] += a * x[i]; }
    KOKKOS_INLINE_FUNCTION static void scale(double c, const double* x, double* z)
    { for (int i = 0; i < N; i++) z[i] = c * x[i]; }
    KOKKOS_INLINE_FUNCTION static double wrms(const double* x, const double* w)
    {
        double sum = 0.0;
        for (int i = 0; i < N; i++) { double p = x[i] * w[i]; sum += p * p; }
        return std::sqrt(sum / N);
    }
    KOKKOS_INLINE_FUNCTION static double powr(double base, double e) { return (base <= 0.0) ? 0.0 : std::pow(base, e); }
    KOKKOS_INLINE_FUNCTION static double powi(double base, int e)
    {
        double prod = 1.0; int ex = (e < 0) ? -e : e;
        for (int i = 1; i <= ex; i++) prod *= base;
        if (e < 0) prod = 1.0 / prod;
        return prod;
    }

    /* ---- set-up: CVodeCreate + CVodeInit / CVodeReInit + CVodeSVtolerances + CVodeSetMaxNumSteps ---- */
    KOKKOS_INLINE_FUNCTION void create()
    {
        uround = DBL_EPSILON; hmin = 0.0; hmax_inv = 0.0; tstopset = 0; tstop = 0.0; convfail = NO_FAILURES;
        saved_tq5 = 0.0; indx_acor = 0; gammap = 0.0; crate = 0.0; delp = 0.0; acnrm = 0.0; newton_jcur = 0; ls_jcur = 0;
        for (int i = 0; i < QMAX + 2; i++) tau[i] = 0.0;
        for (int i = 0; i < 6; i++) tq[i] = 0.0;
        for (int i = 0; i <= QMAX; i++) { l[i] = 0.0; cvals[i] = 0.0; }
        for (int j = 0; j <= QMAX; j++) for (int i = 0; i < N; i++) zn[j][i] = 0.0;
        for (int i = 0; i < N * N; i++) { A[i] = 0.0; savedJ[i] = 0.0; }
    }
    KOKKOS_INLINE_FUNCTION void reinit(double t0, const double* y0, double rtol, const double* atol, long max_steps)
    {
        tn = t0; q = 1; L = 2; qwait = L; etamax = 10000.0; hu = 0.0; tolsf = 1.0;
        for (int i = 0; i < N; i++) zn[0][i] = y0[i];
        nst = nfe = ncfn = netf = nni = nsetups = nhnil = nstlp = nscon = 0;
        next_h = 0.0; next_q = 0;
        reltol = rtol;
        double atolmin = atol[0];
        for (int i = 0; i < N; i++) { vabstol[i] = atol[i]; if (atol[i] < atolmin) atolmin = atol[i]; }
        atolmin0 = (atolmin == 0.0);
        mxstep = max_steps;
    }
    KOKKOS_INLINE_FUNCTION void set_min_step(double hm) { hmin = hm; }   /* hm > 0, hmax unset */
    KOKKOS_INLINE_FUNCTION void set_stop_time(double ts) { tstop = ts; tstopset = 1; }
    KOKKOS_INLINE_FUNCTION double current_step() const { return next_h; }

    /* cvEwtSetSV */
    KOKKOS_INLINE_FUNCTION int ewt_set(const double* ycur, double* weight)
    {
        for (int i = 0; i < N; i++) tempv[i] = std::fabs(ycur[i]);
        lin_sum(reltol, tempv, 1.0, vabstol, tempv);
        if (atolmin0) {
            double mn = tempv[0];
            for (int i = 1; i < N; i++) if (tempv[i] < mn) mn = tempv[i];
            if (mn <= 0.0) return -1;
        }
        for (int i = 0; i < N; i++) weight[i] = 1.0 / tempv[i];
        return 0;
    }

    /* CVodeGetDky with k = 0 (N_VLinearCombination fallback: scale, then axpy); -1 for t outside the last step */
    KOKKOS_INLINE_FUNCTION int get_dky(double t, double* dky)
    {
        double tfuzz = 100.0 * uround * (std::fabs(tn) + std::fabs(hu));
        if (hu < 0.0) tfuzz = -tfuzz;
        double tp = tn - hu - tfuzz, tn1 = tn + tfuzz;
        if ((t - tp) * (t - tn1) > 0.0) return -1;
        double s = (t - tn) / h;
        int nvec = 0;
        double c[QMAX + 1] = {}; int jj[QMAX + 1] = {};
        for (int j = q; j >= 0; j--) {
            c[nvec] = 1.0;
            for (int i = 0; i < j; i++) c[nvec] *= s;
            jj[nvec] = j; nvec++;
        }
        scale(c[0], zn[jj[0]], dky);
        for (int i = 1; i < nvec; i++) axpy(c[i], zn[jj[i]], dky);
        return 0;
    }

    /* ---- initial step (cvHin, cvUpperBoundH0, cvYddNorm) ---- */
    template <class F> KOKKOS_INLINE_FUNCTION int ydd_norm(F& f, double hg, double* yddnrm)
    {
        lin_sum(hg, zn[1], 1.0, zn[0], y);
        int r = f(tn + hg, y, tempv); nfe++;
        if (r < 0) return CVB_RHSFUNC_FAIL;
        if (r > 0) return RHSFUNC_RECVR;
        lin_sum(1.0 / hg, tempv, -1.0 / hg, zn[1], tempv);
        *yddnrm = wrms(tempv, ewt);
        return CVB_SUCCESS;
    }
    KOKKOS_INLINE_FUNCTION double upper_bound_h0(double tdist)
    {
        double t1[N], t2[N];
        for (int i = 0; i < N; i++) t2[i] = std::fabs(zn[0][i]);
        for (int i = 0; i < N; i++) t1[i] = 1.0 / ewt[i];   /* CVODE computes the weights of zn[0] once more; solve() has just done that */
        lin_sum(0.1, t2, 1.0, t1, t1);
        for (int i = 0; i < N; i++) t2[i] = std::fabs(zn[1][i]);
        for (int i = 0; i < N; i++) t1[i] = t2[i] / t1[i];
        double hub_inv = 0.0;
        for (int i = 0; i < N; i++) if (std::fabs(t1[i]) > hub_inv) hub_inv = std::fabs(t1[i]);
        double hub = 0.1 * tdist;
        if (hub * hub_inv > 1.0) hub = 1.0 / hub_inv;
        return hub;
    }
    template <class F> KOKKOS_INLINE_FUNCTION int hin(F& f, double tout)
    {
        double tdiff = tout - tn;
        if (tdiff == 0.0) return CVB_TOO_CLOSE;
        int sign = (tdiff > 0.0) ? 1 : -1;
        double tdist = std::fabs(tdiff);
        double tround = uround * ((std::fabs(tn) > std::fabs(tout)) ? std::fabs(tn) : std::fabs(tout));
        if (tdist < 2.0 * tround) return CVB_TOO_CLOSE;
        double hlb = 100.0 * tround, hub = upper_bound_h0(tdist);
        double hg = std::sqrt(hlb * hub), hs, hnew = 0.0, yddnrm = 0.0;
        if (hub < hlb) { h = (sign == -1) ? -hg : hg; return CVB_SUCCESS; }
        hs = hg;
        for (int count1 = 1; count1 <= MAX_ITERS; count1++) {
            int hgOK = 0;
            for (int count2 = 1; count2 <= MAX_ITERS; count2++) {
                double hgs = hg * sign;
                int r = ydd_norm(f, hgs, &yddnrm);
                if (r < 0) return CVB_RHSFUNC_FAIL;
                if (r == CVB_SUCCESS) { hgOK = 1; break; }
                hg *= 0.2;
            }
            if (!hgOK) {
                if (count1 <= 2) return CVB_REPTD_RHSFUNC_ERR;
                hnew = hs;
                break;
            }
            hs = hg;
            hnew = (yddnrm * hub * hub > 2.0) ? std::sqrt(2.0 / yddnrm) : std::sqrt(hg * hub);
            if (count1 == MAX_ITERS) break;
            double hrat = hnew / hg;
            if ((hrat > 0.5) && (hrat < 2.0)) break;
            if ((count1 > 1) && (hrat > 2.0)) { hnew = hg; break; }
            hg = hnew;
        }
        double h0 = 0.5 * hnew;
        if (h0 < hlb) h0 = hlb;
        if (h0 > hub) h0 = hub;
        if (sign == -1) h0 = -h0;
        h = h0;
        return CVB_SUCCESS;
    }

    /* ---- order and step changes (cvAdjustParams, cvIncreaseBDF, cvDecreaseBDF, cvRescale) ---- */
    KOKKOS_INLINE_FUNCTION void increase_bdf()
    {
        for (int i = 0; i <= QMAX; i++) l[i] = 0.0;
        double alpha1, prod, xiold, alpha0 = -1.0, hsum = hscale, xi;
        l[2] = alpha1 = prod = xiold = 1.0;
        if (q > 1) {
            for (int j = 1; j < q; j++) {
                hsum += tau[j + 1];
                xi = hsum / hscale;
                prod *= xi;
                alpha0 -= 1.0 / (j + 1);
                alpha1 += 1.0 / xi;
                for (int i = j + 2; i >= 2; i--) l[i] = l[i] * xiold + l[i - 1];
                xiold = xi;
            }
        }
        double A1 = (-alpha0 - alpha1) / prod;
        scale(A1, zn[indx_acor], zn[L]);
        if (q > 1) for (int j = 0; j < q - 1; j++) axpy(l[2 + j], zn[L], zn[2 + j]);
    }
    KOKKOS_INLINE_FUNCTION void decrease_bdf()
    {
        for (int i = 0; i <= QMAX; i++) l[i] = 0.0;
        l[2] = 1.0;
        double hsum = 0.0, xi;
        for (int j = 1; j <= q - 2; j++) {
            hsum += tau[j];
            xi = hsum / hscale;
            for (int i = j + 2; i >= 2; i--) l[i] = l[i] * xi + l[i - 1];
        }
        for (int j = 2; j < q; j++) cvals[j - 2] = -l[j];
        if (q > 2) for (int j = 0; j < q - 2; j++) axpy(cvals[j], zn[q], zn[2 + j]);
    }
    KOKKOS_INLINE_FUNCTION void adjust_order(int deltaq)
    {
        if ((q == 2) && (deltaq != 1)) return;
        if (deltaq == 1) increase_bdf();
        else if (deltaq == -1) decrease_bdf();
    }
    KOKKOS_INLINE_FUNCTION void rescale()
    {
        cvals[0] = eta;
        for (int j = 1; j <= q; j++) cvals[j] = eta * cvals[j - 1];
        for (int j = 0; j < q; j++) for (int i = 0; i < N; i++) zn[1 + j][i] *= cvals[j];
        h = hscale * eta;
        next_h = h;
        hscale = h;
        nscon = 0;
    }
    KOKKOS_INLINE_FUNCTION void adjust_params()
    {
        if (qprime != q) {
            adjust_order(qprime - q);
            q = qprime;
            L = q + 1;
            qwait = L;
        }
        rescale();
    }

    /* ---- predictor, coefficients (cvPredict, cvSetBDF, cvSetTqBDF), restore ---- */
    KOKKOS_INLINE_FUNCTION void predict()
    {
        tn += h;
        if (tstopset) { if ((tn - tstop) * h > 0.0) tn = tstop; }
        for (int k = 1; k <= q; k++)
            for (int j = q; j >= k; j--)
                for (int i = 0; i < N; i++) zn[j - 1][i] += zn[j][i];
    }
    KOKKOS_INLINE_FUNCTION void restore(double saved_t)
    {
        tn = saved_t;
        for (int k = 1; k <= q; k++)
            for (int j = q; j >= k; j--)
                for (int i = 0; i < N; i++) zn[j - 1][i] -= zn[j][i];
    }
    KOKKOS_INLINE_FUNCTION void set_tq_bdf(double hsum, double alpha0, double alpha0_hat, double xi_inv, double xistar_inv)
    {
        double A1 = 1.0 - alpha0_hat + alpha0;
        double A2 = 1.0 + q * A1;
        tq[2] = std::fabs(A1 / (alpha0 * A2));
        tq[5] = std::fabs(A2 * xistar_inv / (l[q] * xi_inv));
        if (qwait == 1) {
            if (q > 1) {
                double C = xistar_inv / l[q];
                double A3 = alpha0 + 1.0 / q;
                double A4 = alpha0_hat + xi_inv;
                double Cpinv = (1.0 - A4 + A3) / A3;
                tq[1] = std::fabs(C * Cpinv);
            } else tq[1] = 1.0;
            hsum += tau[q];
            xi_inv = h / hsum;
            double A5 = alpha0 - (1.0 / (q + 1));
            double A6 = alpha0_hat - xi_inv;
            double Cppinv = (1.0 - A6 + A5) / A2;
            tq[3] = std::fabs(Cppinv / (xi_inv * (q + 2) * A5));
        }
        tq[4] = 0.1 / tq[2];   /* nlscoef CORTES */
    }
    KOKKOS_INLINE_FUNCTION void set_bdf()
    {
        double alpha0, alpha0_hat, xi_inv, xistar_inv, hsum;
        l[0] = l[1] = xi_inv = xistar_inv = 1.0;
        for (int i = 2; i <= q; i++) l[i] = 0.0;
        alpha0 = alpha0_hat = -1.0;
        hsum = h;
        if (q > 1) {
            for (int j = 2; j < q; j++) {
                hsum += tau[j - 1];
                xi_inv = h / hsum;
                alpha0 -= 1.0 / j;
                for (int i = j; i >= 1; i--) l[i] += l[i - 1] * xi_inv;
            }
            alpha0 -= 1.0 / q;
            xistar_inv = -l[1] - alpha0;
            hsum += tau[q - 1];
            xi_inv = h / hsum;
            alpha0_hat = -l[1] - xi_inv;
            for (int i = q; i >= 1; i--) l[i] += l[i - 1] * xistar_inv;
        }
        set_tq_bdf(hsum, alpha0, alpha0_hat, xi_inv, xistar_inv);
    }
    KOKKOS_INLINE_FUNCTION void set()
    {
        set_bdf();
        rl1 = 1.0 / l[1];
        gamma = h * rl1;
        if (nst == 0) gammap = gamma;
        gamrat = (nst > 0) ? gamma / gammap : 1.0;
    }

    /* ---- linear solver: DQ Jacobian, M = I - gamma J, dense LU (cvLsSetup, cvLsLinSys, cvLsDenseDQJac) ---- */
    template <class F> KOKKOS_INLINE_FUNCTION int dense_dq_jac(F& f, double t, double* yv, const double* fy)
    {
        double srur = std::sqrt(uround), fnorm = wrms(fy, ewt);
        double minInc = (fnorm != 0.0) ? (1000.0 * std::fabs(h) * uround * N * fnorm) : 1.0;
        int retval = 0;
        for (int j = 0; j < N; j++) {
            double yjsaved = yv[j];
            double a = srur * std::fabs(yjsaved), b = minInc / ewt[j];
            double inc = (a > b) ? a : b;
            yv[j] += inc;
            retval = f(t, yv, vtemp1); nfe++;
            if (retval != 0) break;
            yv[j] = yjsaved;
            double inc_inv = 1.0 / inc;
            lin_sum(inc_inv, vtemp1, -inc_inv, fy, &A[j * N]);
        }
        return retval;
    }
    KOKKOS_INLINE_FUNCTION int dense_getrf()
    {
        for (int k = 0; k < N; k++) {
            double* col_k = &A[k * N];
            int ll = k;
            for (int i = k + 1; i < N; i++) if (std::fabs(col_k[i]) > std::fabs(col_k[ll])) ll = i;
            piv[k] = ll;
            if (col_k[ll] == 0.0) return k + 1;
            if (ll != k) for (int i = 0; i < N; i++) { double tmp = A[i * N + ll]; A[i * N + ll] = A[i * N + k]; A[i * N + k] = tmp; }
            double mult = 1.0 / col_k[k];
            for (int i = k + 1; i < N; i++) col_k[i] *= mult;
            for (int j = k + 1; j < N; j++) {
                double* col_j = &A[j * N];
                double a_kj = col_j[k];
                if (a_kj != 0.0) for (int i = k + 1; i < N; i++) col_j[i] -= a_kj * col_k[i];
            }
        }
        return 0;
    }
    KOKKOS_INLINE_FUNCTION void dense_getrs(double* b) const
    {
        for (int k = 0; k < N; k++) { int pk = piv[k]; if (pk != k) { double tmp = b[k]; b[k] = b[pk]; b[pk] = tmp; } }
        for (int k = 0; k < N - 1; k++) { const double* col_k = &A[k * N]; for (int i = k + 1; i < N; i++) b[i] -= col_k[i] * b[k]; }
        for (int k = N - 1; k > 0; k--) { const double* col_k = &A[k * N]; b[k] /= col_k[k]; for (int i = 0; i < k; i++) b[i] -= col_k[i] * b[k]; }
        b[0] /= A[0];
    }
    /* cvNlsLSetup -> cvLsSetup -> cvLsLinSys -> SUNLinSolSetup_Dense; jbad from the Newton retry */
    template <class F> KOKKOS_INLINE_FUNCTION int lsetup(F& f, int jbad_newton)
    {
        if (jbad_newton) convfail = FAIL_BAD_J;
        double dgamma = std::fabs((gamma / gammap) - 1.0);
        int jbad = (nst == 0) || (nst >= nstlj + MSBJ) || ((convfail == FAIL_BAD_J) && (dgamma < 0.2)) || (convfail == FAIL_OTHER);
        int retval = 0;
        if (!jbad) {
            ls_jcur = 0;
            for (int i = 0; i < N * N; i++) A[i] = savedJ[i];
        } else {
            ls_jcur = 1;
            for (int i = 0; i < N * N; i++) A[i] = 0.0;
            int r = dense_dq_jac(f, tn, y, ftemp);
            if (r < 0) retval = -1;
            else if (r > 0) retval = 1;
            else for (int i = 0; i < N * N; i++) savedJ[i] = A[i];
        }
        if (ls_jcur) { nje++; nstlj = nst; }
        if (retval == 0) {
            for (int j = 0; j < N; j++)
                for (int i = 0; i < N; i++) { A[j * N + i] *= -gamma; if (i == j) A[j * N + i] += 1.0; }
            retval = (dense_getrf() > 0) ? 1 : 0;   /* SUNLS_LUFACT_FAIL is recoverable */
        }
        nsetups++;
        newton_jcur = ls_jcur;
        gamrat = 1.0;
        gammap = gamma;
        crate = 1.0;
        nstlp = nst;
        if (retval < 0) return CVB_LSETUP_FAIL;
        if (retval > 0) return NLS_CONV_RECVR;
        return CVB_SUCCESS;
    }
    /* cvNlsLSolve -> cvLsSolve -> SUNLinSolSolve_Dense */
    KOKKOS_INLINE_FUNCTION int lsolve(double* b)
    {
        for (int i = 0; i < N; i++) lsx[i] = b[i];
        dense_getrs(lsx);
        for (int i = 0; i < N; i++) b[i] = lsx[i];
        if (gamrat != 1.0) { double c = 2.0 / (1.0 + gamrat); for (int i = 0; i < N; i++) b[i] *= c; }
        return CVB_SUCCESS;
    }

    /* ---- Newton iteration (cvNls, SUNNonlinSolSolve_Newton, cvNlsResidual, cvNlsConvTest) ---- */
    template <class F> KOKKOS_INLINE_FUNCTION int nls_residual(F& f, const double* ycor, double* res)
    {
        for (int i = 0; i < N; i++) y[i] = zn[0][i] + ycor[i];
        int r = f(tn, y, ftemp); nfe++;
        if (r < 0) return CVB_RHSFUNC_FAIL;
        if (r > 0) return RHSFUNC_RECVR;
        lin_sum(rl1, zn[1], 1.0, ycor, res);
        lin_sum(-gamma, ftemp, 1.0, res, res);
        return CVB_SUCCESS;
    }
    KOKKOS_INLINE_FUNCTION int nls_conv_test(int m, double tol)
    {
        double del = wrms(delta, ewt);
        if (m > 0) { double c = 0.3 * crate, d = del / delp; crate = (c > d) ? c : d; }
        double dcon = del * ((crate < 1.0) ? crate : 1.0) / tol;
        if (dcon <= 1.0) {
            acnrm = (m == 0) ? del : wrms(acor, ewt);
            return CVB_SUCCESS;
        }
        if ((m >= 1) && (del > 2.0 * delp)) return NLS_CONV_RECVR;
        delp = del;
        return NLS_CONTINUE;
    }
    template <class F> KOKKOS_INLINE_FUNCTION int nls(F& f, int nflag)
    {
        convfail = ((nflag == FIRST_CALL) || (nflag == PREV_ERR_FAIL)) ? NO_FAILURES : FAIL_OTHER;
        int callSetup = (nflag == PREV_CONV_FAIL) || (nflag == PREV_ERR_FAIL) || (nst == 0) ||
                        (nst >= nstlp + MSBP) || (std::fabs(gamrat - 1.0) > 0.3);
        for (int i = 0; i < N; i++) acor[i] = 0.0;
        /* SUNNonlinSolSolve_Newton with ycor = acor, tol = tq[4] */
        int retval, jbad = 0;
        for (;;) {
            retval = nls_residual(f, acor, delta);
            if (retval != CVB_SUCCESS) break;
            if (callSetup) {
                retval = lsetup(f, jbad);
                if (retval != CVB_SUCCESS) break;
            }
            int curiter = 0;
            for (;;) {
                nni++;
                for (int i = 0; i < N; i++) delta[i] *= -1.0;
                retval = lsolve(delta);
                if (retval != CVB_SUCCESS) break;
                for (int i = 0; i < N; i++) acor[i] += delta[i];
                retval = nls_conv_test(curiter, tq[4]);
                if (retval == CVB_SUCCESS) { newton_jcur = 0; break; }
                if (retval != NLS_CONTINUE) break;
                curiter++;
                if (curiter >= MAXCOR) { retval = NLS_CONV_RECVR; break; }
                retval = nls_residual(f, acor, delta);
                if (retval != CVB_SUCCESS) break;
            }
            if (retval == CVB_SUCCESS) break;
            if ((retval > 0) && !newton_jcur) {
                callSetup = 1; jbad = 1;
                for (int i = 0; i < N; i++) acor[i] = 0.0;
                continue;
            }
            break;
        }
        if (retval != CVB_SUCCESS) return retval;
        for (int i = 0; i < N; i++) y[i] = zn[0][i] + acor[i];
        return CVB_SUCCESS;
    }

    /* ---- step control (cvHandleNFlag, cvDoErrorTest, cvCompleteStep, cvPrepareNextStep, cvSetEta, cvChooseEta) ---- */
    KOKKOS_INLINE_FUNCTION int handle_nflag(int* nflagPtr, double saved_t, int* ncfPtr)
    {
        int nflag = *nflagPtr;
        if (nflag == CVB_SUCCESS) return DO_ERROR_TEST;
        ncfn++;
        restore(saved_t);
        if (nflag < 0) {
            if (nflag == CVB_LSETUP_FAIL) return CVB_LSETUP_FAIL;
            if (nflag == CVB_LSOLVE_FAIL) return CVB_LSOLVE_FAIL;
            if (nflag == CVB_RHSFUNC_FAIL) return CVB_RHSFUNC_FAIL;
            return CVB_NLS_FAIL;
        }
        (*ncfPtr)++;
        etamax = 1.0;
        if ((std::fabs(h) <= hmin * 1.000001) || (*ncfPtr == MXNCF)) {
            if (nflag == NLS_CONV_RECVR) return CVB_CONV_FAILURE;
            if (nflag == RHSFUNC_RECVR) return CVB_REPTD_RHSFUNC_ERR;
        }
        { double b = hmin / std::fabs(h); eta = (0.25 > b) ? 0.25 : b; }
        *nflagPtr = PREV_CONV_FAIL;
        rescale();
        return PREDICT_AGAIN;
    }
    template <class F> KOKKOS_INLINE_FUNCTION int do_error_test(F& f, int* nflagPtr, double saved_t, int* nefPtr, double* dsmPtr)
    {
        double dsm = acnrm * tq[2];
        *dsmPtr = dsm;
        if (dsm <= 1.0) return CVB_SUCCESS;
        (*nefPtr)++;
        netf++;
        *nflagPtr = PREV_ERR_FAIL;
        restore(saved_t);
        if ((std::fabs(h) <= hmin * 1.000001) || (*nefPtr == MXNEF)) return CVB_ERR_FAILURE;
        etamax = 1.0;
        const double hm = hmin / std::fabs(h);
        if (*nefPtr <= MXNEF1) {
            eta = 1.0 / (powr(6.0 * dsm, 1.0 / L) + 0.000001);
            double e = (eta > hm) ? eta : hm;
            eta = (0.1 > e) ? 0.1 : e;
            if (*nefPtr >= SMALL_NEF) eta = (eta < 0.2) ? eta : 0.2;
            rescale();
            return TRY_AGAIN;
        }
        if (q > 1) {
            eta = (0.1 > hm) ? 0.1 : hm;
            adjust_order(-1);
            L = q;
            q--;
            qwait = L;
            rescale();
            return TRY_AGAIN;
        }
        eta = (0.1 > hm) ? 0.1 : hm;
        h *= eta;
        next_h = h;
        hscale = h;
        qwait = LONG_WAIT;
        nscon = 0;
        int r = f(tn, zn[0], tempv); nfe++;
        if (r < 0) return CVB_RHSFUNC_FAIL;
        if (r > 0) return CVB_UNREC_RHSFUNC_ERR;
        scale(h, tempv, zn[1]);
        return TRY_AGAIN;
    }
    KOKKOS_INLINE_FUNCTION void complete_step()
    {
        nst++;
        nscon++;
        hu = h;
        for (int i = q; i >= 2; i--) tau[i] = tau[i - 1];
        if ((q == 1) && (nst > 1)) tau[2] = tau[1];
        tau[1] = h;
        for (int j = 0; j <= q; j++) axpy(l[j], acor, zn[j]);
        qwait--;
        if ((qwait == 1) && (q != QMAX)) {
            for (int i = 0; i < N; i++) zn[QMAX][i] = acor[i];
            saved_tq5 = tq[5];
            indx_acor = QMAX;
        }
    }
    KOKKOS_INLINE_FUNCTION void set_eta()
    {
        if ((eta > 0.0) && (eta < 1.5)) { eta = 1.0; hprime = h; }
        else {
            if (eta >= 1.5) {
                eta = (eta < etamax) ? eta : etamax;
                double d = std::fabs(h) * hmax_inv * eta;
                eta /= ((1.0 > d) ? 1.0 : d);
            } else {
                eta = (eta > 0.1) ? eta : 0.1;
                double hm = hmin / std::fabs(h);
                eta = (eta > hm) ? eta : hm;
            }
            hprime = h * eta;
            if (qprime < q) nscon = 0;
        }
    }
    KOKKOS_INLINE_FUNCTION double compute_etaqm1()
    {
        etaqm1 = 0.0;
        if (q > 1) {
            double ddn = wrms(zn[q], ewt) * tq[1];
            etaqm1 = 1.0 / (powr(6.0 * ddn, 1.0 / q) + 0.000001);
        }
        return etaqm1;
    }
    KOKKOS_INLINE_FUNCTION double compute_etaqp1()
    {
        etaqp1 = 0.0;
        if (q != QMAX) {
            if (saved_tq5 == 0.0) return etaqp1;
            double cquot = (tq[5] / saved_tq5) * powi(h / tau[2], L);
            lin_sum(-cquot, zn[QMAX], 1.0, acor, tempv);
            double dup = wrms(tempv, ewt) * tq[3];
            etaqp1 = 1.0 / (powr(10.0 * dup, 1.0 / (L + 1)) + 0.000001);
        }
        return etaqp1;
    }
    KOKKOS_INLINE_FUNCTION void choose_eta()
    {
        double m1 = (etaq > etaqp1) ? etaq : etaqp1;
        double etam = (etaqm1 > m1) ? etaqm1 : m1;
        if ((etam > 0.0) && (etam < 1.5)) { eta = 1.0; qprime = q; }
        else if (etam == etaq) { eta = etaq; qprime = q; }
        else if (etam == etaqm1) { eta = etaqm1; qprime = q - 1; }
        else {
            eta = etaqp1; qprime = q + 1;
            for (int i = 0; i < N; i++) zn[QMAX][i] = acor[i];
        }
    }
    KOKKOS_INLINE_FUNCTION void prepare_next_step(double dsm)
    {
        if (etamax == 1.0) {
            qwait = (qwait > 2) ? qwait : 2;
            qprime = q;
            hprime = h;
            eta = 1.0;
        } else {
            etaq = 1.0 / (powr(6.0 * dsm, 1.0 / L) + 0.000001);
            if (qwait != 0) {
                eta = etaq;
                qprime = q;
                set_eta();
            } else {
                qwait = 2;
                etaqm1 = compute_etaqm1();
                etaqp1 = compute_etaqp1();
                choose_eta();
                set_eta();
            }
        }
    }

    /* cvStep */
    template <class F> KOKKOS_INLINE_FUNCTION int step(F& f)
    {
        double saved_t, dsm = 0.0;
        int ncf = 0, nef = 0, nflag, kflag, eflag;
        if ((nst > 0) && (hprime != h)) adjust_params();
        saved_t = tn;
        nflag = FIRST_CALL;
        for (;;) {
            predict();
            set();
            nflag = nls(f, nflag);
            kflag = handle_nflag(&nflag, saved_t, &ncf);
            if (kflag == PREDICT_AGAIN) continue;
            if (kflag != DO_ERROR_TEST) return kflag;
            eflag = do_error_test(f, &nflag, saved_t, &nef, &dsm);
            if (eflag == TRY_AGAIN) continue;
            if (eflag != CVB_SUCCESS) return eflag;
            break;
        }
        complete_step();
        prepare_next_step(dsm);
        etamax = 10.0;   /* eta_max_es (first SMALL_NST steps) and eta_max_gs are both 10 */
        for (int i = 0; i < N; i++) acor[i] *= tq[2];
        return CVB_SUCCESS;
    }

    /* CVode, itask = CV_NORMAL, no root finding */
    template <class F> KOKKOS_INLINE_FUNCTION int solve(F& f, double tout, double* yout, double* tret)
    {
        int istate = CVB_SUCCESS;
        if (nst == 0) {
            tretlast = *tret = tn;
            if (ewt_set(zn[0], ewt) != 0) return CVB_ILL_INPUT;
            nstlj = 0; nje = 0; newton_jcur = 0;   /* cvLsInitialize, SUNNonlinSolInitialize_Newton */
            int r = f(tn, zn[0], zn[1]); nfe++;
            if (r < 0) return CVB_RHSFUNC_FAIL;
            if (r > 0) return CVB_FIRST_RHSFUNC_ERR;
            if (tstopset) { if ((tstop - tn) * (tout - tn) <= 0.0) return CVB_ILL_INPUT; }
            h = 0.0;   /* hin unset */
            {
                double tout_hin = tout;
                if (tstopset && (tout - tn) * (tout - tstop) > 0.0) tout_hin = tstop;
                int hflag = hin(f, tout_hin);
                if (hflag != CVB_SUCCESS) return hflag;
            }
            double rh = std::fabs(h) * hmax_inv;
            if (rh > 1.0) h /= rh;
            if (std::fabs(h) < hmin) h *= hmin / std::fabs(h);
            if (tstopset) { if ((tn + h - tstop) * h > 0.0) h = (tstop - tn) * (1.0 - 4.0 * uround); }
            hscale = h;
            hprime = h;
            for (int i = 0; i < N; i++) zn[1][i] *= h;
        }
        if (nst > 0) {
            double troundoff = 100.0 * uround * (std::fabs(tn) + std::fabs(h));
            if (tstopset) {
                if (std::fabs(tn - tstop) <= troundoff) {
                    if ((tout - tstop) * h >= 0.0 || std::fabs(tout - tstop) <= troundoff) {
                        for (int i = 0; i < N; i++) yout[i] = zn[0][i];
                        tretlast = *tret = tstop;
                        tstopset = 0;
                        return CVB_TSTOP_RETURN;
                    }
                } else if ((tn + hprime - tstop) * h > 0.0) {
                    hprime = (tstop - tn) * (1.0 - 4.0 * uround);
                    eta = hprime / h;
                }
            }
            if ((tn - tout) * h >= 0.0) {
                tretlast = *tret = tout;
                if (get_dky(tout, yout) != 0) return CVB_ILL_INPUT;
                return CVB_SUCCESS;
            }
        }
        long nstloc = 0;
        for (;;) {
            next_h = h;
            next_q = q;
            if (nst > 0) {
                if (ewt_set(zn[0], ewt) != 0) {
                    istate = CVB_ILL_INPUT;
                    tretlast = *tret = tn;
                    for (int i = 0; i < N; i++) yout[i] = zn[0][i];
                    break;
                }
            }
            if ((mxstep > 0) && (nstloc >= mxstep)) {
                istate = CVB_TOO_MUCH_WORK;
                tretlast = *tret = tn;
                for (int i = 0; i < N; i++) yout[i] = zn[0][i];
                break;
            }
            double nrm = wrms(zn[0], ewt);
            tolsf = uround * nrm;
            if (tolsf > 1.0) {
                istate = CVB_TOO_MUCH_ACC;
                tretlast = *tret = tn;
                for (int i = 0; i < N; i++) yout[i] = zn[0][i];
                tolsf *= 2.0;
                break;
            } else tolsf = 1.0;
            if (tn + h == tn) nhnil++;
            int kflag = step(f);
            if (kflag != CVB_SUCCESS) {
                istate = kflag;
                tretlast = *tret = tn;
                for (int i = 0; i < N; i++) yout[i] = zn[0][i];
                break;
            }
            nstloc++;
            if (tstopset) {
                double troundoff = 100.0 * uround * (std::fabs(tn) + std::fabs(h));
                if (std::fabs(tn - tstop) <= troundoff) tn = tstop;
            }
            if (tstopset) {
                double troundoff = 100.0 * uround * (std::fabs(tn) + std::fabs(h));
                if (std::fabs(tn - tstop) <= troundoff) {
                    if ((tout - tstop) * h >= 0.0 || std::fabs(tout - tstop) <= troundoff) {
                        for (int i = 0; i < N; i++) yout[i] = zn[0][i];
                        tretlast = *tret = tstop;
                        tstopset = 0;
                        istate = CVB_TSTOP_RETURN;
                        break;
                    }
                } else if ((tn + hprime - tstop) * h > 0.0) {
                    hprime = (tstop - tn) * (1.0 - 4.0 * uround);
                    eta = hprime / h;
                }
            }
            if ((tn - tout) * h >= 0.0) {
                istate = CVB_SUCCESS;
                tretlast = *tret = tout;
                get_dky(tout, yout);
                next_q = qprime;
                next_h = hprime;
                break;
            }
        }
        return istate;
    }
};

#endif
