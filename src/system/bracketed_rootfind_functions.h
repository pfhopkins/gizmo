/* bracketed_rootfind_functions.h -- Brent 1973 bracketed rootfinder as a
 * proper template function. Replaces the old #include-fragment
 * system/bracketed_rootfind.h, which used macro monomorphisation (caller
 * #define'd ROOTFIND_FUNCTION and a dozen ROOTFIND_* variables in the local
 * scope, #included the fragment, then #undef'd).
 *
 * The algorithm: inverse-quadratic interpolation with secant
 * fallback and bisection safeguard, plus an initial bracket-expansion step
 * if the caller-supplied bounds do not actually bracket the root. Log-space
 * bisection is used when both endpoints are positive. Iteration stops when the
 * residual is exactly zero, the bracket is no wider than the tolerance, or
 * max_iter is reached; the returned x is the best evaluated point.
 *
 * Usage:
 *   auto func = [&](double x) { return ... };
 *   BrentRootfindResult r = brent_rootfind(func, x_a, x_b, f_a, f_b,
 *                                          rel_tol, abs_tol, MAXITER);
 *   double root = r.x;
 *   if (r.iter > MAXITER) { ... did not converge ... }
 *
 * Nested rootfinds (one brent_rootfind inside another) work naturally — no
 * ROOTFIND_FUNCTION_INNER kludge needed.
 *
 * An optional last argument `abort` (a callable returning bool) is tested before
 * each bracketed iteration and after evaluating a trial; when it returns true the search stops
 * and returns the best endpoint so far with iter <= max_iter, so the caller must
 * test its own abort condition rather than the result. The default never aborts.
 *
 * Requires allvars.h / macros.h (PRINT_WARNING, endrun, DMIN/DMAX) to be
 * included by the caller before this header.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef BRACKETED_ROOTFIND_FUNCTIONS_H
#define BRACKETED_ROOTFIND_FUNCTIONS_H

struct BrentRootfindResult {
    double x;      /* converged root */
    double error;  /* final |x_b - x_a| */
    int iter;      /* iterations used (> max_iter if hit the cap) */
    int fatal;     /* nonzero if brent_rootfind aborted via endrun() */
};

namespace detail {

KOKKOS_INLINE_FUNCTION
bool rootfind_same_sign(double a, double b)
{
    return (a > 0.0 && b > 0.0) || (a < 0.0 && b < 0.0);
}

KOKKOS_INLINE_FUNCTION
bool rootfind_brackets(double a, double b)
{
    return isfinite(a) && isfinite(b) && ((a == 0.0) || (b == 0.0) || ((a < 0.0) != (b < 0.0)));
}

struct RootfindNeverAbort {
    KOKKOS_INLINE_FUNCTION constexpr bool operator()() const { return false; }
};

} /* namespace detail */

template <bool AlreadyBracketed = false, typename F, typename Abort = detail::RootfindNeverAbort>
KOKKOS_INLINE_FUNCTION
BrentRootfindResult brent_rootfind(F&& func,
                                   double x_a, double x_b,
                                   double f_a, double f_b,
                                   double rel_tol, double abs_tol,
                                   int max_iter,
                                   double expand_min = -1e300,
                                   double expand_max = 1e300,
                                   Abort abort = Abort{})
{
    /* If bounds do not bracket the root, expand [x_lo, x_hi] outward additively and clamp
     * expansion steps to [expand_min, expand_max]. Callers enforcing a strictly positive or
     * one-sided expansion domain must pass explicit [expand_min, expand_max] (default
     * [-1e300, 1e300]); already-bracketed solves stay within [x_a, x_b] without expanding.
     * Any expansion side that hits its limit or returns a non-finite residual is frozen so
     * the other side can still bracket the root. */
    if(!isfinite(x_a) || !isfinite(x_b) || !isfinite(f_a) || !isfinite(f_b)) {
        PRINT_WARNING("ERROR: Non-finite bounds/residuals supplied to brent_rootfind. "
                      "x_a=%g x_b=%g f_a=%g f_b=%g\n",
                      x_a, x_b, f_a, f_b);
        endrun(234528);
        BrentRootfindResult r_fail = {x_b, fabs(x_b - x_a), max_iter + 1, 1};
        return r_fail;
    }
    if constexpr (!AlreadyBracketed) {
        if(!isfinite(expand_min) || !isfinite(expand_max) || (expand_min > expand_max)) {
            PRINT_WARNING("ERROR: Invalid expansion limits supplied to brent_rootfind. "
                          "x_a=%g x_b=%g expand_min=%g expand_max=%g\n",
                          x_a, x_b, expand_min, expand_max);
            endrun(234528);
            BrentRootfindResult r_fail = {x_b, fabs(x_b - x_a), max_iter + 1, 1};
            return r_fail;
        }
        if(detail::rootfind_same_sign(f_a, f_b)) {
            if((x_a < expand_min) || (x_a > expand_max) || (x_b < expand_min) || (x_b > expand_max)) {
                PRINT_WARNING("ERROR: Unbracketed endpoints outside expansion limits in brent_rootfind. "
                              "x_a=%g x_b=%g expand_min=%g expand_max=%g\n",
                              x_a, x_b, expand_min, expand_max);
                endrun(234528);
                BrentRootfindResult r_fail = {x_b, fabs(x_b - x_a), max_iter + 1, 1};
                return r_fail;
            }
            PRINT_WARNING("ERROR: Bounds supplied to brent_rootfind do not bracket the root. "
                          "x_a=%g x_b=%g f_a=%g f_b=%g Expanding region...",
                          x_a, x_b, f_a, f_b);
            double x_lo = x_a, f_lo = f_a, x_hi = x_b, f_hi = f_b;
            if(x_lo > x_hi) {
                x_lo = x_b; f_lo = f_b;
                x_hi = x_a; f_hi = f_a;
            }
            const double bracket_fac = 1.1;
            bool lo_ok = (x_lo > expand_min);
            bool hi_ok = (x_hi < expand_max);
            int bracket_iter = 0;
            while(detail::rootfind_same_sign(f_lo, f_hi) && (lo_ok || hi_ok) && bracket_iter < max_iter) {
                const double base = DMAX(x_hi - x_lo, DMAX(fabs(x_lo), fabs(x_hi)));
                const double step = (bracket_fac - 1.0) * ((base > 0.0) ? base : 1.0);
                double cand_lo = x_lo - step;
                double cand_hi = x_hi + step;
                if(cand_lo < expand_min) { cand_lo = expand_min; }
                if(cand_hi > expand_max) { cand_hi = expand_max; }
                const bool try_lo = lo_ok && isfinite(cand_lo) && (cand_lo < x_lo);
                const bool try_hi = hi_ok && isfinite(cand_hi) && (cand_hi > x_hi);
                if(!try_lo && !try_hi) { break; }
                /* Expand the smaller-|f| endpoint first: often brackets immediately with a
                 * tighter interval and avoids stepping the far end unnecessarily. */
                const bool lo_first = (fabs(f_lo) <= fabs(f_hi));
                bool bracketed = false;
                for(int pass = 0; pass < 2; pass++) {
                    const bool do_lo = (pass == 0) ? lo_first : !lo_first;
                    if(do_lo ? !try_lo : !try_hi) {
                        if(do_lo) { lo_ok = false; } else { hi_ok = false; }
                        continue;
                    }
                    const double cand = do_lo ? cand_lo : cand_hi;
                    const double f_new = func(cand);
                    if(abort()) {
                        const double best = fabs(f_lo) < fabs(f_hi) ? x_lo : x_hi;
                        return {best, fabs(x_hi - x_lo), bracket_iter, 0};
                    }
                    if(do_lo) {
                        if(detail::rootfind_brackets(f_new, f_lo)) {
                            x_hi = x_lo; f_hi = f_lo;
                            x_lo = cand; f_lo = f_new;
                            bracketed = true;
                            break;
                        }
                        if(!isfinite(f_new)) { lo_ok = false; continue; }
                        x_lo = cand; f_lo = f_new;
                        if(x_lo <= expand_min) { lo_ok = false; }
                    } else {
                        if(detail::rootfind_brackets(f_new, f_hi)) {
                            x_lo = x_hi; f_lo = f_hi;
                            x_hi = cand; f_hi = f_new;
                            bracketed = true;
                            break;
                        }
                        if(!isfinite(f_new)) { hi_ok = false; continue; }
                        x_hi = cand; f_hi = f_new;
                        if(x_hi >= expand_max) { hi_ok = false; }
                    }
                }
                if(bracketed) { break; }
                bracket_iter++;
            }
            x_a = x_lo; f_a = f_lo;
            x_b = x_hi; f_b = f_hi;
            if(!detail::rootfind_brackets(f_a, f_b) || !isfinite(x_a) || !isfinite(x_b)) {
                PRINT_WARNING("ERROR: Could not bracket root. x_a=%g x_b=%g f_a=%g f_b=%g\n",
                              x_a, x_b, f_a, f_b);
                endrun(234528);
                BrentRootfindResult r_fail = {x_b, fabs(x_b - x_a), max_iter + 1, 1};
                return r_fail;
            }
        }
    } else {
        (void)expand_min; (void)expand_max;
    }

    /* Convention: 'a' is the bracket with the larger residual, 'b' the smaller. */
    if(fabs(f_a) < fabs(f_b)) {
        double tmp = f_a; f_a = f_b; f_b = tmp;
        tmp = x_a;        x_a = x_b; x_b = tmp;
    }

    double x_c = x_a, f_c = f_a;
    int used_bisection = 1;
    int do_bisection = 0;
    int iter = 0;
    double x_c_old = x_c, x_new, f_new = f_c;
    double x_error = 1e100, delta_tol = 0.;

    if(f_b == 0) { /* exact zero at an end point (the convention above puts it at b) */
        BrentRootfindResult r0 = {x_b, 0., 0, 0};
        return r0;
    }

    do {
        if(abort()) {
            BrentRootfindResult r_abort = {x_b, fabs(x_b - x_a), iter, 0};
            return r_abort;
        }
        x_new = 0;
        if((f_a != f_c) && (f_b != f_c)) {
            /* inverse quadratic interpolation */
            x_new += x_a * f_c * f_b / (f_a - f_b) / (f_a - f_c);
            x_new += x_b * f_c * f_a / (f_b - f_a) / (f_b - f_c);
            x_new += x_c * f_a * f_b / (f_c - f_a) / (f_c - f_b);
        } else {
            /* secant method */
            x_new = (x_a * f_b - x_b * f_a) / (f_b - f_a);
        }
        delta_tol = DMAX(fabs(abs_tol), rel_tol * fabs(x_b)); /* relative to the best estimate, which a bisection below cannot leave stale */

        do_bisection = 0;
        double x_midpoint_a = 0.75 * x_a + 0.25 * x_b;
        if(!isfinite(x_new) || (x_new < DMIN(x_midpoint_a, x_b)) || (x_new > DMAX(x_midpoint_a, x_b))) {
            do_bisection = 1;
        } else {
            /* a proposed step shorter than the tolerance is a minimal step, never convergence: the point has not been evaluated and the bracket may still be wide */
            if(fabs(x_new - x_b) < delta_tol) { x_new = x_b + ((x_a > x_b) ? 0.9*delta_tol : -0.9*delta_tol); /* just inside the tolerance, so a step across the root closes the bracket */ }
        }
        if(used_bisection) {
            if(fabs(x_new - x_b) >= 0.5 * fabs(x_c - x_b)) { do_bisection = 1; }
            if(x_b != x_c) {
                if(fabs(x_b - x_c) < delta_tol) { do_bisection = 1; }
            }
        } else {
            if(fabs(x_new - x_b) >= 0.5 * fabs(x_c_old - x_c)) { do_bisection = 1; }
            if(x_c_old != x_c) {
                if(fabs(x_c_old - x_c) < delta_tol) { do_bisection = 1; }
            }
        }
        if(do_bisection) {
            /* log-space bisection if both endpoints are positive (helps typical use cases) */
            if((x_b > 0) && (x_a > 0)) {
                x_new = sqrt(x_b) * sqrt(x_a);
            } else {
                x_new = 0.5 * x_b + 0.5 * x_a;
            }
            used_bisection = 1;
        } else {
            used_bisection = 0;
        }

        if(!isfinite(x_new)) {
            PRINT_WARNING("ERROR: Non-finite trial coordinate in brent_rootfind. x_new=%g x_a=%g x_b=%g\n",
                          x_new, x_a, x_b);
            endrun(234528);
            BrentRootfindResult r_fail = {x_b, fabs(x_b - x_a), max_iter + 1, 1};
            return r_fail;
        }
        f_new = func(x_new);
        if(!isfinite(f_new)) {
            PRINT_WARNING("ERROR: Non-finite trial residual in brent_rootfind. x_new=%g f_new=%g x_a=%g x_b=%g\n",
                          x_new, f_new, x_a, x_b);
            endrun(234528);
            BrentRootfindResult r_fail = {x_b, fabs(x_b - x_a), max_iter + 1, 1};
            return r_fail;
        }
        if(abort()) {return {x_b, fabs(x_b - x_a), iter, 0};}
        if(f_new == 0) { break; }

        x_c_old = x_c;
        x_c = x_b;
        f_c = f_b;
        if((f_a < 0.0) != (f_new < 0.0)) {
            x_b = x_new; f_b = f_new;
        } else {
            x_a = x_new; f_a = f_new;
        }

        if(fabs(f_a) < fabs(f_b)) {
            double tmp = f_a; f_a = f_b; f_b = tmp;
            tmp = x_a;        x_a = x_b; x_b = tmp;
        }
        x_error = fabs(x_b - x_a);
        iter++;
        if(iter > max_iter) { break; }
    } while(x_error > delta_tol);
    if((f_new != 0) && (fabs(f_b) < fabs(f_new))) { x_new = x_b; } /* the best evaluated point, not the last one */

    BrentRootfindResult r = {x_new, x_error, iter, 0};
    return r;
}

#endif /* BRACKETED_ROOTFIND_FUNCTIONS_H */
