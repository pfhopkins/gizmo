/* Copyright (c) 2026 Ulrich Steinwandel
 * Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* Age lookups of one (Z, M) grid star of the Stella tables: cumulative wind and wind speed. Shared by
 * resolvedism_stellar_tables.cc and test/unit/test_stella_wind_release.cc. */
#ifndef RESOLVEDISM_WIND_LOOKUP_H
#define RESOLVEDISM_WIND_LOOKUP_H

#include <math.h>

/* i0 with grid[i0] <= val < grid[i0+1] and the fraction f in [0, 1], clamped to the grid */
static inline void resolvedism_age_bsearch(const double *grid, int N, double val, int *i0, double *f)
{
    if(val <= grid[0])   { *i0 = 0;     *f = 0.0; return; }
    if(val >= grid[N-1]) { *i0 = N - 2; *f = 1.0; return; }
    int lo = 0, hi = N - 1;
    while(hi - lo > 1) { int mid = (lo + hi) / 2; if(grid[mid] <= val) lo = mid; else hi = mid; }
    *i0 = lo;
    *f  = (val - grid[lo]) / (grid[hi] - grid[lo]);
}

/* Cumulative wind of one element of a grid star at log10(age): cum holds it at the N grid ages, stride values apart
 * (all wind at the grid ages after death); total = all wind of that element (elem_ej_wind_total). The age is clamped at
 * the star's lifetime; between the last grid age before death and death the rest leaves linearly in log age. */
static inline double resolvedism_cum_wind_star(const float *cum, int stride, const double *log_age, int N,
                                               double lifetime_yr, double total, double log_age_q)
{
    double llt = (lifetime_yr > 0) ? log10(lifetime_yr) : log_age[N - 1];
    double la = (log_age_q > llt) ? llt : log_age_q;
    int ia; double fa;
    resolvedism_age_bsearch(log_age, N, la, &ia, &fa);
    double c0 = cum[(size_t)ia * stride];
    if(log_age[ia + 1] > llt && llt > log_age[ia])   /* the grid step in which the star dies */
        return c0 + (total - c0) * (la > log_age[ia] ? (la - log_age[ia]) / (llt - log_age[ia]) : 0.0);
    return c0 * (1 - fa) + cum[(size_t)(ia + 1) * stride] * fa;
}

/* Wind speed of a grid star at log10(age) (v holds it at the N grid ages, stride values apart): between the last grid
 * age before death and death the speed of that last grid age */
static inline double resolvedism_v_wind_star(const float *v, int stride, const double *log_age, int N,
                                             double lifetime_yr, double log_age_q)
{
    double llt = (lifetime_yr > 0) ? log10(lifetime_yr) : log_age[N - 1];
    int ia; double fa;
    resolvedism_age_bsearch(log_age, N, log_age_q, &ia, &fa);
    if(log_age[ia + 1] > llt && llt > log_age[ia] && log_age_q <= llt)
        return v[(size_t)ia * stride];
    return v[(size_t)ia * stride] * (1 - fa) + v[(size_t)(ia + 1) * stride] * fa;
}

#endif
